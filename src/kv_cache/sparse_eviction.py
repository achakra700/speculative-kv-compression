"""Hybrid Sparse Eviction + Mixed-Precision KV-Cache (Attention Sinks + SnapKV Heavy Hitters).

Retains the first S Attention Sink tokens, the most recent W window tokens, and top Heavy-Hitter
tokens up to a proportional budget max(min_budget, int(keep_ratio * prompt_len)).
Heavy-Hitters are ranked using a SnapKV observation window of the last 32 prompt queries
(Q_obs @ K^T, handling GQA by repeating KV heads to match query heads).

Prompt states are compressed/quantized once after prefill; decode tokens sit in a lightweight
FP16 trailing buffer so per-step speculative verification never re-quantizes the cache.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin

from src.kv_cache.quantized_cache import dequantize_int4_symmetric, quantize_int4_symmetric


class SparseEvictionLayer(CacheLayerMixin):
    is_sliding = False
    is_croppable = True

    def __init__(
        self,
        sink_tokens: int = 4,
        window_size: int = 64,
        heavy_hitter_k: int = 256,
        keep_ratio: Optional[float] = 0.30,
        min_budget: int = 256,
        hybrid_hh_fp16_ratio: float = 0.15,
        obs_window: int = 32,
        score_decay: float = 0.98,
        hybrid_fp16_heavy_hitters: bool = True,
        per_channel_axis: str = "channel",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.sink_tokens = max(0, int(sink_tokens))
        self.window_size = max(1, int(window_size))
        self.heavy_hitter_k = max(0, int(heavy_hitter_k))
        self.keep_ratio = float(keep_ratio) if keep_ratio is not None else None
        self.min_budget = max(1, int(min_budget))
        self.hybrid_hh_fp16_ratio = float(hybrid_hh_fp16_ratio)
        self.obs_window = max(1, int(obs_window))
        self.score_decay = float(score_decay)
        self.hybrid_fp16_heavy_hitters = bool(hybrid_fp16_heavy_hitters)
        self.per_channel_axis = per_channel_axis

        self.device: Optional[torch.device] = None
        self.dtype: torch.dtype = torch.float16
        self.orig_dim: int = 0

        self.cumulative_length: int = 0
        self._prompt_compressed: bool = False
        self._obs_queries: Optional[torch.Tensor] = None

        # High-precision (FP16) partition: Sinks + Window + top-15% HH (in hybrid mode).
        self._hp_keys: Optional[torch.Tensor] = None
        self._hp_values: Optional[torch.Tensor] = None
        self._hp_positions: Optional[torch.Tensor] = None

        # Quantized INT4 partition (packed uint8 + scales) for remaining retained HH/tokens.
        self._q_k_packed: Optional[torch.Tensor] = None
        self._q_k_scale: Optional[torch.Tensor] = None
        self._q_v_packed: Optional[torch.Tensor] = None
        self._q_v_scale: Optional[torch.Tensor] = None
        self._q_positions: Optional[torch.Tensor] = None

        # Lightweight FP16 active decode buffer (committed decode tokens + staged speculative tokens).
        self._decode_keys: Optional[torch.Tensor] = None
        self._decode_values: Optional[torch.Tensor] = None
        self._decode_positions: Optional[torch.Tensor] = None

        # Staging buffer for uncommitted prefill/speculative tokens.
        self._stage_keys: Optional[torch.Tensor] = None
        self._stage_values: Optional[torch.Tensor] = None
        self._stage_positions: Optional[torch.Tensor] = None

    @property
    def budget(self) -> int:
        if self.keep_ratio is not None:
            return max(self.min_budget, int(self.keep_ratio * max(self.cumulative_length, 1)))
        return self.sink_tokens + self.heavy_hitter_k + self.window_size

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.orig_dim = key_states.shape[-1]
        self.cumulative_length = 0
        self._prompt_compressed = False
        self._obs_queries = None
        self._hp_keys = self._hp_values = self._hp_positions = None
        self._q_k_packed = self._q_k_scale = self._q_v_packed = self._q_v_scale = self._q_positions = None
        self._decode_keys = self._decode_values = self._decode_positions = None
        self._stage_keys = self._stage_values = self._stage_positions = None
        self.is_initialized = True

    def physical_seq_length(self) -> int:
        if not self.is_initialized:
            return 0
        hp_len = self._hp_keys.shape[-2] if self._hp_keys is not None else 0
        q_len = self._q_k_packed.shape[-2] if self._q_k_packed is not None else 0
        dec_len = self._decode_keys.shape[-2] if self._decode_keys is not None else 0
        st_len = self._stage_keys.shape[-2] if self._stage_keys is not None else 0
        return hp_len + q_len + dec_len + st_len

    def _assemble_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        parts_k: List[torch.Tensor] = []
        parts_v: List[torch.Tensor] = []
        if self._hp_keys is not None and self._hp_keys.shape[-2] > 0:
            parts_k.append(self._hp_keys)
            parts_v.append(self._hp_values)
        if self._q_k_packed is not None and self._q_k_packed.shape[-2] > 0:
            parts_k.append(dequantize_int4_symmetric(self._q_k_packed, self._q_k_scale, self.orig_dim, self.dtype))
            parts_v.append(dequantize_int4_symmetric(self._q_v_packed, self._q_v_scale, self.orig_dim, self.dtype))
        if self._decode_keys is not None and self._decode_keys.shape[-2] > 0:
            parts_k.append(self._decode_keys)
            parts_v.append(self._decode_values)
        if self._stage_keys is not None and self._stage_keys.shape[-2] > 0:
            parts_k.append(self._stage_keys)
            parts_v.append(self._stage_values)
        return torch.cat(parts_k, dim=-2), torch.cat(parts_v, dim=-2)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        new_len = key_states.shape[-2]
        new_pos = torch.arange(
            self.cumulative_length,
            self.cumulative_length + new_len,
            device=key_states.device,
            dtype=torch.long,
        )
        self.cumulative_length += new_len

        if self._stage_keys is None:
            self._stage_keys = key_states
            self._stage_values = value_states
            self._stage_positions = new_pos
        else:
            self._stage_keys = torch.cat([self._stage_keys, key_states], dim=-2)
            self._stage_values = torch.cat([self._stage_values, value_states], dim=-2)
            self._stage_positions = torch.cat([self._stage_positions, new_pos], dim=0)

        return self._assemble_kv()

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        phys = self.physical_seq_length()
        kv_length = phys + query_length
        kv_offset = max(self.cumulative_length - phys, 0)
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.budget

    def reset(self) -> None:
        self.cumulative_length = 0
        self._prompt_compressed = False
        self._obs_queries = None
        self._hp_keys = self._hp_values = self._hp_positions = None
        self._q_k_packed = self._q_k_scale = self._q_v_packed = self._q_v_scale = self._q_positions = None
        self._decode_keys = self._decode_values = self._decode_positions = None
        self._stage_keys = self._stage_values = self._stage_positions = None
        self.is_initialized = False

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(f"crop() expects negative int, got {tokens_to_remove}")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        remove_n = abs(tokens_to_remove)
        if self._stage_keys is None or remove_n > self._stage_keys.shape[-2]:
            raise RuntimeError(f"Cannot rollback {remove_n} tokens from staging buffer.")
        keep_stage = self._stage_keys.shape[-2] - remove_n
        if keep_stage == 0:
            self._stage_keys = self._stage_values = self._stage_positions = None
        else:
            self._stage_keys = self._stage_keys[:, :, :keep_stage, :]
            self._stage_values = self._stage_values[:, :, :keep_stage, :]
            self._stage_positions = self._stage_positions[:keep_stage]
        self.cumulative_length -= remove_n

    def crop_to_length(self, logical_max_length: int) -> None:
        if not self.is_initialized or logical_max_length >= self.cumulative_length:
            return
        self.crop(-(self.cumulative_length - logical_max_length))

    def _score_tokens(
        self,
        all_k: torch.Tensor,
        stage_len: int,
        layer_attention: Optional[torch.Tensor],
    ) -> torch.Tensor:
        total_len = all_k.shape[-2]
        # 1. SnapKV observation-window scoring (Q_obs @ K^T) with GQA head-repeat + 1D avg pooling.
        if self._obs_queries is not None:
            q_obs = self._obs_queries  # (B, H_q, obs_len, D)
            self._obs_queries = None
            h_q = q_obs.shape[1]
            h_kv = all_k.shape[1]
            k_rep = all_k.repeat_interleave(h_q // h_kv, dim=1) if h_q != h_kv else all_k
            scale = 1.0 / math.sqrt(float(all_k.shape[-1]))
            attn_logits = torch.matmul(q_obs.float(), k_rep.float().transpose(-2, -1)) * scale
            attn_probs = torch.softmax(attn_logits, dim=-1)
            # Pool across key positions per head so contiguous spans (e.g. passkeys) stay intact.
            per_head = attn_probs.sum(dim=-2).mean(dim=0, keepdim=True)  # (1, H_q, total_len)
            pooled = F.avg_pool1d(per_head, kernel_size=7, stride=1, padding=3)
            return pooled.mean(dim=1).squeeze(0).to(self.device)

        # 2. Explicit attention map fallback (used by unit tests).
        if layer_attention is not None:
            kv_take = min(total_len, layer_attention.shape[-1])
            q_take = max(1, min(stage_len if stage_len > 0 else layer_attention.shape[-2], layer_attention.shape[-2]))
            q_start = max(0, q_take - self.obs_window)
            attn_slice = layer_attention[:, :, q_start:q_take, :kv_take].float()
            per_head = attn_slice.sum(dim=-2).mean(dim=0, keepdim=True)
            pooled = F.avg_pool1d(per_head, kernel_size=7, stride=1, padding=3)
            scores = torch.zeros(total_len, device=self.device, dtype=torch.float32)
            scores[:kv_take] = pooled.mean(dim=1).squeeze(0).to(self.device)
            return scores

        # 3. Lightweight key-norm fallback.
        return all_k.float().norm(dim=-1).mean(dim=(0, 1))

    def commit(self, layer_attention: Optional[torch.Tensor] = None) -> None:
        if not self.is_initialized or self._stage_keys is None:
            return

        # Fast decode path: once prompt is compressed, keep decode tokens in FP16 buffer without re-quantizing.
        if self._prompt_compressed:
            if self._decode_keys is None:
                self._decode_keys = self._stage_keys
                self._decode_values = self._stage_values
                self._decode_positions = self._stage_positions
            else:
                self._decode_keys = torch.cat([self._decode_keys, self._stage_keys], dim=-2)
                self._decode_values = torch.cat([self._decode_values, self._stage_values], dim=-2)
                self._decode_positions = torch.cat([self._decode_positions, self._stage_positions], dim=0)
            self._stage_keys = self._stage_values = self._stage_positions = None
            return

        # Prompt compression (runs once right after prefill).
        all_k = self._stage_keys
        all_v = self._stage_values
        all_pos = self._stage_positions
        stage_len = all_k.shape[-2]
        self._stage_keys = self._stage_values = self._stage_positions = None

        total_len = all_k.shape[-2]
        scores = self._score_tokens(all_k, stage_len, layer_attention)

        target_budget = self.budget
        if total_len <= target_budget:
            keep_budget = total_len
        else:
            keep_budget = target_budget

        sink_end = min(self.sink_tokens, total_len)
        window_start = max(sink_end, total_len - self.window_size)
        sink_indices = torch.arange(0, sink_end, device=self.device, dtype=torch.long)
        window_indices = torch.arange(window_start, total_len, device=self.device, dtype=torch.long)

        middle_len = window_start - sink_end
        hh_budget = max(0, keep_budget - sink_indices.numel() - window_indices.numel())
        if middle_len > 0 and hh_budget > 0:
            keep_hh = min(hh_budget, middle_len)
            middle_scores = scores[sink_end:window_start]
            _, top_rel = torch.topk(middle_scores, k=keep_hh, largest=True, sorted=False)
            # Order top_rel by score descending so we can keep top 15% in FP16.
            top_scores = middle_scores[top_rel]
            ranked_order = torch.argsort(top_scores, descending=True)
            hh_ranked = top_rel[ranked_order] + sink_end
        else:
            hh_ranked = torch.empty(0, device=self.device, dtype=torch.long)

        if self.hybrid_fp16_heavy_hitters:
            hh_fp16_count = max(1, int(math.ceil(self.hybrid_hh_fp16_ratio * hh_ranked.numel()))) if hh_ranked.numel() > 0 else 0
            hh_fp16 = hh_ranked[:hh_fp16_count]
            hh_int4 = hh_ranked[hh_fp16_count:]
            hp_indices = torch.cat([sink_indices, hh_fp16, window_indices], dim=0).sort().values
            q_indices = hh_int4.sort().values
        else:
            hp_indices = torch.empty(0, device=self.device, dtype=torch.long)
            q_indices = torch.cat([sink_indices, hh_ranked, window_indices], dim=0).sort().values

        if hp_indices.numel() > 0:
            self._hp_keys = all_k.index_select(-2, hp_indices)
            self._hp_values = all_v.index_select(-2, hp_indices)
            self._hp_positions = all_pos.index_select(0, hp_indices)
        else:
            self._hp_keys = self._hp_values = self._hp_positions = None

        if q_indices.numel() > 0:
            q_k = all_k.index_select(-2, q_indices)
            q_v = all_v.index_select(-2, q_indices)
            self._q_k_packed, self._q_k_scale, _ = quantize_int4_symmetric(q_k, axis=self.per_channel_axis)
            self._q_v_packed, self._q_v_scale, _ = quantize_int4_symmetric(q_v, axis=self.per_channel_axis)
            self._q_positions = all_pos.index_select(0, q_indices)
        else:
            self._q_k_packed = self._q_k_scale = self._q_v_packed = self._q_v_scale = self._q_positions = None

        self._prompt_compressed = True

    def retained_logical_positions(self) -> torch.Tensor:
        pos_list: List[torch.Tensor] = []
        for p in (self._hp_positions, self._q_positions, self._decode_positions, self._stage_positions):
            if p is not None and p.numel() > 0:
                pos_list.append(p)
        if not pos_list:
            return torch.empty(0, dtype=torch.long)
        return torch.cat(pos_list, dim=0).sort().values

    def memory_bytes(self) -> int:
        total = 0
        for t in (self._hp_keys, self._hp_values, self._decode_keys, self._decode_values, self._stage_keys, self._stage_values):
            if t is not None:
                total += t.numel() * t.element_size()
        for t in (self._q_k_packed, self._q_k_scale, self._q_v_packed, self._q_v_scale):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def fp16_equivalent_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        ref = next(
            (t for t in (self._hp_keys, self._q_k_packed, self._decode_keys, self._stage_keys) if t is not None),
            None,
        )
        if ref is None:
            return 0
        return 2 * ref.shape[0] * ref.shape[1] * self.cumulative_length * self.orig_dim * 2


class SparseEvictionCache(Cache):
    """Hybrid Attention-Sink + SnapKV Heavy-Hitter + Sliding-Window KV-Cache."""

    def __init__(
        self,
        sink_tokens: int = 4,
        window_size: int = 64,
        heavy_hitter_k: int = 256,
        keep_ratio: Optional[float] = 0.30,
        min_budget: int = 256,
        hybrid_hh_fp16_ratio: float = 0.15,
        obs_window: int = 32,
        score_decay: float = 0.98,
        hybrid_fp16_heavy_hitters: bool = True,
        per_channel_axis: str = "channel",
    ) -> None:
        self.sink_tokens = sink_tokens
        self.window_size = window_size
        self.heavy_hitter_k = heavy_hitter_k
        self.keep_ratio = keep_ratio
        self.min_budget = min_budget
        self.hybrid_hh_fp16_ratio = hybrid_hh_fp16_ratio
        self.obs_window = obs_window
        self.score_decay = score_decay
        self.hybrid_fp16_heavy_hitters = hybrid_fp16_heavy_hitters
        self.per_channel_axis = per_channel_axis
        super().__init__(
            layer_class_to_replicate=partial(
                SparseEvictionLayer,
                sink_tokens=sink_tokens,
                window_size=window_size,
                heavy_hitter_k=heavy_hitter_k,
                keep_ratio=keep_ratio,
                min_budget=min_budget,
                hybrid_hh_fp16_ratio=hybrid_hh_fp16_ratio,
                obs_window=obs_window,
                score_decay=score_decay,
                hybrid_fp16_heavy_hitters=hybrid_fp16_heavy_hitters,
                per_channel_axis=per_channel_axis,
            )
        )

    @property
    def budget(self) -> int:
        if self.layers:
            return self.layers[0].budget
        if self.keep_ratio is not None:
            return self.min_budget
        return self.sink_tokens + self.heavy_hitter_k + self.window_size

    def physical_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].physical_seq_length()

    def crop_to_length(self, max_length: int) -> None:
        for layer in self.layers:
            if hasattr(layer, "crop_to_length"):
                layer.crop_to_length(max_length)

    def commit(self, attentions: Optional[Tuple[torch.Tensor, ...]] = None) -> None:
        for idx, layer in enumerate(self.layers):
            if hasattr(layer, "commit"):
                attn_l = attentions[idx] if (attentions is not None and idx < len(attentions)) else None
                layer.commit(layer_attention=attn_l)

    def memory_bytes(self) -> int:
        return sum(layer.memory_bytes() for layer in self.layers if hasattr(layer, "memory_bytes"))

    def fp16_equivalent_bytes(self) -> int:
        return sum(
            layer.fp16_equivalent_bytes() for layer in self.layers if hasattr(layer, "fp16_equivalent_bytes")
        )

    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        return self.fp16_equivalent_bytes() / mem if mem > 0 else 1.0


def attach_snapkv_hooks(model: torch.nn.Module, cache: SparseEvictionCache, obs_window: int = 32) -> List[Any]:
    """Capture the last ``obs_window`` query vectors per layer during prefill without O(N^2) eager attention."""
    handles: List[Any] = []
    num_q_heads = getattr(model.config, "num_attention_heads", 1)

    for layer_idx, module in enumerate(model.modules()):
        # Support Qwen2/Llama (q_proj) and GPT-2 (c_attn).
        if hasattr(module, "q_proj") and hasattr(module, "head_dim"):
            head_dim = module.head_dim

            def _make_qwen_hook(idx: int, hd: int):
                def _hook(_mod, _inp, out):
                    if idx < len(cache.layers) and not cache.layers[idx]._prompt_compressed:
                        q = out[:, -obs_window:, :].view(out.shape[0], -1, num_q_heads, hd).transpose(1, 2)
                        cache.layers[idx]._obs_queries = q.detach()
                return _hook

            handles.append(module.q_proj.register_forward_hook(_make_qwen_hook(layer_idx, head_dim)))
    return handles


def remove_snapkv_hooks(handles: List[Any]) -> None:
    for h in handles:
        h.remove()
