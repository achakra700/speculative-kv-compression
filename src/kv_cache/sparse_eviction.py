"""Hybrid Sparse Eviction + Mixed-Precision KV-Cache (Attention Sinks + Heavy Hitters + Local Window).

Eviction & Precision Policy:
    Given a per-layer token budget ``B = sink_tokens + heavy_hitter_k + window_size``:
      1. **Attention Sinks (first S tokens)**: Always retained (default S=4) to anchor
         softmax attention mass (Xiao et al., StreamingLLM).
      2. **Heavy-Hitter Oracle (top-K middle tokens)**: Ranked by exponentially decayed
         cumulative attention score across queries and heads:
             ``score_t <- decay * score_t + mean_{b, h} sum_q A_{b, h, q, t}``
         (Zhang et al., H2O).
      3. **Local Sliding Window (last W tokens)**: Most recent tokens retained in exact
         chronological order for local coherence and clean speculative rollback.

    In **Hybrid Mode** (``hybrid_fp16_heavy_hitters=True``):
      - Attention Sinks and Heavy-Hitters remain in **FP16** (or native high precision)
        to prevent quantization drift on globally influential tokens.
      - Local Window / remaining retained tokens are quantized to **packed INT4**.
    In **Uniform Compressed Mode** (``hybrid_fp16_heavy_hitters=False``):
      - All retained tokens are quantized to **packed INT4**.
"""

from __future__ import annotations

from functools import partial
from typing import Any, List, Optional, Tuple

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from src.kv_cache.quantized_cache import dequantize_int4_symmetric, quantize_int4_symmetric


class SparseEvictionLayer(CacheLayerMixin):
    """Single-layer hybrid sparse + INT4 KV-cache supporting speculative rollback."""

    is_sliding = False
    is_croppable = True

    def __init__(
        self,
        sink_tokens: int = 4,
        window_size: int = 256,
        heavy_hitter_k: int = 256,
        score_decay: float = 0.98,
        hybrid_fp16_heavy_hitters: bool = True,
        per_channel_axis: str = "channel",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.sink_tokens = max(0, int(sink_tokens))
        self.window_size = max(1, int(window_size))
        self.heavy_hitter_k = max(0, int(heavy_hitter_k))
        self.score_decay = float(score_decay)
        self.hybrid_fp16_heavy_hitters = bool(hybrid_fp16_heavy_hitters)
        self.per_channel_axis = per_channel_axis

        self.device: Optional[torch.device] = None
        self.dtype: torch.dtype = torch.float16
        self.orig_dim: int = 0

        # Logical tokens seen so far (controls RoPE / positional offsets via get_seq_length).
        self.cumulative_length: int = 0
        self._uncommitted_count: int = 0

        # Protected high-precision partition (Sinks + Heavy-Hitters when hybrid=True; else empty).
        self._hp_keys: Optional[torch.Tensor] = None
        self._hp_values: Optional[torch.Tensor] = None
        self._hp_scores: Optional[torch.Tensor] = None  # (L_hp,)
        self._hp_positions: Optional[torch.Tensor] = None  # (L_hp,)

        # Quantized INT4 partition (packed uint8 + scales) for committed non-HP tokens.
        self._q_k_packed: Optional[torch.Tensor] = None
        self._q_k_scale: Optional[torch.Tensor] = None
        self._q_v_packed: Optional[torch.Tensor] = None
        self._q_v_scale: Optional[torch.Tensor] = None
        self._q_scores: Optional[torch.Tensor] = None  # (L_q,)
        self._q_positions: Optional[torch.Tensor] = None  # (L_q,)

        # Staging FP16 buffer for newly appended (possibly speculative) tokens prior to commit().
        self._stage_keys: Optional[torch.Tensor] = None
        self._stage_values: Optional[torch.Tensor] = None
        self._stage_positions: Optional[torch.Tensor] = None

    @property
    def budget(self) -> int:
        return self.sink_tokens + self.heavy_hitter_k + self.window_size

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.orig_dim = key_states.shape[-1]
        self.cumulative_length = 0
        self._uncommitted_count = 0
        self._hp_keys = None
        self._hp_values = None
        self._hp_scores = None
        self._hp_positions = None
        self._q_k_packed = None
        self._q_k_scale = None
        self._q_v_packed = None
        self._q_v_scale = None
        self._q_scores = None
        self._q_positions = None
        self._stage_keys = None
        self._stage_values = None
        self._stage_positions = None
        self.is_initialized = True

    def _get_committed_kv(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        parts_k: List[torch.Tensor] = []
        parts_v: List[torch.Tensor] = []
        if self._hp_keys is not None and self._hp_keys.shape[-2] > 0:
            parts_k.append(self._hp_keys)
            parts_v.append(self._hp_values)
        if self._q_k_packed is not None and self._q_k_packed.shape[-2] > 0:
            parts_k.append(dequantize_int4_symmetric(self._q_k_packed, self._q_k_scale, self.orig_dim, self.dtype))
            parts_v.append(dequantize_int4_symmetric(self._q_v_packed, self._q_v_scale, self.orig_dim, self.dtype))
        if not parts_k:
            return None, None
        return torch.cat(parts_k, dim=-2), torch.cat(parts_v, dim=-2)

    def physical_seq_length(self) -> int:
        """Return total number of tokens physically held in memory (HP + INT4 + staging)."""
        if not self.is_initialized:
            return 0
        hp_len = self._hp_keys.shape[-2] if self._hp_keys is not None else 0
        q_len = self._q_k_packed.shape[-2] if self._q_k_packed is not None else 0
        st_len = self._stage_keys.shape[-2] if self._stage_keys is not None else 0
        return hp_len + q_len + st_len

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
        self._uncommitted_count += new_len

        if self._stage_keys is None:
            self._stage_keys = key_states
            self._stage_values = value_states
            self._stage_positions = new_pos
        else:
            self._stage_keys = torch.cat([self._stage_keys, key_states], dim=-2)
            self._stage_values = torch.cat([self._stage_values, value_states], dim=-2)
            self._stage_positions = torch.cat([self._stage_positions, new_pos], dim=0)

        comm_k, comm_v = self._get_committed_kv()
        if comm_k is not None:
            full_k = torch.cat([comm_k, self._stage_keys], dim=-2)
            full_v = torch.cat([comm_v, self._stage_values], dim=-2)
        else:
            full_k = self._stage_keys
            full_v = self._stage_values
        return full_k, full_v

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        """Align kv_offset with logical cumulative_length so causal masks match physical KV length."""
        phys = self.physical_seq_length()
        kv_length = phys + query_length
        kv_offset = max(self.cumulative_length - phys, 0)
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        """Return logical sequence length so positional embeddings / RoPE stay continuous."""
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.budget

    def reset(self) -> None:
        self.cumulative_length = 0
        self._uncommitted_count = 0
        self._hp_keys = self._hp_values = self._hp_scores = self._hp_positions = None
        self._q_k_packed = self._q_k_scale = self._q_v_packed = self._q_v_scale = None
        self._q_scores = self._q_positions = None
        self._stage_keys = self._stage_values = self._stage_positions = None
        self.is_initialized = False

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(
                f"Calling `crop` with positive value ({tokens_to_remove}) is unsupported; pass negative int."
            )
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        remove_n = abs(tokens_to_remove)
        if self._stage_keys is None or remove_n > self._stage_keys.shape[-2]:
            raise RuntimeError(
                f"Cannot rollback {remove_n} tokens: only {0 if self._stage_keys is None else self._stage_keys.shape[-2]} "
                "uncommitted tokens in staging buffer."
            )
        keep_stage = self._stage_keys.shape[-2] - remove_n
        if keep_stage == 0:
            self._stage_keys = None
            self._stage_values = None
            self._stage_positions = None
        else:
            self._stage_keys = self._stage_keys[:, :, :keep_stage, :]
            self._stage_values = self._stage_values[:, :, :keep_stage, :]
            self._stage_positions = self._stage_positions[:keep_stage]
        self.cumulative_length -= remove_n
        self._uncommitted_count = max(0, self._uncommitted_count - remove_n)

    def crop_to_length(self, logical_max_length: int) -> None:
        """Rollback uncommitted tokens back to ``logical_max_length``."""
        if not self.is_initialized or logical_max_length >= self.cumulative_length:
            return
        tokens_to_remove = self.cumulative_length - logical_max_length
        self.crop(-tokens_to_remove)

    def commit(self, layer_attention: Optional[torch.Tensor] = None) -> None:
        """Commit staged tokens, update attention scores, enforce budget, and quantize non-HP tokens."""
        if not self.is_initialized:
            return

        # 1. Gather all physically retained tokens in order: [HP, Quantized(dequantized), Stage].
        all_k_list: List[torch.Tensor] = []
        all_v_list: List[torch.Tensor] = []
        all_pos_list: List[torch.Tensor] = []
        all_scores_list: List[torch.Tensor] = []

        if self._hp_keys is not None and self._hp_keys.shape[-2] > 0:
            all_k_list.append(self._hp_keys)
            all_v_list.append(self._hp_values)
            all_pos_list.append(self._hp_positions)
            all_scores_list.append(self._hp_scores * self.score_decay)

        if self._q_k_packed is not None and self._q_k_packed.shape[-2] > 0:
            all_k_list.append(dequantize_int4_symmetric(self._q_k_packed, self._q_k_scale, self.orig_dim, self.dtype))
            all_v_list.append(dequantize_int4_symmetric(self._q_v_packed, self._q_v_scale, self.orig_dim, self.dtype))
            all_pos_list.append(self._q_positions)
            all_scores_list.append(self._q_scores * self.score_decay)

        stage_len = 0
        if self._stage_keys is not None and self._stage_keys.shape[-2] > 0:
            stage_len = self._stage_keys.shape[-2]
            all_k_list.append(self._stage_keys)
            all_v_list.append(self._stage_values)
            all_pos_list.append(self._stage_positions)
            all_scores_list.append(torch.zeros(stage_len, device=self.device, dtype=torch.float32))

        if not all_k_list:
            self._uncommitted_count = 0
            return

        all_k = torch.cat(all_k_list, dim=-2)
        all_v = torch.cat(all_v_list, dim=-2)
        all_pos = torch.cat(all_pos_list, dim=0)
        all_scores = torch.cat(all_scores_list, dim=0)
        total_len = all_k.shape[-2]

        # Clear staging immediately after merging.
        self._stage_keys = None
        self._stage_values = None
        self._stage_positions = None
        self._uncommitted_count = 0

        # 2. Update cumulative importance scores from attention weights or fallback L2 proxy.
        if layer_attention is not None:
            # layer_attention shape: (B, H_q, Q_len_before_crop, KV_len_before_crop)
            # Slice within [:q_take, :kv_take] so rejected tail draft queries/keys never pollute HH scores.
            # For long prefill chunks (q_take > 32), score from the trailing 32 committed queries to
            # eliminate the causal-triangle bias that favors early filler tokens over recent/needle tokens.
            kv_take = min(total_len, layer_attention.shape[-1])
            q_take = max(1, min(stage_len if stage_len > 0 else layer_attention.shape[-2], layer_attention.shape[-2]))
            q_start = max(0, q_take - 32)
            attn_slice = layer_attention[:, :, q_start:q_take, :kv_take].float()
            # Sum attention mass received across trailing committed queries, average across batch and heads.
            attn_mass = attn_slice.sum(dim=-2).mean(dim=(0, 1))
            all_scores[:kv_take] += attn_mass.to(all_scores.device)
        else:
            # Lightweight fallback if attention weights were omitted (e.g. SDPA at extreme lengths).
            k_norm = all_k.float().norm(dim=-1).mean(dim=(0, 1))
            all_scores += 0.05 * k_norm

        # 3. Partition indices into Sinks | Heavy-Hitters | Local Sliding Window.
        # Sort by logical position first so sinks/middle/window are cleanly ordered.
        sort_idx = torch.argsort(all_pos)
        all_k = all_k.index_select(-2, sort_idx)
        all_v = all_v.index_select(-2, sort_idx)
        all_pos = all_pos.index_select(0, sort_idx)
        all_scores = all_scores.index_select(0, sort_idx)

        sink_end = min(self.sink_tokens, total_len)
        window_start = max(sink_end, total_len - self.window_size)

        sink_indices = torch.arange(0, sink_end, device=self.device, dtype=torch.long)
        window_indices = torch.arange(window_start, total_len, device=self.device, dtype=torch.long)

        middle_len = window_start - sink_end
        if middle_len > 0 and self.heavy_hitter_k > 0:
            keep_hh = min(self.heavy_hitter_k, middle_len)
            middle_scores = all_scores[sink_end:window_start]
            _, top_rel = torch.topk(middle_scores, k=keep_hh, largest=True, sorted=False)
            hh_indices = (top_rel + sink_end).sort().values
        else:
            hh_indices = torch.empty(0, device=self.device, dtype=torch.long)

        # 4. Assign partitions to FP16 (HP) vs INT4-packed storage.
        if self.hybrid_fp16_heavy_hitters:
            hp_indices = torch.cat([sink_indices, hh_indices], dim=0)
            q_indices = window_indices
        else:
            hp_indices = torch.empty(0, device=self.device, dtype=torch.long)
            q_indices = torch.cat([sink_indices, hh_indices, window_indices], dim=0)

        if hp_indices.numel() > 0:
            self._hp_keys = all_k.index_select(-2, hp_indices)
            self._hp_values = all_v.index_select(-2, hp_indices)
            self._hp_scores = all_scores.index_select(0, hp_indices)
            self._hp_positions = all_pos.index_select(0, hp_indices)
        else:
            self._hp_keys = self._hp_values = self._hp_scores = self._hp_positions = None

        if q_indices.numel() > 0:
            q_k = all_k.index_select(-2, q_indices)
            q_v = all_v.index_select(-2, q_indices)
            self._q_k_packed, self._q_k_scale, _ = quantize_int4_symmetric(q_k, axis=self.per_channel_axis)
            self._q_v_packed, self._q_v_scale, _ = quantize_int4_symmetric(q_v, axis=self.per_channel_axis)
            self._q_scores = all_scores.index_select(0, q_indices)
            self._q_positions = all_pos.index_select(0, q_indices)
        else:
            self._q_k_packed = self._q_k_scale = self._q_v_packed = self._q_v_scale = None
            self._q_scores = self._q_positions = None

    def retained_logical_positions(self) -> torch.Tensor:
        """Return sorted logical token positions currently retained in this layer."""
        pos_list: List[torch.Tensor] = []
        if self._hp_positions is not None and self._hp_positions.numel() > 0:
            pos_list.append(self._hp_positions)
        if self._q_positions is not None and self._q_positions.numel() > 0:
            pos_list.append(self._q_positions)
        if self._stage_positions is not None and self._stage_positions.numel() > 0:
            pos_list.append(self._stage_positions)
        if not pos_list:
            return torch.empty(0, dtype=torch.long)
        return torch.cat(pos_list, dim=0).sort().values

    def memory_bytes(self) -> int:
        """Total bytes used by FP16 sinks/heavy-hitters + packed INT4 payloads + scales."""
        total = 0
        for t in (self._hp_keys, self._hp_values, self._stage_keys, self._stage_values):
            if t is not None:
                total += t.numel() * t.element_size()
        for t in (self._q_k_packed, self._q_k_scale, self._q_v_packed, self._q_v_scale):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def fp16_equivalent_bytes(self) -> int:
        """Equivalent FP16 KV-cache byte footprint if all cumulative tokens were kept in FP16."""
        if not self.is_initialized:
            return 0
        ref = self._hp_keys if self._hp_keys is not None else self._q_k_packed
        if ref is None:
            ref = self._stage_keys
        if ref is None:
            return 0
        b, h = ref.shape[0], ref.shape[1]
        return 2 * b * h * self.cumulative_length * self.orig_dim * 2


class SparseEvictionCache(Cache):
    """Hybrid Attention-Sink + Heavy-Hitter + Sliding-Window KV-Cache with INT4 quantization."""

    def __init__(
        self,
        sink_tokens: int = 4,
        window_size: int = 256,
        heavy_hitter_k: int = 256,
        score_decay: float = 0.98,
        hybrid_fp16_heavy_hitters: bool = True,
        per_channel_axis: str = "channel",
    ) -> None:
        self.sink_tokens = sink_tokens
        self.window_size = window_size
        self.heavy_hitter_k = heavy_hitter_k
        self.score_decay = score_decay
        self.hybrid_fp16_heavy_hitters = hybrid_fp16_heavy_hitters
        self.per_channel_axis = per_channel_axis
        super().__init__(
            layer_class_to_replicate=partial(
                SparseEvictionLayer,
                sink_tokens=sink_tokens,
                window_size=window_size,
                heavy_hitter_k=heavy_hitter_k,
                score_decay=score_decay,
                hybrid_fp16_heavy_hitters=hybrid_fp16_heavy_hitters,
                per_channel_axis=per_channel_axis,
            )
        )

    @property
    def budget(self) -> int:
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
        """Commit staged tokens and run eviction/quantization across all layers."""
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
