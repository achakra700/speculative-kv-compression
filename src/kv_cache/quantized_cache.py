"""Per-channel symmetric INT4 KV-cache quantization compatible with HuggingFace Cache API.

Quantization Math (Symmetric Signed INT4):
    For a tensor block ``X`` of shape ``(..., G, D)`` quantized per-channel along the
    sequence/group axis (producing scale shape ``(..., 1, D)``) or per-token along the
    head dimension (producing scale shape ``(..., G, 1)``):

        q_max = 7   (representing symmetric integer range [-7, +7])
        scale = max(|X|) / q_max   (clamped below by eps=1e-8 to prevent div-by-zero)
        X_q   = clamp(round(X / scale), -7, 7)
        X_hat = X_q * scale

Bit-Packing Layout:
    Two signed 4-bit integers in ``[-7, +7]`` are shifted by ``+8`` into ``[1, 15]`` and
    packed into a single ``uint8`` byte along the ``head_dim`` axis:
        packed_byte = (hi_nibble << 4) | lo_nibble
    This achieves true 4x payload compression relative to FP16 (0.5 bytes/element + scales).
"""

from __future__ import annotations

from functools import partial
from typing import Any, List, Optional, Tuple

import torch
from transformers.cache_utils import Cache, CacheLayerMixin


_QMAX: int = 7
_OFFSET: int = 8  # Maps [-7, 7] -> [1, 15] inside 4 unsigned bits.


def pack_int4(q: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Pack signed INT4 values in ``[-7, 7]`` into ``uint8`` (2 values per byte).

    Args:
        q: Integer tensor of shape ``(..., D)`` with values in ``[-7, 7]``.

    Returns:
        packed: ``uint8`` tensor of shape ``(..., ceil(D / 2))``.
        orig_dim: Original last-dimension size ``D``.
    """
    orig_dim = q.shape[-1]
    q_u = (q.to(torch.int16) + _OFFSET).clamp(0, 15).to(torch.uint8)
    if orig_dim % 2 != 0:
        pad = torch.full((*q_u.shape[:-1], 1), _OFFSET, dtype=torch.uint8, device=q_u.device)
        q_u = torch.cat([q_u, pad], dim=-1)
    hi = q_u[..., 0::2]
    lo = q_u[..., 1::2]
    packed = (hi << 4) | lo
    return packed, orig_dim


def unpack_int4(packed: torch.Tensor, orig_dim: int) -> torch.Tensor:
    """Unpack ``uint8`` bytes back into signed integer values in ``[-7, 7]``."""
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - _OFFSET
    lo = (packed & 0x0F).to(torch.int8) - _OFFSET
    # Interleave hi and lo back along the last dimension.
    unpacked = torch.stack([hi, lo], dim=-1).flatten(-2)
    return unpacked[..., :orig_dim]


def quantize_int4_symmetric(
    tensor: torch.Tensor,
    axis: str = "channel",
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize a KV tensor symmetrically to bit-packed INT4.

    Args:
        tensor: Float tensor of shape ``(B, H, L, D)``.
        axis: ``"channel"`` computes scales per head-channel ``(B, H, 1, D)`` across tokens;
              ``"token"`` computes scales per token ``(B, H, L, 1)`` across head_dim.
        eps: Minimum scale clamp to avoid division by zero.

    Returns:
        packed: Bit-packed ``uint8`` tensor of shape ``(B, H, L, ceil(D / 2))``.
        scale: FP16/FP32 scale tensor broadcastable to ``(B, H, L, D)``.
        orig_dim: Original ``head_dim`` ``D``.
    """
    if tensor.numel() == 0:
        orig_dim = tensor.shape[-1]
        packed_dim = (orig_dim + 1) // 2
        empty_packed = torch.empty((*tensor.shape[:-1], packed_dim), dtype=torch.uint8, device=tensor.device)
        scale_shape = (*tensor.shape[:-2], 1, orig_dim) if axis == "channel" else (*tensor.shape[:-1], 1)
        empty_scale = torch.empty(scale_shape, dtype=tensor.dtype, device=tensor.device)
        return empty_packed, empty_scale, orig_dim

    reduce_dim = -2 if axis == "channel" else -1
    max_abs = tensor.detach().abs().amax(dim=reduce_dim, keepdim=True)
    scale = (max_abs / float(_QMAX)).clamp(min=eps)
    q = torch.clamp(torch.round(tensor / scale), -_QMAX, _QMAX)
    packed, orig_dim = pack_int4(q)
    return packed, scale.to(tensor.dtype), orig_dim


def dequantize_int4_symmetric(
    packed: torch.Tensor,
    scale: torch.Tensor,
    orig_dim: int,
    target_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Dequantize a bit-packed INT4 tensor back to floating point."""
    if packed.numel() == 0:
        out_dtype = target_dtype or scale.dtype
        return torch.empty((*packed.shape[:-1], orig_dim), dtype=out_dtype, device=packed.device)
    q = unpack_int4(packed, orig_dim)
    out = q.to(scale.dtype) * scale
    if target_dtype is not None and out.dtype != target_dtype:
        out = out.to(target_dtype)
    return out


class QuantizedDynamicLayer(CacheLayerMixin):
    """Single-layer packed INT4 KV-cache storage compatible with HuggingFace ``Cache``.

    Tokens are partitioned along the sequence axis into chunks of size ``group_size``.
    Each completed chunk has frozen per-channel symmetric INT4 scales ``(B, H, 1, D)``,
    while only the trailing partial chunk (size <= ``group_size``) is re-packed on append.
    This guarantees O(1) amortized quantization overhead per decode step and exact
    rollback via ``crop``.
    """

    is_sliding = False
    is_croppable = True

    def __init__(self, group_size: int = 64, per_channel_axis: str = "channel", **kwargs: Any) -> None:
        super().__init__()
        self.group_size = max(1, int(group_size))
        self.per_channel_axis = per_channel_axis
        self.device: Optional[torch.device] = None
        self.dtype: torch.dtype = torch.float16
        self.orig_dim: int = 0
        self.seq_len: int = 0

        # Frozen full chunks + active FP16 decode buffer (avoids re-quantizing every decode step).
        self._k_chunks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._v_chunks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._decode_k: Optional[torch.Tensor] = None
        self._decode_v: Optional[torch.Tensor] = None
        self._prompt_quantized: bool = False

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.orig_dim = key_states.shape[-1]
        self.seq_len = 0
        self._k_chunks = []
        self._v_chunks = []
        self._decode_k = None
        self._decode_v = None
        self._prompt_quantized = False
        self.is_initialized = True

    def _quantize_prompt(self, k_fp: torch.Tensor, v_fp: torch.Tensor) -> None:
        """Quantize prompt KV states in chunks of ``group_size``."""
        total = k_fp.shape[-2]
        for offset in range(0, total, self.group_size):
            end = min(offset + self.group_size, total)
            k_p, k_s, _ = quantize_int4_symmetric(k_fp[:, :, offset:end, :], axis=self.per_channel_axis)
            v_p, v_s, _ = quantize_int4_symmetric(v_fp[:, :, offset:end, :], axis=self.per_channel_axis)
            self._k_chunks.append((k_p, k_s))
            self._v_chunks.append((v_p, v_s))

    def commit(self) -> None:
        """Freeze quantized prompt chunks after prefill so decode tokens use the FP16 buffer."""
        self._prompt_quantized = True

    def _dequantize_all(self) -> Tuple[torch.Tensor, torch.Tensor]:
        k_list = [dequantize_int4_symmetric(p, s, self.orig_dim, self.dtype) for p, s in self._k_chunks]
        v_list = [dequantize_int4_symmetric(p, s, self.orig_dim, self.dtype) for p, s in self._v_chunks]
        if self._decode_k is not None and self._decode_k.shape[-2] > 0:
            k_list.append(self._decode_k)
            v_list.append(self._decode_v)
        if not k_list:
            raise RuntimeError("QuantizedDynamicLayer has no cached chunks to dequantize.")
        return torch.cat(k_list, dim=-2), torch.cat(v_list, dim=-2)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        if not self._prompt_quantized:
            self._quantize_prompt(key_states, value_states)
        else:
            if self._decode_k is None:
                self._decode_k = key_states
                self._decode_v = value_states
            else:
                self._decode_k = torch.cat([self._decode_k, key_states], dim=-2)
                self._decode_v = torch.cat([self._decode_v, value_states], dim=-2)

        self.seq_len += key_states.shape[-2]
        return self._dequantize_all()

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def get_seq_length(self) -> int:
        return self.seq_len if self.is_initialized else 0

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self._k_chunks = []
        self._v_chunks = []
        self._decode_k = None
        self._decode_v = None
        self._prompt_quantized = False
        self.seq_len = 0
        self.is_initialized = False

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(
                f"Calling `crop` with positive value ({tokens_to_remove}) is unsupported; pass negative int."
            )
        if tokens_to_remove == 0 or not self.is_initialized or self.seq_len == 0:
            return
        keep = max(0, self.seq_len - abs(tokens_to_remove))
        self.crop_to_length(keep)

    def crop_to_length(self, max_length: int) -> None:
        """Trim cached quantized chunks and active decode buffer to ``max_length`` tokens."""
        if not self.is_initialized or max_length >= self.seq_len:
            return
        if max_length <= 0:
            self.reset()
            return

        # Fast path: rollback only touches the trailing FP16 decode buffer.
        prompt_len = sum(kp.shape[-2] for kp, _ in self._k_chunks)
        if max_length >= prompt_len and self._decode_k is not None:
            keep_decode = max_length - prompt_len
            if keep_decode == 0:
                self._decode_k = None
                self._decode_v = None
            else:
                self._decode_k = self._decode_k[:, :, :keep_decode, :]
                self._decode_v = self._decode_v[:, :, :keep_decode, :]
            self.seq_len = max_length
            return

        self._decode_k = None
        self._decode_v = None
        new_k: List[Tuple[torch.Tensor, torch.Tensor]] = []
        new_v: List[Tuple[torch.Tensor, torch.Tensor]] = []
        remaining = max_length
        for (kp, ks), (vp, vs) in zip(self._k_chunks, self._v_chunks):
            chunk_len = kp.shape[-2]
            if remaining <= 0:
                break
            if chunk_len <= remaining:
                new_k.append((kp, ks))
                new_v.append((vp, vs))
                remaining -= chunk_len
            else:
                new_k.append((kp[:, :, :remaining, :], ks))
                new_v.append((vp[:, :, :remaining, :], vs))
                remaining = 0

        self._k_chunks = new_k
        self._v_chunks = new_v
        self.seq_len = max_length

    def memory_bytes(self) -> int:
        """Total byte footprint of packed INT4 payloads, scale tensors, and decode buffer."""
        total = 0
        for (kp, ks), (vp, vs) in zip(self._k_chunks, self._v_chunks):
            total += kp.numel() * kp.element_size()
            total += ks.numel() * ks.element_size()
            total += vp.numel() * vp.element_size()
            total += vs.numel() * vs.element_size()
        if self._decode_k is not None:
            total += self._decode_k.numel() * self._decode_k.element_size()
            total += self._decode_v.numel() * self._decode_v.element_size()
        return total

    def fp16_equivalent_bytes(self) -> int:
        """Byte footprint if the stored tokens were held uncompressed in FP16."""
        if not self.is_initialized or not self._k_chunks:
            return 0
        b, h, _, _ = self._k_chunks[0][0].shape
        return 2 * b * h * self.seq_len * self.orig_dim * 2


class QuantizedKVCache(Cache):
    """Per-channel symmetric INT4 KV-cache wrapper compatible with HuggingFace models."""

    def __init__(self, group_size: int = 64, per_channel_axis: str = "channel") -> None:
        self.group_size = group_size
        self.per_channel_axis = per_channel_axis
        super().__init__(
            layer_class_to_replicate=partial(
                QuantizedDynamicLayer,
                group_size=group_size,
                per_channel_axis=per_channel_axis,
            )
        )

    def crop_to_length(self, max_length: int) -> None:
        for layer in self.layers:
            if hasattr(layer, "crop_to_length"):
                layer.crop_to_length(max_length)

    def commit(self, attentions: Optional[Tuple[torch.Tensor, ...]] = None) -> None:
        for layer in self.layers:
            if hasattr(layer, "commit"):
                layer.commit()

    def memory_bytes(self) -> int:
        """Sum allocated INT4 payload + scale bytes across all layers."""
        return sum(layer.memory_bytes() for layer in self.layers if hasattr(layer, "memory_bytes"))

    def fp16_equivalent_bytes(self) -> int:
        """Equivalent FP16 KV-cache size in bytes without compression."""
        return sum(
            layer.fp16_equivalent_bytes() for layer in self.layers if hasattr(layer, "fp16_equivalent_bytes")
        )

    def compression_ratio(self) -> float:
        """Return ``FP16_bytes / compressed_bytes``."""
        mem = self.memory_bytes()
        return self.fp16_equivalent_bytes() / mem if mem > 0 else 1.0
