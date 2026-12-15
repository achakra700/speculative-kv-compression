"""Unit tests for INT4 KV-cache quantization and Hybrid Sparse Eviction KV-cache."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.kv_cache.quantized_cache import (
    QuantizedKVCache,
    dequantize_int4_symmetric,
    pack_int4,
    quantize_int4_symmetric,
    unpack_int4,
)
from src.kv_cache.sparse_eviction import SparseEvictionCache
from src.speculative.rejection_sampling import autoregressive_decode, speculative_decode


def test_int4_pack_unpack_roundtrip() -> None:
    """Bit-packing signed values in [-7, 7] must be 100% lossless for even and odd head dims."""
    for head_dim in (64, 65):
        q = torch.randint(-7, 8, (1, 4, 16, head_dim), dtype=torch.int8)
        packed, orig_dim = pack_int4(q)
        assert packed.dtype == torch.uint8
        assert packed.shape[-1] == (head_dim + 1) // 2
        unpacked = unpack_int4(packed, orig_dim)
        assert torch.equal(q, unpacked)


def test_int4_quantization_error_bounds_and_shapes() -> None:
    """Verify per-channel symmetric INT4 quantization error bound and compression ratio."""
    torch.manual_seed(0)
    x = torch.randn(1, 8, 128, 64, dtype=torch.float16)
    packed, scale, orig_dim = quantize_int4_symmetric(x, axis="channel")
    assert packed.shape == (1, 8, 128, 32)
    assert scale.shape == (1, 8, 1, 64)
    assert orig_dim == 64

    x_hat = dequantize_int4_symmetric(packed, scale, orig_dim, target_dtype=x.dtype)
    assert x_hat.shape == x.shape
    assert x_hat.dtype == x.dtype

    # Theoretical max per-element quantization error is <= max(|channel|) / 14 (+ fp16 eps).
    max_per_channel = x.abs().amax(dim=-2, keepdim=True)
    max_err = (x - x_hat).abs()
    assert torch.all(max_err <= (max_per_channel / 14.0) + 1e-2)

    rel_rmse = ((x - x_hat).float().pow(2).mean().sqrt() / x.float().pow(2).mean().sqrt()).item()
    assert rel_rmse < 0.18, f"Unexpectedly high INT4 relative RMSE: {rel_rmse:.4f}"


def test_quantized_kv_cache_update_crop_and_memory() -> None:
    """Verify QuantizedKVCache update, rollback crop, and memory compression ratio."""
    cache = QuantizedKVCache(group_size=32, per_channel_axis="channel")
    k1 = torch.randn(1, 4, 40, 64, dtype=torch.float16)
    v1 = torch.randn(1, 4, 40, 64, dtype=torch.float16)
    out_k1, out_v1 = cache.update(k1, v1, layer_idx=0)
    assert out_k1.shape == (1, 4, 40, 64)
    assert out_v1.shape == (1, 4, 40, 64)
    assert cache.get_seq_length(0) == 40

    k2 = torch.randn(1, 4, 5, 64, dtype=torch.float16)
    v2 = torch.randn(1, 4, 5, 64, dtype=torch.float16)
    out_k2, out_v2 = cache.update(k2, v2, layer_idx=0)
    assert out_k2.shape == (1, 4, 45, 64)
    assert cache.get_seq_length(0) == 45

    # Speculative rollback of 3 rejected tokens.
    cache.crop_to_length(42)
    assert cache.get_seq_length(0) == 42
    assert cache.compression_ratio() >= 3.0


def test_sparse_eviction_budget_sinks_and_heavy_hitters() -> None:
    """Verify SparseEvictionCache enforces budget, keeps 4 sinks, and prioritizes Heavy-Hitters."""
    cache = SparseEvictionCache(
        sink_tokens=4,
        window_size=8,
        heavy_hitter_k=4,
        keep_ratio=None,
        score_decay=1.0,
        hybrid_fp16_heavy_hitters=True,
    )
    assert cache.budget == 16

    # Prefill 32 tokens.
    k = torch.randn(1, 4, 32, 64, dtype=torch.float16)
    v = torch.randn(1, 4, 32, 64, dtype=torch.float16)
    cache.update(k, v, layer_idx=0)

    # Synthesize attention map giving high mass to positions 10 and 15 (middle region).
    attn = torch.zeros(1, 4, 32, 32, dtype=torch.float32)
    attn[:, :, :, 10] = 5.0
    attn[:, :, :, 15] = 4.0
    attn[:, :, :, 7] = 3.0
    attn[:, :, :, 20] = 2.0
    cache.commit(attentions=(attn,))

    layer = cache.layers[0]
    assert cache.get_seq_length(0) == 32
    assert cache.physical_seq_length(0) == 16  # Enforces budget = 4 + 4 + 8 = 16

    retained = layer.retained_logical_positions().tolist()
    # First 4 sink tokens must always be retained.
    for sink_pos in (0, 1, 2, 3):
        assert sink_pos in retained
    # Last 8 window tokens (24..31) must be retained.
    for win_pos in range(24, 32):
        assert win_pos in retained
    # Top-4 Heavy Hitters (7, 10, 15, 20) must be retained.
    for hh_pos in (7, 10, 15, 20):
        assert hh_pos in retained
    assert layer._hp_keys.dtype == torch.float16
    assert layer._q_k_packed.dtype == torch.uint8
    assert cache.compression_ratio() > 1.5


def test_sparse_eviction_speculative_rollback() -> None:
    """Verify rollback before commit removes uncommitted draft tokens cleanly."""
    cache = SparseEvictionCache(sink_tokens=4, window_size=8, heavy_hitter_k=4, keep_ratio=None)
    k0 = torch.randn(1, 2, 20, 32, dtype=torch.float16)
    v0 = torch.randn(1, 2, 20, 32, dtype=torch.float16)
    cache.update(k0, v0, layer_idx=0)
    cache.commit()
    assert cache.physical_seq_length(0) == 16
    assert cache.get_seq_length(0) == 20

    # Simulate speculative verify of 5 tokens, followed by rollback of 3 rejected tokens.
    k_spec = torch.randn(1, 2, 5, 32, dtype=torch.float16)
    v_spec = torch.randn(1, 2, 5, 32, dtype=torch.float16)
    full_k, _ = cache.update(k_spec, v_spec, layer_idx=0)
    assert full_k.shape[-2] == 21  # 16 committed + 5 staged
    assert cache.get_seq_length(0) == 25

    cache.crop_to_length(22)  # Keep 2 of the 5 staged tokens.
    assert cache.get_seq_length(0) == 22
    cache.commit()
    assert cache.physical_seq_length(0) == 18  # 16 compressed prompt + 2 active decode tokens
    assert cache.get_seq_length(0) == 22


def test_gpt2_end_to_end_with_quantized_and_sparse_caches() -> None:
    """End-to-end integration test running gpt2 with QuantizedKVCache and SparseEvictionCache."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2", torch_dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    prompt = " ".join(["The quick brown fox jumps over the lazy dog."] * 6)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    assert input_ids.shape[1] > 40

    q_cache = QuantizedKVCache(group_size=16)
    q_out = autoregressive_decode(
        model=model,
        input_ids=input_ids,
        max_new_tokens=10,
        temperature=0.0,
        past_key_values=q_cache,
    )
    assert q_out.num_generated_tokens == 10
    assert q_cache.compression_ratio() > 1.5

    s_target = SparseEvictionCache(
        sink_tokens=4, window_size=16, heavy_hitter_k=8, keep_ratio=None, hybrid_fp16_heavy_hitters=True
    )
    s_draft = QuantizedKVCache(group_size=16)
    s_out = speculative_decode(
        target_model=model,
        draft_model=model,
        input_ids=input_ids,
        max_new_tokens=12,
        gamma=3,
        temperature=0.0,
        target_cache=s_target,
        draft_cache=s_draft,
        need_target_attentions=True,
    )
    assert s_out.num_generated_tokens == 12
    assert s_target.physical_seq_length(0) <= s_target.budget + 12
    assert s_target.compression_ratio() > 0.9


def test_long_context_4096_compression_ratios() -> None:
    """Verify 4096-token prompt eviction + quantization achieves >=8x (uniform) and >=5x (hybrid)."""
    torch.manual_seed(0)
    k = torch.randn(1, 2, 4096, 128, dtype=torch.float16)
    v = torch.randn(1, 2, 4096, 128, dtype=torch.float16)

    # 1. spec_compressed_kv: 30% retained, all retained tokens in packed INT4.
    c_uniform = SparseEvictionCache(
        sink_tokens=4,
        window_size=64,
        keep_ratio=0.30,
        min_budget=256,
        hybrid_fp16_heavy_hitters=False,
    )
    c_uniform.update(k, v, layer_idx=0)
    c_uniform.commit()
    assert c_uniform.physical_seq_length(0) == int(4096 * 0.30)
    assert c_uniform.compression_ratio() >= 8.0, f"Uniform ratio too low: {c_uniform.compression_ratio():.2f}x"

    # 2. spec_adaptive_hybrid: 30% retained, sinks + recent 64 + top 15% HH in FP16, rest INT4.
    c_hybrid = SparseEvictionCache(
        sink_tokens=4,
        window_size=64,
        keep_ratio=0.30,
        min_budget=256,
        hybrid_hh_fp16_ratio=0.15,
        hybrid_fp16_heavy_hitters=True,
    )
    c_hybrid.update(k, v, layer_idx=0)
    c_hybrid.commit()
    assert c_hybrid.physical_seq_length(0) == int(4096 * 0.30)
    assert c_hybrid.compression_ratio() >= 5.0, f"Hybrid ratio too low: {c_hybrid.compression_ratio():.2f}x"
