"""Inference profiler measuring TTFT, ITL, TPS, Peak VRAM, Acceptance Rate (alpha), and KL."""

from __future__ import annotations

import csv
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from transformers import DynamicCache

from src.kv_cache.quantized_cache import QuantizedKVCache
from src.kv_cache.sparse_eviction import SparseEvictionCache, attach_snapkv_hooks, remove_snapkv_hooks
from src.speculative.adaptive_lookahead import AdaptiveLookaheadController
from src.speculative.rejection_sampling import (
    SpeculativeOutput,
    autoregressive_decode,
    speculative_decode,
)


BASELINE_NAMES = (
    "baseline_ar",
    "spec_fp16",
    "spec_compressed_kv",
    "spec_adaptive_hybrid",
)


@dataclass
class BenchmarkRunResult:
    """Structured telemetry record for one (baseline, context_length, prompt) trial."""

    baseline: str
    context_length: int
    prompt_idx: int
    seed: int
    num_generated_tokens: int
    ttft_ms: float
    itl_ms: float
    tokens_per_sec: float
    total_time_s: float
    peak_vram_mb: float
    kv_cache_mb: float
    fp16_kv_cache_mb: float
    compression_ratio: float
    acceptance_rate: float
    mean_kl_divergence: float
    mean_lookahead_k: float


def build_prompt_ids_for_length(
    tokenizer: Any,
    target_length: int,
    seed_text: str,
    device: torch.device,
) -> torch.Tensor:
    """Construct a deterministic prompt tensor of exact token length ``target_length``."""
    base_ids = tokenizer(seed_text, return_tensors="pt", add_special_tokens=False).input_ids
    if base_ids.shape[1] == 0:
        base_ids = torch.tensor([[tokenizer.eos_token_id or 0]], dtype=torch.long)
    repeats = (target_length // base_ids.shape[1]) + 1
    repeated = base_ids.repeat(1, repeats)[:, :target_length]
    return repeated.to(device)


def _estimate_dynamic_cache_bytes(cache: DynamicCache) -> int:
    """Compute exact byte footprint of a HuggingFace DynamicCache."""
    total = 0
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if isinstance(k, torch.Tensor):
                total += k.numel() * k.element_size()
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    elif hasattr(cache, "key_cache"):
        for k, v in zip(cache.key_cache, cache.value_cache):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
    return total


def _cache_memory_stats(cache: Any) -> Tuple[float, float, float]:
    """Return ``(actual_mb, fp16_equiv_mb, compression_ratio)`` for any cache object."""
    if hasattr(cache, "memory_bytes") and hasattr(cache, "fp16_equivalent_bytes"):
        actual = float(cache.memory_bytes())
        fp16 = float(cache.fp16_equivalent_bytes())
        ratio = fp16 / actual if actual > 0.0 else 1.0
        return actual / (1024.0 * 1024.0), fp16 / (1024.0 * 1024.0), ratio

    if isinstance(cache, DynamicCache):
        actual = float(_estimate_dynamic_cache_bytes(cache))
        return actual / (1024.0 * 1024.0), actual / (1024.0 * 1024.0), 1.0

    return 0.0, 0.0, 1.0


def create_caches_for_baseline(
    baseline: str,
    cfg: Dict[str, Any],
) -> Tuple[Any, Optional[Any], Optional[AdaptiveLookaheadController], bool]:
    """Instantiate target cache, draft cache, lookahead policy, and attention flag."""
    kv_cfg = cfg.get("kv_cache", {})
    spec_cfg = cfg.get("speculative", {})

    if baseline == "baseline_ar":
        return DynamicCache(), None, None, False

    if baseline == "spec_fp16":
        return DynamicCache(), DynamicCache(), None, False

    if baseline == "spec_compressed_kv":
        target_cache = SparseEvictionCache(
            sink_tokens=kv_cfg.get("sink_tokens", 4),
            window_size=kv_cfg.get("window_size", 64),
            heavy_hitter_k=kv_cfg.get("heavy_hitter_k", 256),
            keep_ratio=kv_cfg.get("keep_ratio", 0.30),
            min_budget=kv_cfg.get("min_budget", 256),
            hybrid_hh_fp16_ratio=kv_cfg.get("hybrid_hh_fp16_ratio", 0.15),
            obs_window=kv_cfg.get("obs_window", 32),
            score_decay=kv_cfg.get("score_decay", 0.98),
            hybrid_fp16_heavy_hitters=False,
            per_channel_axis=kv_cfg.get("per_channel_axis", "channel"),
        )
        draft_cache = QuantizedKVCache(
            group_size=kv_cfg.get("group_size", 64),
            per_channel_axis=kv_cfg.get("per_channel_axis", "channel"),
        )
        return target_cache, draft_cache, None, False

    if baseline == "spec_adaptive_hybrid":
        target_cache = SparseEvictionCache(
            sink_tokens=kv_cfg.get("sink_tokens", 4),
            window_size=kv_cfg.get("window_size", 64),
            heavy_hitter_k=kv_cfg.get("heavy_hitter_k", 256),
            keep_ratio=kv_cfg.get("keep_ratio", 0.30),
            min_budget=kv_cfg.get("min_budget", 256),
            hybrid_hh_fp16_ratio=kv_cfg.get("hybrid_hh_fp16_ratio", 0.15),
            obs_window=kv_cfg.get("obs_window", 32),
            score_decay=kv_cfg.get("score_decay", 0.98),
            hybrid_fp16_heavy_hitters=True,
            per_channel_axis=kv_cfg.get("per_channel_axis", "channel"),
        )
        draft_cache = QuantizedKVCache(
            group_size=kv_cfg.get("group_size", 64),
            per_channel_axis=kv_cfg.get("per_channel_axis", "channel"),
        )
        la_cfg = spec_cfg.get("adaptive_lookahead", {})
        controller = AdaptiveLookaheadController(
            k_min=la_cfg.get("k_min", 1),
            k_max=la_cfg.get("k_max", 8),
            k_init=la_cfg.get("k_init", spec_cfg.get("gamma", 4)),
            entropy_low=la_cfg.get("entropy_low", 0.75),
            entropy_high=la_cfg.get("entropy_high", 2.25),
            kl_threshold=la_cfg.get("kl_threshold", 0.25),
            ema_decay=la_cfg.get("ema_decay", 0.3),
        )
        return target_cache, draft_cache, controller, False

    raise ValueError(f"Unknown baseline '{baseline}'. Expected one of {BASELINE_NAMES}.")


def _should_use_attentions(model: torch.nn.Module, need_attentions: bool, context_length: int) -> bool:
    """Only request explicit attention matrices when model is in eager mode and memory-safe."""
    if not need_attentions:
        return False
    attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", "eager")
    if attn_impl != "eager":
        return False
    # For long contexts on GPUs, eager prefill matrices with chunking are safe up to 4k,
    # while >4k can rely on SparseEvictionCache's lightweight key-norm proxy if SDPA is active.
    return context_length <= 4096


def profile_single_run(
    baseline: str,
    target_model: torch.nn.Module,
    draft_model: Optional[torch.nn.Module],
    input_ids: torch.Tensor,
    cfg: Dict[str, Any],
    eos_token_id: Optional[int],
    prompt_idx: int = 0,
    seed: int = 42,
) -> BenchmarkRunResult:
    """Profile one decoding run and return exact latency, VRAM, alpha, and KL metrics."""
    device = input_ids.device
    context_length = int(input_ids.shape[1])
    spec_cfg = cfg.get("speculative", {})
    max_new_tokens = int(cfg.get("benchmarks", {}).get("max_new_tokens", spec_cfg.get("max_new_tokens", 64)))
    gamma = int(spec_cfg.get("gamma", 4))
    temperature = float(spec_cfg.get("temperature", 0.0))
    top_p = float(spec_cfg.get("top_p", 1.0))

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    target_cache, draft_cache, controller, _ = create_caches_for_baseline(baseline, cfg)
    hooks = (
        attach_snapkv_hooks(target_model, target_cache, obs_window=cfg.get("kv_cache", {}).get("obs_window", 32))
        if isinstance(target_cache, SparseEvictionCache)
        else []
    )

    try:
        if baseline == "baseline_ar":
            out: SpeculativeOutput = autoregressive_decode(
                model=target_model,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id,
                past_key_values=target_cache,
                need_attentions=False,
            )
            mean_k = 0.0
        else:
            assert draft_model is not None
            out = speculative_decode(
                target_model=target_model,
                draft_model=draft_model,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                gamma=gamma,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id,
                target_cache=target_cache,
                draft_cache=draft_cache,
                lookahead_policy=controller,
                need_target_attentions=False,
            )
            if controller is not None and controller.history:
                mean_k = controller.summary()["mean_k"]
            else:
                mean_k = float(gamma)
    finally:
        remove_snapkv_hooks(hooks)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    kv_mb, fp16_kv_mb, comp_ratio = _cache_memory_stats(target_cache)

    num_gen = out.num_generated_tokens
    ttft_ms = out.ttft_s * 1000.0
    itl_ms = out.mean_itl_s * 1000.0
    tps = out.tokens_per_sec
    total_s = out.total_time_s
    acc_rate = out.acceptance_rate
    mean_kl = out.mean_kl_divergence

    # Free caches immediately so peak VRAM doesn't bleed into the next baseline.
    del target_cache, draft_cache, out
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    return BenchmarkRunResult(
        baseline=baseline,
        context_length=context_length,
        prompt_idx=prompt_idx,
        seed=seed,
        num_generated_tokens=num_gen,
        ttft_ms=ttft_ms,
        itl_ms=itl_ms,
        tokens_per_sec=tps,
        total_time_s=total_s,
        peak_vram_mb=peak_vram_mb,
        kv_cache_mb=kv_mb,
        fp16_kv_cache_mb=fp16_kv_mb,
        compression_ratio=comp_ratio,
        acceptance_rate=acc_rate,
        mean_kl_divergence=mean_kl,
        mean_lookahead_k=mean_k,
    )


DEFAULT_PROMPTS = [
    (
        "Large language models process long contexts using key-value caching during autoregressive "
        "generation. When memory bandwidth becomes the primary bottleneck, speculative decoding "
        "improves arithmetic intensity by verifying multiple draft tokens in parallel. "
    ),
    (
        "def binary_search(arr, target):\n"
        "    left, right = 0, len(arr) - 1\n"
        "    while left <= right:\n"
        "        mid = (left + right) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
    ),
    (
        "In systems engineering, balancing latency, throughput, and memory footprint requires "
        "careful quantization of model states while preserving salient attention sinks and heavy hitters. "
    ),
]


def run_benchmark_suite(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    tokenizer: Any,
    cfg: Dict[str, Any],
    baselines: List[str],
    seed: int = 42,
    progress_callback: Optional[Callable[[BenchmarkRunResult], None]] = None,
) -> List[BenchmarkRunResult]:
    """Run all requested baselines across all configured context lengths and prompts."""
    device = next(target_model.parameters()).device
    max_pos = getattr(target_model.config, "max_position_embeddings", 32768)
    bench_cfg = cfg.get("benchmarks", {})
    context_lengths = [int(c) for c in bench_cfg.get("context_lengths", [128])]
    num_prompts = int(bench_cfg.get("num_prompts", 2))
    max_new = int(bench_cfg.get("max_new_tokens", 32))
    warmup_runs = int(bench_cfg.get("warmup_runs", 2 if device.type == "cuda" else 1))
    if device.type == "cuda" and warmup_runs < 2:
        warmup_runs = 2

    # Untimed warmup forward passes to stabilize CUDA kernels / allocator before timing.
    if warmup_runs > 0:
        warmup_ids = build_prompt_ids_for_length(tokenizer, 32, DEFAULT_PROMPTS[0], device=device)
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = target_model(warmup_ids, use_cache=False)
                if draft_model is not target_model:
                    _ = draft_model(warmup_ids, use_cache=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Ensure prompt + max_new fits within model context limit (e.g. 1024 for GPT-2).
    safe_contexts: List[int] = []
    for ctx in context_lengths:
        if ctx + max_new <= max_pos:
            safe_contexts.append(ctx)
        else:
            capped = max(32, max_pos - max_new - 8)
            if capped not in safe_contexts:
                safe_contexts.append(capped)

    results: List[BenchmarkRunResult] = []
    for ctx_len in safe_contexts:
        for p_idx in range(num_prompts):
            seed_text = DEFAULT_PROMPTS[p_idx % len(DEFAULT_PROMPTS)]
            input_ids = build_prompt_ids_for_length(tokenizer, ctx_len, seed_text, device=device)
            for baseline in baselines:
                res = profile_single_run(
                    baseline=baseline,
                    target_model=target_model,
                    draft_model=draft_model,
                    input_ids=input_ids,
                    cfg=cfg,
                    eos_token_id=tokenizer.eos_token_id,
                    prompt_idx=p_idx,
                    seed=seed,
                )
                results.append(res)
                if progress_callback is not None:
                    progress_callback(res)
    return results


def save_benchmark_results(results: List[BenchmarkRunResult], output_dir: Path) -> Tuple[Path, Path]:
    """Persist per-trial JSON logs and aggregated CSV summary tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "metrics.json"
    csv_path = output_dir / "summary.csv"

    records = [asdict(r) for r in results]
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Group by (baseline, context_length) for CSV summary.
    grouped: Dict[Tuple[str, int], List[BenchmarkRunResult]] = {}
    for r in results:
        grouped.setdefault((r.baseline, r.context_length), []).append(r)

    fieldnames = [
        "baseline",
        "context_length",
        "trials",
        "ttft_ms",
        "ttft_ms_std",
        "itl_ms",
        "itl_ms_std",
        "tokens_per_sec",
        "tokens_per_sec_std",
        "peak_vram_mb",
        "kv_cache_mb",
        "compression_ratio",
        "acceptance_rate",
        "acceptance_rate_std",
        "mean_kl_divergence",
        "mean_lookahead_k",
    ]

    def _mean_std(vals: List[float]) -> Tuple[float, float]:
        m = sum(vals) / len(vals)
        if len(vals) < 2:
            return m, 0.0
        var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
        return m, var ** 0.5

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (baseline, ctx_len), group in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][0])):
            n = len(group)
            ttft_m, ttft_s = _mean_std([r.ttft_ms for r in group])
            itl_m, itl_s = _mean_std([r.itl_ms for r in group])
            tps_m, tps_s = _mean_std([r.tokens_per_sec for r in group])
            alpha_m, alpha_s = _mean_std([r.acceptance_rate for r in group])
            writer.writerow(
                {
                    "baseline": baseline,
                    "context_length": ctx_len,
                    "trials": n,
                    "ttft_ms": round(ttft_m, 3),
                    "ttft_ms_std": round(ttft_s, 3),
                    "itl_ms": round(itl_m, 3),
                    "itl_ms_std": round(itl_s, 3),
                    "tokens_per_sec": round(tps_m, 3),
                    "tokens_per_sec_std": round(tps_s, 3),
                    "peak_vram_mb": round(sum(r.peak_vram_mb for r in group) / n, 3),
                    "kv_cache_mb": round(sum(r.kv_cache_mb for r in group) / n, 4),
                    "compression_ratio": round(sum(r.compression_ratio for r in group) / n, 3),
                    "acceptance_rate": round(alpha_m, 4),
                    "acceptance_rate_std": round(alpha_s, 4),
                    "mean_kl_divergence": round(sum(r.mean_kl_divergence for r in group) / n, 5),
                    "mean_lookahead_k": round(sum(r.mean_lookahead_k for r in group) / n, 3),
                }
            )
    return json_path, csv_path
