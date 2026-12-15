"""Unified CLI runner for Speculative Decoding & Hybrid KV-Cache Compression experiments.

Runs all 4 experimental baselines:
    1. baseline_ar         : Standard autoregressive decoding (FP16/FP32)
    2. spec_fp16           : Exact speculative decoding (FP16 KV-cache)
    3. spec_compressed_kv  : Speculative decoding + uniform INT4/Sparse KV-cache
    4. spec_adaptive_hybrid: Speculative decoding + Hybrid FP16-HeavyHitter/INT4 + Adaptive k
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure repository root is importable when invoked directly as `python scripts/run_experiments.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.eval_perplexity import eval_results_to_dicts, evaluate_niah, evaluate_perplexity
from src.benchmarks.plot_results import generate_all_plots
from src.benchmarks.profiler import (
    BASELINE_NAMES,
    run_benchmark_suite,
    save_benchmark_results,
)


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    dtype = mapping.get(dtype_str.lower(), torch.float16)
    if device.type == "cpu" and dtype == torch.float16:
        # CPU kernels on many operations lack fast fp16 support; promote to float32 in CPU mode.
        return torch.float32
    return dtype


def load_models_from_config(cfg: Dict[str, Any]) -> Tuple[torch.nn.Module, torch.nn.Module, Any]:
    """Load target and draft causal LMs according to config and hardware availability."""
    m_cfg = cfg["models"]
    requested_device = m_cfg.get("device", "cuda")
    if requested_device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested in config but unavailable; falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(requested_device)

    dtype = _resolve_dtype(m_cfg.get("dtype", "float16"), device)
    trust_remote = bool(m_cfg.get("trust_remote_code", False))
    draft_name = m_cfg["draft_model"]
    target_name = m_cfg["target_model"]

    tokenizer = AutoTokenizer.from_pretrained(target_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Use eager attention for small/debug runs so exact attention weights populate Heavy-Hitter scores;
    # for large GPU models (e.g. Qwen2.5-7B at 8k-16k), SDPA keeps prefill memory bounded.
    attn_impl = "eager" if cfg.get("debug", False) else m_cfg.get("attn_implementation", "sdpa")

    print(f"Loading target model: {target_name} ({dtype}, device={device}, attn={attn_impl})")
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": attn_impl,
        "trust_remote_code": trust_remote,
        "low_cpu_mem_usage": True,
    }
    if device.type == "cuda":
        load_kwargs["device_map"] = "cuda"

    target_model = AutoModelForCausalLM.from_pretrained(target_name, **load_kwargs)
    if device.type != "cuda":
        target_model = target_model.to(device)
    target_model.eval()

    if draft_name == target_name:
        draft_model = target_model
    else:
        print(f"Loading draft model: {draft_name} ({dtype}, device={device})")
        draft_model = AutoModelForCausalLM.from_pretrained(draft_name, **load_kwargs)
        if device.type != "cuda":
            draft_model = draft_model.to(device)
        draft_model.eval()

    return target_model, draft_model, tokenizer


def apply_debug_overrides(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Override config for fast CPU verification using gpt2."""
    cfg["debug"] = True
    cfg["models"]["draft_model"] = "gpt2"
    cfg["models"]["target_model"] = "gpt2"
    cfg["models"]["device"] = "cpu"
    cfg["models"]["dtype"] = "float32"
    cfg["models"]["trust_remote_code"] = False
    cfg["benchmarks"]["context_lengths"] = [64, 128]
    cfg["benchmarks"]["num_prompts"] = 1
    cfg["benchmarks"]["max_new_tokens"] = 16
    cfg["benchmarks"]["eval_perplexity"]["max_samples"] = 1
    cfg["benchmarks"]["eval_perplexity"]["max_length"] = 96
    cfg["benchmarks"]["niah"]["context_lengths"] = [128, 256]
    cfg["benchmarks"]["niah"]["num_trials"] = 1
    cfg["output_dir"] = "results/debug_cpu"
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Speculative Decoding & Hybrid KV-Cache Compression experiments."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "debug_cpu.yaml",
        help="Path to YAML experiment configuration.",
    )
    parser.add_argument("--debug", action="store_true", help="Force fast local CPU debug mode on gpt2.")
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=list(BASELINE_NAMES),
        default=None,
        help="Subset of baselines to execute (defaults to config list).",
    )
    parser.add_argument("--skip-perplexity", action="store_true", help="Skip WikiText-2 perplexity eval.")
    parser.add_argument("--skip-niah", action="store_true", help="Skip Needle-in-a-Haystack eval.")
    parser.add_argument("--plot-only", action="store_true", help="Only regenerate plots from existing logs.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Random seeds for multi-seed benchmarking (e.g., --seeds 42 123 456).",
    )
    args = parser.parse_args()

    cfg: Dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.debug:
        cfg = apply_debug_overrides(cfg)

    torch.manual_seed(int(cfg.get("seed", 42)))
    output_dir = Path(cfg.get("output_dir", "results/default"))
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        plots = generate_all_plots(output_dir)
        print(f"Generated {len(plots)} plots in {output_dir / 'plots'}")
        return

    seeds: List[int] = args.seeds if args.seeds is not None else [int(cfg.get("seed", 42))]
    baselines: List[str] = args.baselines if args.baselines is not None else list(cfg.get("baselines", BASELINE_NAMES))
    target_model, draft_model, tokenizer = load_models_from_config(cfg)

    print(f"\n=== Running Latency/VRAM/Acceptance Benchmarks (baselines={baselines}, seeds={seeds}) ===")
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        results.extend(
            run_benchmark_suite(
                target_model=target_model,
                draft_model=draft_model,
                tokenizer=tokenizer,
                cfg=cfg,
                baselines=baselines,
                seed=seed,
                progress_callback=lambda r: print(
                    f"  [seed={r.seed} | ctx={r.context_length:5d} | {r.baseline:21s}] "
                    f"TPS={r.tokens_per_sec:6.2f} | ITL={r.itl_ms:7.2f}ms | "
                    f"KV={r.kv_cache_mb:6.3f}MB ({r.compression_ratio:4.2f}x) | "
                    f"alpha={r.acceptance_rate:.3f} | KL={r.mean_kl_divergence:.4f} | k={r.mean_lookahead_k:.2f}"
                ),
            )
        )
    json_path, csv_path = save_benchmark_results(results, output_dir)
    tables_dir = REPO_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    exp_name = cfg.get("experiment_name", output_dir.name)
    table_copy = tables_dir / f"{exp_name}_summary.csv"
    table_copy.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Saved benchmark metrics to {json_path}, {csv_path}, and {table_copy}")

    if not args.skip_perplexity:
        print("\n=== Running WikiText-2 Perplexity Evaluation ===")
        ppl_results = evaluate_perplexity(target_model, tokenizer, cfg, baselines)
        ppl_path = output_dir / "perplexity.json"
        ppl_path.write_text(json.dumps(eval_results_to_dicts(ppl_results), indent=2), encoding="utf-8")
        for pr in ppl_results:
            print(
                f"  [{pr.baseline:21s}] PPL={pr.perplexity:7.3f} | "
                f"NLL={pr.mean_nll:.4f} | ratio={pr.compression_ratio:.2f}x"
            )

    if not args.skip_niah:
        print("\n=== Running Needle-in-a-Haystack Evaluation ===")
        niah_results = evaluate_niah(target_model, draft_model, tokenizer, cfg, baselines)
        niah_path = output_dir / "niah.json"
        niah_path.write_text(json.dumps(eval_results_to_dicts(niah_results), indent=2), encoding="utf-8")
        for nr in niah_results:
            print(
                f"  [ctx={nr.context_length:5d} | {nr.baseline:21s}] "
                f"NIAH Acc={nr.accuracy * 100:5.1f}% | alpha={nr.mean_acceptance_rate:.3f} | "
                f"ratio={nr.compression_ratio:.2f}x"
            )

    print("\n=== Generating Publication Plots ===")
    plot_paths = generate_all_plots(output_dir)
    for p in plot_paths:
        print(f"  Saved plot: {p}")


if __name__ == "__main__":
    main()
