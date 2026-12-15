"""WikiText-2 Perplexity and Needle-in-a-Haystack (NIAH) long-context evaluation."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from src.benchmarks.profiler import create_caches_for_baseline
from src.kv_cache.sparse_eviction import SparseEvictionCache, attach_snapkv_hooks, remove_snapkv_hooks
from src.speculative.rejection_sampling import (
    _commit_cache,
    _forward_with_cache,
    autoregressive_decode,
    speculative_decode,
)


_OFFLINE_CORPUS = (
    "In numerical linear algebra and modern machine learning systems, Transformer models rely on "
    "scaled dot-product attention over key and value tensors cached across autoregressive steps. "
    "As context length grows from two thousand to sixteen thousand tokens, KV-cache memory bandwidth "
    "dominates inference latency. Symmetric four-bit quantization reduces memory traffic by a factor of "
    "four, while attention-sink and heavy-hitter eviction policies bound the active cache footprint. "
    "Speculative decoding pairs a lightweight draft model with a high-capacity target model, verifying "
    "blocks of candidate tokens in parallel through exact modified rejection sampling.\n\n"
) * 16


@dataclass
class PerplexityResult:
    """Perplexity evaluation result for a given KV-cache baseline."""

    baseline: str
    perplexity: float
    mean_nll: float
    num_tokens_evaluated: int
    compression_ratio: float


@dataclass
class NIAHResult:
    """Needle-in-a-Haystack retrieval evaluation result."""

    baseline: str
    context_length: int
    accuracy: float
    num_trials: int
    mean_acceptance_rate: float
    compression_ratio: float


def _load_wikitext_text(dataset_name: str, dataset_config: str) -> str:
    """Load WikiText-2 test split via HuggingFace datasets, falling back cleanly if offline."""
    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_name, dataset_config, split="test")
        joined = "\n\n".join(line for line in ds["text"] if line and line.strip())
        if len(joined) > 200:
            return joined
    except Exception:
        pass
    return _OFFLINE_CORPUS


@torch.no_grad()
def evaluate_perplexity(
    target_model: torch.nn.Module,
    tokenizer: Any,
    cfg: Dict[str, Any],
    baselines: List[str],
) -> List[PerplexityResult]:
    """Compute sliding/chunked causal LM perplexity under each KV-cache compression setting."""
    ppl_cfg = cfg.get("benchmarks", {}).get("eval_perplexity", {})
    if not ppl_cfg.get("enabled", True):
        return []

    device = next(target_model.parameters()).device
    max_pos = getattr(target_model.config, "max_position_embeddings", 32768)
    max_length = min(int(ppl_cfg.get("max_length", 2048)), max_pos)
    max_samples = int(ppl_cfg.get("max_samples", 5))
    dataset_name = ppl_cfg.get("dataset", "wikitext")
    dataset_config = ppl_cfg.get("dataset_config", "wikitext-2-raw-v1")

    text = _load_wikitext_text(dataset_name, dataset_config)
    enc = tokenizer(text, return_tensors="pt", truncation=False).input_ids
    total_tokens = enc.shape[1]
    # Build up to max_samples non-overlapping windows of length max_length.
    windows: List[torch.Tensor] = []
    for start in range(0, max(1, total_tokens - max_length), max_length):
        windows.append(enc[:, start : start + max_length].to(device))
        if len(windows) >= max_samples:
            break
    if not windows:
        windows.append(enc[:, : min(total_tokens, max_length)].to(device))

    # Avoid duplicating AR vs spec_fp16 FP16 perplexity if both are identical; still report each requested baseline.
    results: List[PerplexityResult] = []
    for baseline in baselines:
        total_nll = 0.0
        total_tok = 0
        ratios: List[float] = []

        for win in windows:
            if win.shape[1] < 2:
                continue
            target_cache, _, _, _ = create_caches_for_baseline(baseline, cfg)
            hooks = (
                attach_snapkv_hooks(target_model, target_cache, obs_window=cfg.get("kv_cache", {}).get("obs_window", 32))
                if isinstance(target_cache, SparseEvictionCache)
                else []
            )
            try:
                # Evaluate in 2 chunks: first chunk compresses/quantizes prompt, second tests compressed KV.
                seq_len = win.shape[1]
                split = max(1, (seq_len - 1) // 2)
                for start, end in ((0, split), (split, seq_len - 1)):
                    if start >= end:
                        continue
                    inp = win[:, start:end]
                    lbl = win[:, start + 1 : end + 1]
                    out, target_cache = _forward_with_cache(
                        target_model,
                        inp,
                        cache=target_cache,
                        output_attentions=False,
                    )
                    _commit_cache(target_cache, None)
                    logits = out.logits.float()
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        lbl.reshape(-1),
                        reduction="sum",
                    )
                    total_nll += float(loss.item())
                    total_tok += lbl.numel()
            finally:
                remove_snapkv_hooks(hooks)

            if hasattr(target_cache, "compression_ratio"):
                ratios.append(float(target_cache.compression_ratio()))
            else:
                ratios.append(1.0)

        mean_nll = total_nll / max(total_tok, 1)
        ppl = math.exp(min(mean_nll, 20.0))
        mean_ratio = sum(ratios) / len(ratios) if ratios else 1.0
        results.append(
            PerplexityResult(
                baseline=baseline,
                perplexity=ppl,
                mean_nll=mean_nll,
                num_tokens_evaluated=total_tok,
                compression_ratio=mean_ratio,
            )
        )
    return results


def _build_niah_prompt(
    tokenizer: Any,
    target_length: int,
    passkey: str,
    depth_fraction: float,
) -> torch.Tensor:
    """Build a synthetic Needle-in-a-Haystack prompt of exact ``target_length`` tokens."""
    needle_str = f"\nImportant archival fact: The secret passkey code is {passkey}.\n"
    question_str = "\nQuestion: What is the secret passkey code?\nAnswer: The secret passkey code is"
    filler_unit = (
        "The weather archive recorded moderate winds and clear skies across the coastal observatory. "
    )

    needle_ids = tokenizer(needle_str, add_special_tokens=False).input_ids
    question_ids = tokenizer(question_str, add_special_tokens=False).input_ids
    filler_ids = tokenizer(filler_unit, add_special_tokens=False).input_ids

    budget_filler = max(8, target_length - len(needle_ids) - len(question_ids))
    before_len = int(budget_filler * depth_fraction)
    after_len = budget_filler - before_len

    def _tile(ids: List[int], length: int) -> List[int]:
        if length <= 0:
            return []
        reps = (length // max(len(ids), 1)) + 1
        return (ids * reps)[:length]

    full_ids = _tile(filler_ids, before_len) + needle_ids + _tile(filler_ids, after_len) + question_ids
    full_ids = full_ids[-target_length:]
    return torch.tensor([full_ids], dtype=torch.long)


@torch.no_grad()
def evaluate_niah(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    tokenizer: Any,
    cfg: Dict[str, Any],
    baselines: List[str],
) -> List[NIAHResult]:
    """Evaluate Needle-in-a-Haystack passkey retrieval across 2k/8k/16k (or debug) contexts."""
    niah_cfg = cfg.get("benchmarks", {}).get("niah", {})
    if not niah_cfg.get("enabled", True):
        return []

    device = next(target_model.parameters()).device
    max_pos = getattr(target_model.config, "max_position_embeddings", 32768)
    raw_lengths = [int(c) for c in niah_cfg.get("context_lengths", [256])]
    num_trials = int(niah_cfg.get("num_trials", 3))
    max_new_tokens = int(niah_cfg.get("max_new_tokens", 16))
    gamma = int(cfg.get("speculative", {}).get("gamma", 4))
    seed = int(cfg.get("seed", 42))

    # Cap to model's max_position_embeddings (important for GPT-2's 1024 limit in debug mode).
    safe_lengths: List[int] = []
    for c in raw_lengths:
        if c + max_new_tokens <= max_pos:
            safe_lengths.append(c)
        else:
            capped = max(64, max_pos - max_new_tokens - 8)
            if capped not in safe_lengths:
                safe_lengths.append(capped)

    rng = random.Random(seed)
    results: List[NIAHResult] = []
    attn_impl = getattr(getattr(target_model, "config", None), "_attn_implementation", "eager")

    for ctx_len in safe_lengths:
        trials_data = []
        for t_idx in range(num_trials):
            passkey = str(rng.randint(100000, 999999))
            depth = (t_idx + 1) / (num_trials + 1)
            prompt_ids = _build_niah_prompt(tokenizer, ctx_len, passkey, depth).to(device)
            trials_data.append((prompt_ids, passkey))

        for baseline in baselines:
            hits = 0
            alphas: List[float] = []
            ratios: List[float] = []

            for prompt_ids, passkey in trials_data:
                target_cache, draft_cache, controller, need_attn = create_caches_for_baseline(baseline, cfg)
                use_attn = need_attn and attn_impl == "eager" and ctx_len <= 4096

                if baseline == "baseline_ar":
                    out = autoregressive_decode(
                        model=target_model,
                        input_ids=prompt_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=0.0,
                        eos_token_id=tokenizer.eos_token_id,
                        past_key_values=target_cache,
                        need_attentions=False,
                    )
                else:
                    out = speculative_decode(
                        target_model=target_model,
                        draft_model=draft_model,
                        input_ids=prompt_ids,
                        max_new_tokens=max_new_tokens,
                        gamma=gamma,
                        temperature=0.0,
                        eos_token_id=tokenizer.eos_token_id,
                        target_cache=target_cache,
                        draft_cache=draft_cache,
                        lookahead_policy=controller,
                        need_target_attentions=use_attn,
                    )

                decoded = tokenizer.decode(out.generated_ids[0], skip_special_tokens=True)
                if passkey in decoded:
                    hits += 1
                alphas.append(out.acceptance_rate)
                ratios.append(
                    float(target_cache.compression_ratio())
                    if hasattr(target_cache, "compression_ratio")
                    else 1.0
                )

            results.append(
                NIAHResult(
                    baseline=baseline,
                    context_length=ctx_len,
                    accuracy=hits / max(len(trials_data), 1),
                    num_trials=len(trials_data),
                    mean_acceptance_rate=sum(alphas) / len(alphas) if alphas else 1.0,
                    compression_ratio=sum(ratios) / len(ratios) if ratios else 1.0,
                )
            )

    return results


def eval_results_to_dicts(items: List[Any]) -> List[Dict[str, Any]]:
    return [asdict(x) for x in items]
