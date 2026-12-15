"""Pure PyTorch implementation of exact modified speculative rejection sampling.

References:
    - Leviathan et al. (2023), "Fast Inference from Transformers via Speculative Decoding"
    - Chen et al. (2023), "Accelerating Large Language Model Decoding with Speculative Sampling"

This module implements speculative decoding from scratch without using HuggingFace's
built-in ``assistant_model`` generation path, enabling explicit control over draft/target
KV-caches, per-step acceptance telemetry, KL-divergence tracking, and dynamic lookahead.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache


class LookaheadPolicy(Protocol):
    """Protocol for adaptive lookahead controllers."""

    def get_k(self) -> int:
        """Return the current lookahead length k >= 1."""
        ...

    def update(
        self,
        draft_entropies: torch.Tensor,
        kl_divergences: torch.Tensor,
        num_accepted: int,
        k_used: int,
    ) -> int:
        """Update internal state after a verification step and return the next k."""
        ...


@dataclass
class SpeculativeStepRecord:
    """Telemetry captured for a single draft-verify speculative step."""

    step_idx: int
    k_used: int
    num_accepted: int
    tokens_emitted: int
    mean_draft_entropy: float
    mean_kl_div: float
    step_latency_s: float


@dataclass
class SpeculativeOutput:
    """Full output and telemetry returned by speculative or autoregressive decoding."""

    output_ids: torch.Tensor
    generated_ids: torch.Tensor
    num_generated_tokens: int
    num_draft_tokens_proposed: int
    num_draft_tokens_accepted: int
    acceptance_rate: float
    mean_kl_divergence: float
    ttft_s: float
    total_time_s: float
    mean_itl_s: float
    tokens_per_sec: float
    step_records: List[SpeculativeStepRecord] = field(default_factory=list)
    kl_history: List[float] = field(default_factory=list)


def _apply_temperature_and_top_p(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert raw logits into a valid probability distribution.

    Args:
        logits: Unnormalized logits of shape ``(..., vocab_size)``.
        temperature: Sampling temperature. ``0.0`` selects greedy (one-hot) distribution.
        top_p: Nucleus sampling probability threshold in ``(0, 1]``.

    Returns:
        Probability tensor of shape ``(..., vocab_size)`` summing to 1 along the last dim.
    """
    logits_f32 = logits.float()
    if temperature <= 0.0:
        argmax_idx = torch.argmax(logits_f32, dim=-1, keepdim=True)
        probs = torch.zeros_like(logits_f32)
        probs.scatter_(-1, argmax_idx, 1.0)
        return probs

    scaled = logits_f32 / temperature
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(-1, sorted_indices, sorted_logits)

    return F.softmax(scaled, dim=-1)


def compute_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Shannon entropy H(p) = -sum(p * log(p)) in nats along the last dimension."""
    p = probs.float().clamp(min=eps)
    return -(probs.float() * torch.log(p)).sum(dim=-1)


def compute_kl_divergence(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute D_KL(p_target || q_draft) = sum p_target * (log p_target - log q_draft).

    Always evaluates soft distributions (with ``temp = max(temperature, 1.0)`` when greedy)
    so KL divergence remains well-defined and finite even under greedy decoding.
    """
    eval_temp = temperature if temperature > 0.0 else 1.0
    p_log = F.log_softmax(target_logits.float() / eval_temp, dim=-1)
    q_log = F.log_softmax(draft_logits.float() / eval_temp, dim=-1)
    p = torch.exp(p_log).clamp(min=eps)
    kl = (p * (p_log - q_log)).sum(dim=-1)
    return kl.clamp(min=0.0)


def _sample_from_probs(probs: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sample a single token index from a 1D or 2D probability tensor ``(batch, vocab)``."""
    if probs.dim() == 1:
        probs = probs.unsqueeze(0)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def modified_rejection_sample_step(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    temperature: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], int]:
    """Execute exact modified rejection sampling over a block of gamma draft tokens.

    For each draft token ``x_i`` (``i = 0 .. gamma - 1``):
      - Under greedy decoding (``temperature <= 0.0``):
        Accept ``x_i`` iff ``x_i == argmax(p_i)``; otherwise emit ``argmax(p_i)`` and stop.
      - Under stochastic sampling (``temperature > 0.0``):
        Accept ``x_i`` with probability ``alpha_i = min(1, p_i(x_i) / q_i(x_i))``.
        If rejected, resample ``x_new`` from the normalized residual distribution:
            ``p'_i(x) = max(0, p_i(x) - q_i(x)) / sum_{x'} max(0, p_i(x') - q_i(x'))``
        and stop.
    If all ``gamma`` draft tokens are accepted, sample a bonus token from ``p_{gamma}``.

    Args:
        draft_tokens: Tensor of shape ``(1, gamma)`` containing proposed token IDs.
        draft_probs: Tensor of shape ``(1, gamma, vocab_size)`` containing draft distributions q_i.
        target_probs: Tensor of shape ``(1, gamma + 1, vocab_size)`` containing target distributions p_i.
        temperature: Decoding temperature. ``0.0`` triggers exact greedy verification.
        generator: Optional PyTorch PRNG for deterministic stochastic sampling.

    Returns:
        accepted_and_new: List of committed token IDs (length ``1 .. gamma + 1``).
        num_accepted: Count of draft tokens accepted before the first rejection (``0 .. gamma``).
    """
    gamma = draft_tokens.shape[1]
    committed: List[int] = []
    num_accepted = 0

    for i in range(gamma):
        x_i = int(draft_tokens[0, i].item())
        p_i = target_probs[0, i]
        q_i = draft_probs[0, i]

        if temperature <= 0.0:
            target_argmax = int(torch.argmax(p_i).item())
            if x_i == target_argmax:
                committed.append(x_i)
                num_accepted += 1
            else:
                committed.append(target_argmax)
                return committed, num_accepted
        else:
            p_x = float(p_i[x_i].item())
            q_x = float(q_i[x_i].item())
            if q_x <= 0.0:
                accept_prob = 1.0 if p_x > 0.0 else 0.0
            else:
                accept_prob = min(1.0, p_x / q_x)

            u = float(torch.rand(1, generator=generator, device=p_i.device).item())
            if u < accept_prob:
                committed.append(x_i)
                num_accepted += 1
            else:
                residual = torch.clamp(p_i - q_i, min=0.0)
                residual_sum = float(residual.sum().item())
                if residual_sum > 1e-12:
                    residual = residual / residual_sum
                else:
                    residual = p_i / p_i.sum().clamp(min=1e-12)
                resampled = int(_sample_from_probs(residual, generator=generator).item())
                committed.append(resampled)
                return committed, num_accepted

    # All gamma draft tokens accepted: sample bonus token from p_{gamma}.
    p_bonus = target_probs[0, gamma]
    if temperature <= 0.0:
        bonus_token = int(torch.argmax(p_bonus).item())
    else:
        bonus_token = int(_sample_from_probs(p_bonus, generator=generator).item())
    committed.append(bonus_token)
    return committed, num_accepted


def _crop_cache(cache: Any, max_length: int) -> None:
    """Crop a KV-cache back to ``max_length`` tokens across transformers 4.x, 5.x, and custom caches."""
    if cache is None:
        return
    if hasattr(cache, "crop_to_length"):
        cache.crop_to_length(max_length)
        return
    if hasattr(cache, "layers") and hasattr(cache, "get_seq_length"):
        curr_len = cache.get_seq_length()
        tokens_to_remove = curr_len - max_length
        if tokens_to_remove > 0:
            cache.crop(-tokens_to_remove)
        return
    if hasattr(cache, "crop"):
        cache.crop(max_length)
        return
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for idx in range(len(cache.key_cache)):
            if cache.key_cache[idx] is not None:
                cache.key_cache[idx] = cache.key_cache[idx][..., :max_length, :]
                cache.value_cache[idx] = cache.value_cache[idx][..., :max_length, :]


def _commit_cache(cache: Any, attentions: Optional[Tuple[torch.Tensor, ...]] = None) -> None:
    """Notify sparse/hybrid caches that the remaining tokens are committed and may be evicted."""
    if cache is not None and hasattr(cache, "commit"):
        cache.commit(attentions=attentions)


def _sync_step_hook(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _forward_with_cache(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    cache: Any,
    output_attentions: bool = False,
) -> Tuple[Any, Any]:
    """Call ``model.forward`` with explicit uncompressed ``position_ids`` across transformers 4.x/5.x."""
    sig = inspect.signature(model.forward)
    past_len = cache.get_seq_length() if (cache is not None and hasattr(cache, "get_seq_length")) else 0
    position_ids = torch.arange(
        past_len, past_len + input_ids.shape[1], device=input_ids.device, dtype=torch.long
    ).unsqueeze(0)
    kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "use_cache": True,
        "output_attentions": output_attentions,
    }
    if "cache" in sig.parameters:
        kwargs["cache"] = cache
    else:
        kwargs["past_key_values"] = cache
    out = model(**kwargs)
    next_cache = getattr(out, "cache", None)
    if next_cache is None:
        next_cache = getattr(out, "past_key_values", cache)
    return out, next_cache


def _prefill_chunked(
    model: torch.nn.Module,
    prefix: torch.Tensor,
    cache: Any,
    chunk_size: Optional[int],
    output_attentions: bool = False,
) -> Tuple[torch.Tensor, Any]:
    """Prefill ``prefix`` in bounded chunks to keep peak VRAM low on long contexts."""
    seq_len = prefix.shape[1]
    step = seq_len if (chunk_size is None or chunk_size <= 0 or seq_len <= chunk_size) else chunk_size
    last_logits: Optional[torch.Tensor] = None
    for start in range(0, seq_len, step):
        end = min(start + step, seq_len)
        out, cache = _forward_with_cache(
            model,
            prefix[:, start:end],
            cache=cache,
            output_attentions=output_attentions,
        )
        last_logits = out.logits[:, -1, :]
    # Commit/evict once after the full prompt is prefilled so budget applies to the entire prompt.
    _commit_cache(cache, getattr(out, "attentions", None))
    assert last_logits is not None
    return last_logits, cache


@torch.no_grad()
def autoregressive_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: Optional[int] = None,
    past_key_values: Optional[Any] = None,
    need_attentions: bool = False,
    prefill_chunk_size: Optional[int] = 512,
    generator: Optional[torch.Generator] = None,
) -> SpeculativeOutput:
    """Standard single-model autoregressive decoding baseline with explicit KV-cache."""
    device = input_ids.device
    if past_key_values is None:
        past_key_values = DynamicCache()

    _sync_step_hook(device)
    t_start = time.perf_counter()

    # Prefill (chunked when long to cap attention memory)
    next_logits, past_key_values = _prefill_chunked(
        model=model,
        prefix=input_ids,
        cache=past_key_values,
        chunk_size=prefill_chunk_size,
        output_attentions=need_attentions,
    )

    generated: List[int] = []
    itls: List[float] = []
    ttft_s = 0.0

    for step in range(max_new_tokens):
        probs = _apply_temperature_and_top_p(next_logits, temperature=temperature, top_p=top_p)
        if temperature <= 0.0:
            next_token = int(torch.argmax(probs, dim=-1).item())
        else:
            next_token = int(_sample_from_probs(probs, generator=generator).item())

        generated.append(next_token)
        _sync_step_hook(device)
        now = time.perf_counter()
        if step == 0:
            ttft_s = now - t_start
        else:
            itls.append(now - step_prev)
        step_prev = now

        if eos_token_id is not None and next_token == eos_token_id:
            break
        if len(generated) >= max_new_tokens:
            break

        next_input = torch.tensor([[next_token]], dtype=input_ids.dtype, device=device)
        out, past_key_values = _forward_with_cache(
            model,
            next_input,
            cache=past_key_values,
            output_attentions=need_attentions,
        )
        _commit_cache(past_key_values, getattr(out, "attentions", None))
        next_logits = out.logits[:, -1, :]

    _sync_step_hook(device)
    total_time = time.perf_counter() - t_start
    gen_tensor = torch.tensor([generated], dtype=input_ids.dtype, device=device)
    full_ids = torch.cat([input_ids, gen_tensor], dim=1) if generated else input_ids.clone()
    mean_itl = sum(itls) / len(itls) if itls else 0.0
    tps = len(generated) / max(total_time, 1e-9)

    return SpeculativeOutput(
        output_ids=full_ids,
        generated_ids=gen_tensor,
        num_generated_tokens=len(generated),
        num_draft_tokens_proposed=0,
        num_draft_tokens_accepted=0,
        acceptance_rate=1.0,
        mean_kl_divergence=0.0,
        ttft_s=ttft_s,
        total_time_s=total_time,
        mean_itl_s=mean_itl,
        tokens_per_sec=tps,
    )


@torch.no_grad()
def speculative_decode(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: Optional[int] = None,
    target_cache: Optional[Any] = None,
    draft_cache: Optional[Any] = None,
    lookahead_policy: Optional[LookaheadPolicy] = None,
    need_target_attentions: bool = False,
    prefill_chunk_size: Optional[int] = 512,
    generator: Optional[torch.Generator] = None,
) -> SpeculativeOutput:
    """Run exact speculative decoding using modified rejection sampling.

    Both ``target_cache`` and ``draft_cache`` are managed explicitly with exact rollback on
    rejection. If ``lookahead_policy`` is provided, ``k`` is adapted dynamically per step
    based on draft entropy and target-draft KL-divergence.

    Args:
        target_model: Target causal LM.
        draft_model: Smaller draft causal LM sharing the target vocabulary.
        input_ids: Prompt tensor of shape ``(1, seq_len)``.
        max_new_tokens: Maximum number of tokens to generate.
        gamma: Static lookahead length when ``lookahead_policy`` is ``None``.
        temperature: Sampling temperature (``0.0`` for greedy).
        top_p: Nucleus sampling threshold.
        eos_token_id: Optional stop token ID.
        target_cache: Optional KV-cache instance for target model (defaults to ``DynamicCache``).
        draft_cache: Optional KV-cache instance for draft model (defaults to ``DynamicCache``).
        lookahead_policy: Optional dynamic lookahead controller implementing ``LookaheadPolicy``.
        need_target_attentions: Pass ``output_attentions=True`` to target model (used by sparse eviction).
        generator: Optional PyTorch PRNG for reproducible stochastic sampling.

    Returns:
        ``SpeculativeOutput`` containing generated tokens and full decoding telemetry.
    """
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected input_ids of shape (1, seq_len), got {tuple(input_ids.shape)}")
    if max_new_tokens <= 0:
        return SpeculativeOutput(
            output_ids=input_ids.clone(),
            generated_ids=torch.empty((1, 0), dtype=input_ids.dtype, device=input_ids.device),
            num_generated_tokens=0,
            num_draft_tokens_proposed=0,
            num_draft_tokens_accepted=0,
            acceptance_rate=0.0,
            mean_kl_divergence=0.0,
            ttft_s=0.0,
            total_time_s=0.0,
            mean_itl_s=0.0,
            tokens_per_sec=0.0,
        )

    device = input_ids.device
    if target_cache is None:
        target_cache = DynamicCache()
    if draft_cache is None:
        draft_cache = DynamicCache()

    _sync_step_hook(device)
    t_start = time.perf_counter()

    prompt_len = input_ids.shape[1]
    # Prefill prefix[:-1] so pending_token = prefix[-1:] drives the first unified draft+verify step.
    if prompt_len > 1:
        prefix = input_ids[:, :-1]
        _, target_cache = _prefill_chunked(
            model=target_model,
            prefix=prefix,
            cache=target_cache,
            chunk_size=prefill_chunk_size,
            output_attentions=need_target_attentions,
        )
        _, draft_cache = _prefill_chunked(
            model=draft_model,
            prefix=prefix,
            cache=draft_cache,
            chunk_size=prefill_chunk_size,
            output_attentions=False,
        )

    pending_token = input_ids[:, -1:]  # shape (1, 1)
    draft_pending = pending_token  # May become (1, 2) if previous step accepted all k draft tokens.
    committed_logical_len = prompt_len - 1

    generated: List[int] = []
    step_records: List[SpeculativeStepRecord] = []
    kl_history: List[float] = []
    total_proposed = 0
    total_accepted = 0
    ttft_s = 0.0
    step_idx = 0

    while len(generated) < max_new_tokens:
        _sync_step_hook(device)
        step_t0 = time.perf_counter()

        remaining = max_new_tokens - len(generated)
        raw_k = lookahead_policy.get_k() if lookahead_policy is not None else gamma
        # Cap k so we never propose more than remaining - 1 draft tokens (plus 1 bonus/residual token).
        k = max(1, min(raw_k, remaining))
        if remaining == 1:
            # With 1 token remaining, verify just pending_token via target directly.
            t_out, target_cache = _forward_with_cache(
                target_model,
                pending_token,
                cache=target_cache,
                output_attentions=need_target_attentions,
            )
            _commit_cache(target_cache, getattr(t_out, "attentions", None))
            probs = _apply_temperature_and_top_p(t_out.logits[:, -1, :], temperature=temperature, top_p=top_p)
            if temperature <= 0.0:
                tok = int(torch.argmax(probs, dim=-1).item())
            else:
                tok = int(_sample_from_probs(probs, generator=generator).item())
            generated.append(tok)
            _sync_step_hook(device)
            now = time.perf_counter()
            if step_idx == 0:
                ttft_s = now - t_start
            step_records.append(
                SpeculativeStepRecord(
                    step_idx=step_idx,
                    k_used=0,
                    num_accepted=0,
                    tokens_emitted=1,
                    mean_draft_entropy=0.0,
                    mean_kl_div=0.0,
                    step_latency_s=now - step_t0,
                )
            )
            break

        # Cap k to remaining - 1 so total emitted tokens <= remaining even if all k + bonus accepted.
        k = max(1, min(raw_k, remaining - 1))

        # 1. Draft k speculative tokens auto-regressively.
        draft_token_list: List[torch.Tensor] = []
        draft_prob_list: List[torch.Tensor] = []
        draft_logit_list: List[torch.Tensor] = []
        draft_entropies: List[torch.Tensor] = []

        curr_draft_input = draft_pending
        for _ in range(k):
            d_out, draft_cache = _forward_with_cache(
                draft_model,
                curr_draft_input,
                cache=draft_cache,
                output_attentions=False,
            )
            logits_next = d_out.logits[:, -1, :]
            soft_probs = F.softmax(logits_next.float() / (temperature if temperature > 0.0 else 1.0), dim=-1)
            ent = compute_entropy(soft_probs)
            q_i = _apply_temperature_and_top_p(logits_next, temperature=temperature, top_p=top_p)

            if temperature <= 0.0:
                d_tok = torch.argmax(q_i, dim=-1, keepdim=True)
            else:
                d_tok = _sample_from_probs(q_i, generator=generator)

            draft_token_list.append(d_tok)
            draft_prob_list.append(q_i)
            draft_logit_list.append(logits_next)
            draft_entropies.append(ent)
            curr_draft_input = d_tok

        draft_tokens = torch.cat(draft_token_list, dim=1)  # (1, k)
        draft_probs = torch.stack(draft_prob_list, dim=1)  # (1, k, V)
        draft_logits = torch.stack(draft_logit_list, dim=1)  # (1, k, V)
        draft_entropy_tensor = torch.cat(draft_entropies, dim=0)  # (k,)

        # 2. Target parallel verification on [pending_token, d_1, ..., d_k] (length k + 1).
        verify_input = torch.cat([pending_token, draft_tokens], dim=1)
        t_out, target_cache = _forward_with_cache(
            target_model,
            verify_input,
            cache=target_cache,
            output_attentions=need_target_attentions,
        )
        target_logits = t_out.logits  # (1, k + 1, V)

        target_probs = _apply_temperature_and_top_p(target_logits, temperature=temperature, top_p=top_p)

        # Compute per-position KL divergence D_KL(p_target || q_draft) over the k drafted positions.
        kl_per_pos = compute_kl_divergence(
            target_logits[:, :k, :], draft_logits, temperature=temperature
        ).squeeze(0)  # (k,)
        mean_step_kl = float(kl_per_pos.mean().item())
        mean_step_ent = float(draft_entropy_tensor.mean().item())
        kl_history.extend([float(v) for v in kl_per_pos.tolist()])

        # 3. Exact Modified Rejection Sampling.
        committed_tokens, num_accepted = modified_rejection_sample_step(
            draft_tokens=draft_tokens,
            draft_probs=draft_probs,
            target_probs=target_probs,
            temperature=temperature,
            generator=generator,
        )

        # Truncate if EOS appeared inside committed_tokens.
        hit_eos = False
        if eos_token_id is not None and eos_token_id in committed_tokens:
            eos_pos = committed_tokens.index(eos_token_id)
            committed_tokens = committed_tokens[: eos_pos + 1]
            # Adjust num_accepted if EOS was one of the accepted draft tokens.
            if eos_pos < num_accepted:
                num_accepted = eos_pos + 1
            hit_eos = True

        # Respect remaining token budget.
        if len(committed_tokens) > remaining:
            committed_tokens = committed_tokens[:remaining]
            num_accepted = min(num_accepted, len(committed_tokens))

        total_proposed += k
        total_accepted += num_accepted
        generated.extend(committed_tokens)

        # 4. Rollback target & draft KV-caches to exact committed prefix before t_new.
        # committed_logical_len covers tokens before pending_token.
        # pending_token is at index committed_logical_len; accepted drafts are +1 .. +num_accepted.
        new_committed_len = committed_logical_len + 1 + num_accepted
        _crop_cache(target_cache, new_committed_len)
        target_attentions = getattr(t_out, "attentions", None)
        if target_attentions is not None:
            # Slice attention maps along key/query length to match committed tokens if needed.
            _commit_cache(target_cache, attentions=target_attentions)
        else:
            _commit_cache(target_cache, attentions=None)

        if num_accepted < k:
            _crop_cache(draft_cache, new_committed_len)
            _commit_cache(draft_cache)
            next_pending = torch.tensor([[committed_tokens[-1]]], dtype=input_ids.dtype, device=device)
            draft_pending = next_pending
        else:
            # All k draft tokens accepted: draft_cache holds up to d_{k-1} (len = new_committed_len - 1).
            # Next draft forward processes [d_k, bonus_token] together so no token is skipped.
            _crop_cache(draft_cache, new_committed_len - 1)
            _commit_cache(draft_cache)
            last_accepted_tok = draft_tokens[:, -1:]
            next_pending = torch.tensor([[committed_tokens[-1]]], dtype=input_ids.dtype, device=device)
            draft_pending = torch.cat([last_accepted_tok, next_pending], dim=1)

        pending_token = next_pending
        committed_logical_len = new_committed_len

        if lookahead_policy is not None:
            lookahead_policy.update(
                draft_entropies=draft_entropy_tensor,
                kl_divergences=kl_per_pos,
                num_accepted=num_accepted,
                k_used=k,
            )

        _sync_step_hook(device)
        now = time.perf_counter()
        if step_idx == 0:
            ttft_s = now - t_start

        step_records.append(
            SpeculativeStepRecord(
                step_idx=step_idx,
                k_used=k,
                num_accepted=num_accepted,
                tokens_emitted=len(committed_tokens),
                mean_draft_entropy=mean_step_ent,
                mean_kl_div=mean_step_kl,
                step_latency_s=now - step_t0,
            )
        )
        step_idx += 1

        if hit_eos:
            break

    _sync_step_hook(device)
    total_time = time.perf_counter() - t_start
    gen_tensor = torch.tensor([generated], dtype=input_ids.dtype, device=device)
    full_ids = torch.cat([input_ids, gen_tensor], dim=1) if generated else input_ids.clone()
    alpha = total_accepted / max(total_proposed, 1)
    mean_kl = sum(kl_history) / len(kl_history) if kl_history else 0.0
    # Effective inter-token latency over post-TTFT generated tokens.
    post_ttft_tokens = max(len(generated) - 1, 1)
    mean_itl = max(total_time - ttft_s, 0.0) / post_ttft_tokens if len(generated) > 1 else 0.0
    tps = len(generated) / max(total_time, 1e-9)

    return SpeculativeOutput(
        output_ids=full_ids,
        generated_ids=gen_tensor,
        num_generated_tokens=len(generated),
        num_draft_tokens_proposed=total_proposed,
        num_draft_tokens_accepted=total_accepted,
        acceptance_rate=alpha,
        mean_kl_divergence=mean_kl,
        ttft_s=ttft_s,
        total_time_s=total_time,
        mean_itl_s=mean_itl,
        tokens_per_sec=tps,
        step_records=step_records,
        kl_history=kl_history,
    )
