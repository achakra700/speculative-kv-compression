"""Unit tests verifying exact mathematical equivalence of speculative decoding."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.speculative.rejection_sampling import (
    autoregressive_decode,
    modified_rejection_sample_step,
    speculative_decode,
)


class _PerturbedDraftWrapper(torch.nn.Module):
    """Wraps a causal LM and perturbs logits deterministically to force frequent rejections."""

    def __init__(self, base_model: torch.nn.Module, bias_strength: float = 4.0) -> None:
        super().__init__()
        self.base_model = base_model
        self.bias_strength = bias_strength
        self._call_count = 0

    def forward(self, input_ids: torch.Tensor, **kwargs):
        out = self.base_model(input_ids=input_ids, **kwargs)
        self._call_count += 1
        # Periodically boost an arbitrary token ID so draft disagrees with target ~50% of steps.
        logits = out.logits.clone()
        perturbed_id = (self._call_count * 17 + 42) % logits.shape[-1]
        logits[:, -1, perturbed_id] += self.bias_strength
        out.logits = logits
        return out


@pytest.fixture(scope="module")
def gpt2_pair():
    """Load GPT-2 model and tokenizer once for the test module."""
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    return model, tokenizer


@pytest.mark.parametrize(
    "prompt",
    [
        "In a distant future where artificial intelligence governs",
        "def quicksort(arr):",
        "The",
    ],
)
@pytest.mark.parametrize("gamma", [1, 4])
def test_greedy_equivalence_identical_draft_and_target(gpt2_pair, prompt: str, gamma: int) -> None:
    """When draft == target under greedy decoding, output must match AR and alpha == 1.0."""
    model, tokenizer = gpt2_pair
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    ar_out = autoregressive_decode(
        model=model,
        input_ids=input_ids,
        max_new_tokens=20,
        temperature=0.0,
        eos_token_id=tokenizer.eos_token_id,
    )
    spec_out = speculative_decode(
        target_model=model,
        draft_model=model,
        input_ids=input_ids,
        max_new_tokens=20,
        gamma=gamma,
        temperature=0.0,
        eos_token_id=tokenizer.eos_token_id,
    )

    assert torch.equal(spec_out.output_ids, ar_out.output_ids), (
        f"Speculative greedy output diverged from AR!\n"
        f"AR:   {ar_out.generated_ids.tolist()}\n"
        f"Spec: {spec_out.generated_ids.tolist()}"
    )
    assert spec_out.acceptance_rate == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("gamma", [2, 5])
def test_greedy_equivalence_with_rejections(gpt2_pair, gamma: int) -> None:
    """Even when the draft model frequently disagrees and triggers KV rollback,
    greedy speculative decoding must produce the EXACT same token IDs as AR decoding.
    """
    model, tokenizer = gpt2_pair
    perturbed_draft = _PerturbedDraftWrapper(model, bias_strength=15.0)
    prompt = "Speculative decoding accelerates large language model inference by"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    ar_out = autoregressive_decode(
        model=model,
        input_ids=input_ids,
        max_new_tokens=24,
        temperature=0.0,
        eos_token_id=tokenizer.eos_token_id,
    )
    spec_out = speculative_decode(
        target_model=model,
        draft_model=perturbed_draft,
        input_ids=input_ids,
        max_new_tokens=24,
        gamma=gamma,
        temperature=0.0,
        eos_token_id=tokenizer.eos_token_id,
    )

    assert torch.equal(spec_out.output_ids, ar_out.output_ids), (
        f"Speculative greedy output with rejections diverged from AR!\n"
        f"AR:   {ar_out.generated_ids.tolist()}\n"
        f"Spec: {spec_out.generated_ids.tolist()}"
    )
    # Confirm rejections actually happened during the test.
    assert spec_out.acceptance_rate < 1.0


def test_greedy_matches_hf_generate(gpt2_pair) -> None:
    """Verify exact equivalence against HuggingFace's reference model.generate(do_sample=False)."""
    model, tokenizer = gpt2_pair
    input_ids = tokenizer("Attention mechanisms allow transformers to", return_tensors="pt").input_ids

    with torch.no_grad():
        hf_out = model.generate(
            input_ids,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    spec_out = speculative_decode(
        target_model=model,
        draft_model=model,
        input_ids=input_ids,
        max_new_tokens=16,
        gamma=4,
        temperature=0.0,
        eos_token_id=tokenizer.eos_token_id,
    )

    assert torch.equal(spec_out.output_ids, hf_out)


def test_stochastic_rejection_sampling_unbiasedness() -> None:
    """Verify modified_rejection_sample_step recovers target distribution p exactly."""
    torch.manual_seed(1234)
    vocab_size = 5
    p = torch.tensor([0.45, 0.25, 0.15, 0.10, 0.05], dtype=torch.float32)
    q = torch.tensor([0.10, 0.40, 0.30, 0.15, 0.05], dtype=torch.float32)

    gen = torch.Generator().manual_seed(99)
    counts = torch.zeros(vocab_size, dtype=torch.float64)
    n_trials = 6000

    draft_probs = q.view(1, 1, vocab_size)
    target_probs = torch.stack([p, p], dim=0).unsqueeze(0)  # (1, 2, vocab_size)

    for _ in range(n_trials):
        d_tok = torch.multinomial(q, num_samples=1, generator=gen).view(1, 1)
        committed, _ = modified_rejection_sample_step(
            draft_tokens=d_tok,
            draft_probs=draft_probs,
            target_probs=target_probs,
            temperature=1.0,
            generator=gen,
        )
        # First emitted token at position 0 must follow p exactly.
        counts[committed[0]] += 1.0

    empirical = counts / n_trials
    tv_distance = 0.5 * torch.abs(empirical - p.double()).sum().item()
    assert tv_distance < 0.025, f"Empirical distribution diverged from target p: TV={tv_distance:.4f}"
