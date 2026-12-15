"""Entropy- and KL-adaptive lookahead length controller for speculative decoding.

Under KV-cache compression (INT4 quantization and/or sparse token eviction), draft-target
alignment varies across generation steps. In low-entropy, well-aligned spans (e.g.
deterministic syntax or local context), increasing the lookahead length ``k`` amortizes
target verification cost and recovers speedup. In high-entropy or high-KL spans where KV
compression induces drift, shrinking ``k`` avoids wasted draft passes and rollbacks.

Because exact modified rejection sampling still verifies every draft block against the
target model, adapting ``k`` preserves the exact target output distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import torch


@dataclass
class LookaheadUpdateRecord:
    """Per-step diagnostic record for adaptive lookahead decisions."""

    step_idx: int
    k_used: int
    k_next: int
    step_entropy: float
    step_kl: float
    ema_entropy: float
    ema_kl: float
    ema_alpha: float
    step_acceptance_rate: float


@dataclass
class AdaptiveLookaheadController:
    """Dynamic lookahead ``k`` controller driven by draft entropy and KL-divergence.

    Control Law:
        1. Maintain exponential moving averages (EMA) of draft Shannon entropy ``H_bar``,
           target-draft KL divergence ``KL_bar``, and step acceptance rate ``alpha_bar``.
        2. Map ``H_bar`` to an entropy confidence factor ``s_H in [0, 1]``:
               ``s_H = clip((H_high - H_bar) / (H_high - H_low), 0, 1)``
        3. Map ``KL_bar`` to an alignment factor ``s_KL in (0, 1]``:
               ``s_KL = exp(-KL_bar / kl_threshold)``
        4. Compute target lookahead:
               ``k_raw = k_min + (k_max - k_min) * (s_H * s_KL)``
           and blend with empirical acceptance feedback (boost +1 when all ``k`` tokens
           are accepted and ``s_KL`` is healthy, or clamp step delta to avoid oscillation).
    """

    k_min: int = 1
    k_max: int = 8
    k_init: int = 4
    entropy_low: float = 0.75
    entropy_high: float = 2.25
    kl_threshold: float = 0.25
    ema_decay: float = 0.3
    max_step_delta: int = 2
    _current_k: int = field(init=False)
    _ema_entropy: float = field(init=False)
    _ema_kl: float = field(init=False)
    _ema_alpha: float = field(init=False)
    _step_count: int = field(init=False, default=0)
    history: List[LookaheadUpdateRecord] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.k_min < 1:
            raise ValueError(f"k_min must be >= 1, got {self.k_min}")
        if self.k_max < self.k_min:
            raise ValueError(f"k_max ({self.k_max}) must be >= k_min ({self.k_min})")
        if self.entropy_high <= self.entropy_low:
            raise ValueError("entropy_high must be strictly greater than entropy_low")
        if self.kl_threshold <= 0.0:
            raise ValueError("kl_threshold must be > 0")
        self.reset()

    def reset(self) -> None:
        """Reset controller state before a new generation sequence."""
        self._current_k = max(self.k_min, min(self.k_max, self.k_init))
        self._ema_entropy = 0.5 * (self.entropy_low + self.entropy_high)
        self._ema_kl = 0.0
        self._ema_alpha = 0.75
        self._step_count = 0
        self.history.clear()

    def get_k(self) -> int:
        """Return the current lookahead length ``k``."""
        return self._current_k

    def update(
        self,
        draft_entropies: torch.Tensor,
        kl_divergences: torch.Tensor,
        num_accepted: int,
        k_used: int,
    ) -> int:
        """Update controller EMAs from the latest verification step and select next ``k``."""
        step_ent = float(draft_entropies.float().mean().item()) if draft_entropies.numel() > 0 else 0.0
        step_kl = float(kl_divergences.float().mean().item()) if kl_divergences.numel() > 0 else 0.0
        step_alpha = float(num_accepted) / max(k_used, 1)

        lam = self.ema_decay
        if self._step_count == 0:
            self._ema_entropy = step_ent
            self._ema_kl = step_kl
            self._ema_alpha = step_alpha
        else:
            self._ema_entropy = (1.0 - lam) * self._ema_entropy + lam * step_ent
            self._ema_kl = (1.0 - lam) * self._ema_kl + lam * step_kl
            self._ema_alpha = (1.0 - lam) * self._ema_alpha + lam * step_alpha

        # Confidence from draft entropy: 1.0 at low entropy, 0.0 at high entropy.
        s_entropy = (self.entropy_high - self._ema_entropy) / (self.entropy_high - self.entropy_low)
        s_entropy = max(0.0, min(1.0, s_entropy))

        # Alignment penalty from KL divergence between target and draft logits.
        s_kl = math.exp(-max(0.0, self._ema_kl) / self.kl_threshold)

        # Empirical acceptance modulation keeps k responsive if actual alpha drifts.
        confidence = 0.7 * (s_entropy * s_kl) + 0.3 * self._ema_alpha
        confidence = max(0.0, min(1.0, confidence))

        target_k = int(round(self.k_min + (self.k_max - self.k_min) * confidence))

        # Reward full-block acceptance when KL divergence is below threshold.
        if num_accepted == k_used and step_kl <= self.kl_threshold:
            target_k = max(target_k, min(self.k_max, k_used + 1))

        # Smooth transitions to avoid thrashing k between consecutive steps.
        delta = target_k - self._current_k
        if delta > self.max_step_delta:
            next_k = self._current_k + self.max_step_delta
        elif delta < -self.max_step_delta:
            next_k = self._current_k - self.max_step_delta
        else:
            next_k = target_k

        next_k = max(self.k_min, min(self.k_max, next_k))

        self.history.append(
            LookaheadUpdateRecord(
                step_idx=self._step_count,
                k_used=k_used,
                k_next=next_k,
                step_entropy=step_ent,
                step_kl=step_kl,
                ema_entropy=self._ema_entropy,
                ema_kl=self._ema_kl,
                ema_alpha=self._ema_alpha,
                step_acceptance_rate=step_alpha,
            )
        )
        self._current_k = next_k
        self._step_count += 1
        return next_k

    def summary(self) -> Dict[str, float]:
        """Return aggregate statistics over all recorded steps."""
        if not self.history:
            return {"mean_k": float(self._current_k), "min_k": float(self._current_k), "max_k": float(self._current_k)}
        ks = [r.k_used for r in self.history]
        return {
            "mean_k": sum(ks) / len(ks),
            "min_k": float(min(ks)),
            "max_k": float(max(ks)),
            "final_ema_entropy": self._ema_entropy,
            "final_ema_kl": self._ema_kl,
            "final_ema_alpha": self._ema_alpha,
        }
