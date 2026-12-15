"""Dynamic lookahead k controller based on draft entropy and target-draft KL divergence."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import torch


@dataclass
class LookaheadRecord:
    step_idx: int
    k_used: int
    k_next: int
    step_entropy: float
    step_kl: float
    ema_entropy: float
    ema_kl: float
    ema_alpha: float
    step_alpha: float


@dataclass
class AdaptiveLookaheadController:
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
    history: List[LookaheadRecord] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.k_min < 1 or self.k_max < self.k_min:
            raise ValueError(f"Invalid lookahead bounds: [{self.k_min}, {self.k_max}]")
        if self.entropy_high <= self.entropy_low or self.kl_threshold <= 0.0:
            raise ValueError("Invalid entropy/KL thresholds")
        self.reset()

    def reset(self) -> None:
        self._current_k = max(self.k_min, min(self.k_max, self.k_init))
        self._ema_entropy = 0.5 * (self.entropy_low + self.entropy_high)
        self._ema_kl = 0.0
        self._ema_alpha = 0.75
        self._step_count = 0
        self.history.clear()

    def get_k(self) -> int:
        return self._current_k

    def update(
        self,
        draft_entropies: torch.Tensor,
        kl_divergences: torch.Tensor,
        num_accepted: int,
        k_used: int,
    ) -> int:
        step_ent = float(draft_entropies.float().mean().item()) if draft_entropies.numel() > 0 else 0.0
        step_kl = float(kl_divergences.float().mean().item()) if kl_divergences.numel() > 0 else 0.0
        step_alpha = float(num_accepted) / max(k_used, 1)

        if self._step_count == 0:
            self._ema_entropy = step_ent
            self._ema_kl = step_kl
            self._ema_alpha = step_alpha
        else:
            lam = self.ema_decay
            self._ema_entropy = (1.0 - lam) * self._ema_entropy + lam * step_ent
            self._ema_kl = (1.0 - lam) * self._ema_kl + lam * step_kl
            self._ema_alpha = (1.0 - lam) * self._ema_alpha + lam * step_alpha

        # High confidence when draft entropy is low and draft-target KL is small.
        s_ent = (self.entropy_high - self._ema_entropy) / (self.entropy_high - self.entropy_low)
        s_ent = max(0.0, min(1.0, s_ent))
        s_kl = math.exp(-max(0.0, self._ema_kl) / self.kl_threshold)

        confidence = max(0.0, min(1.0, 0.7 * (s_ent * s_kl) + 0.3 * self._ema_alpha))
        target_k = int(round(self.k_min + (self.k_max - self.k_min) * confidence))

        if num_accepted == k_used and step_kl <= self.kl_threshold:
            target_k = max(target_k, min(self.k_max, k_used + 1))

        # Clamp step-to-step change so k doesn't oscillate wildly.
        delta = max(-self.max_step_delta, min(self.max_step_delta, target_k - self._current_k))
        next_k = max(self.k_min, min(self.k_max, self._current_k + delta))

        self.history.append(
            LookaheadRecord(
                step_idx=self._step_count,
                k_used=k_used,
                k_next=next_k,
                step_entropy=step_ent,
                step_kl=step_kl,
                ema_entropy=self._ema_entropy,
                ema_kl=self._ema_kl,
                ema_alpha=self._ema_alpha,
                step_alpha=step_alpha,
            )
        )
        self._current_k = next_k
        self._step_count += 1
        return next_k

    def summary(self) -> Dict[str, float]:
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
