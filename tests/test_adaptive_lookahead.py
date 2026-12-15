"""Unit tests for the entropy- and KL-adaptive lookahead controller."""

from __future__ import annotations

import torch

from src.speculative.adaptive_lookahead import AdaptiveLookaheadController


def test_adaptive_lookahead_increases_under_low_entropy_and_low_kl() -> None:
    ctrl = AdaptiveLookaheadController(
        k_min=1,
        k_max=8,
        k_init=3,
        entropy_low=0.5,
        entropy_high=2.5,
        kl_threshold=0.25,
        ema_decay=0.5,
    )
    assert ctrl.get_k() == 3

    for _ in range(5):
        k_used = ctrl.get_k()
        ctrl.update(
            draft_entropies=torch.full((k_used,), 0.2),
            kl_divergences=torch.full((k_used,), 0.01),
            num_accepted=k_used,
            k_used=k_used,
        )

    assert ctrl.get_k() >= 6
    assert ctrl.get_k() <= 8


def test_adaptive_lookahead_shrinks_under_high_entropy_and_high_kl() -> None:
    ctrl = AdaptiveLookaheadController(
        k_min=1,
        k_max=8,
        k_init=6,
        entropy_low=0.5,
        entropy_high=2.5,
        kl_threshold=0.2,
        ema_decay=0.5,
    )
    for _ in range(6):
        k_used = ctrl.get_k()
        ctrl.update(
            draft_entropies=torch.full((k_used,), 3.5),
            kl_divergences=torch.full((k_used,), 1.5),
            num_accepted=0,
            k_used=k_used,
        )

    assert ctrl.get_k() <= 2
    assert ctrl.get_k() >= 1
