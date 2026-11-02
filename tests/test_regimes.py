#!/usr/bin/env python
"""Unit tests for the regime core.

The hand-built example has exactly one neuron in each regime.  It is small
enough to check by hand, and it exercises the sign conventions, the
mass-weighted fractions, completeness and the top-k composition.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.regimes import (  # noqa: E402
    REGIME_NAMES,
    check_completeness,
    regime_stats,
    regime_tensors,
)


def test_masks_are_mutually_exclusive_and_complete() -> None:
    g = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    v = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    masks = regime_tensors(g, v)

    counts = [int(masks[name].sum().item()) for name in REGIME_NAMES]
    assert counts == [1, 1, 1, 1], counts

    total = sum(masks[name].to(torch.int32) for name in REGIME_NAMES)
    assert torch.equal(total, torch.ones_like(total)), total


def test_hand_computed_regimes_and_output_signs() -> None:
    g = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    v = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    stats, o = regime_stats(g, v, topk=4)

    # pp: (+,+), np: (-,+), pn: (+,-), nn: (-,-)
    # SiLU(-1) is negative, so np is negative and nn is positive.
    expected_signs = torch.tensor([[True, False, False, True]])
    assert torch.equal(o > 0, expected_signs), o

    check_completeness(stats)
    assert abs(float(stats["rho_sum"].item()) - 1.0) < 1e-6

    # |o| is silu(1) for the two open-gate neurons and silu(-1) for the two
    # closed-gate neurons, so pp == pn and np == nn by construction.
    assert torch.allclose(stats["rho_pp"], stats["rho_pn"], atol=1e-6)
    assert torch.allclose(stats["rho_np"], stats["rho_nn"], atol=1e-6)
    assert float(stats["rho_pp"].item()) > float(stats["rho_np"].item())
    silu_1 = float(torch.nn.functional.silu(torch.tensor(1.0)))
    silu_neg1 = float(torch.nn.functional.silu(torch.tensor(-1.0)))
    expected_open = (2.0 * silu_1) / (2.0 * (silu_1 + abs(silu_neg1)))
    assert abs(float(stats["gate_open_rate"].item()) - expected_open) < 1e-6
    assert abs(float(stats["pos_mass_frac"].item()) - 0.5) < 1e-6
    assert abs(float(stats["neg_mass_frac"].item()) - 0.5) < 1e-6

    # kappa_echo is |o_nn| / max|o| = |silu(-1)| / silu(1).
    expected_kappa = abs(silu_neg1) / silu_1
    assert abs(float(stats["kappa_echo"].item()) - expected_kappa) < 1e-5

    # Top-4 composition includes every neuron exactly once.
    for name in REGIME_NAMES:
        assert abs(float(stats[f"pi_{name}"].item()) - 0.25) < 1e-6
    # The two strongest positive outputs are pp and nn, so the top-k positive
    # dashboard is half echo.
    assert abs(float(stats["strong_nn_share"].item()) - 0.5) < 1e-6


def test_zero_activation_is_finite_and_ignored_by_completeness() -> None:
    g = torch.zeros(2, 8)
    v = torch.zeros(2, 8)
    stats, o = regime_stats(g, v, topk=4)
    check_completeness(stats)

    assert torch.equal(o, torch.zeros_like(o))
    assert torch.isfinite(stats["rho_sum"]).all()
    assert torch.equal(stats["valid"], torch.zeros_like(stats["valid"]))
    # With zero mass all four fractions are zero, not NaN.
    assert float(stats["rho_sum"].abs().max().item()) < 1e-7


def test_single_regime_cases() -> None:
    cases = {
        "pp": (torch.ones(1, 5), torch.ones(1, 5)),
        "pn": (torch.ones(1, 5), -torch.ones(1, 5)),
        "np": (-torch.ones(1, 5), torch.ones(1, 5)),
        "nn": (-torch.ones(1, 5), -torch.ones(1, 5)),
    }
    for regime, (g, v) in cases.items():
        stats, _ = regime_stats(g, v, topk=3)
        check_completeness(stats)
        assert abs(float(stats[f"rho_{regime}"].item()) - 1.0) < 1e-6, regime
        for other in REGIME_NAMES:
            if other != regime:
                assert float(stats[f"rho_{other}"].item()) < 1e-6, (regime, other)


def test_bf16_inputs_are_promoted_to_float32() -> None:
    g = torch.tensor([[1.0, -1.0, 1.0, -1.0]], dtype=torch.bfloat16)
    v = torch.tensor([[1.0, 1.0, -1.0, -1.0]], dtype=torch.bfloat16)
    stats, o = regime_stats(g, v, topk=4)
    check_completeness(stats, tol=1e-5)
    assert o.dtype == torch.float32
    assert stats["rho_pp"].dtype == torch.float32


def main() -> None:
    tests = [
        test_masks_are_mutually_exclusive_and_complete,
        test_hand_computed_regimes_and_output_signs,
        test_zero_activation_is_finite_and_ignored_by_completeness,
        test_single_regime_cases,
        test_bf16_inputs_are_promoted_to_float32,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print("\nALL REGIME TESTS PASSED")


if __name__ == "__main__":
    main()
