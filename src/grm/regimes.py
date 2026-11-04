"""SwiGLU gate/value regime statistics.

This module is the numerical core of the project.  It must be correct once
and then treated as immutable.

For a SwiGLU MLP:

    g = W_gate h
    v = W_up h
    o = SiLU(g) * v

Signs are algebraic coordinates, not factual or semantic labels. Negative
SiLU values are generally nonzero. The four mutually exclusive regimes are:

    pp: g > 0,  v > 0   positive product
    pn: g > 0,  v <= 0  nonpositive product
    np: g <= 0, v > 0   nonpositive product
    nn: g <= 0, v <= 0  nonnegative product (double-negative case)

All statistics are computed in float32 even when the model runs in bf16.
In bf16 the four rho values sum to 1 only to about 1e-2, which is enough to
break the completeness assertion and to add noise to long-sequence means.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

EPS = 1e-8

REGIME_NAMES = ("pp", "pn", "np", "nn")

REGIME_FEATURES = (
    "rho_pp",
    "rho_pn",
    "rho_np",
    "rho_nn",
    "gate_open_rate",
    "pos_mass_frac",
    "neg_mass_frac",
    "abs_mass",
    "kappa_echo",
    "pi_pp",
    "pi_pn",
    "pi_np",
    "pi_nn",
    "strong_nn_share",
    "rho_sum",
)


def regime_tensors(g: torch.Tensor, v: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Return the four mutually exclusive boolean masks.

    ``g`` and ``v`` may have any leading shape followed by ``d_ff``.
    """
    return {
        "pp": (g > 0) & (v > 0),
        "pn": (g > 0) & (v <= 0),
        "np": (g <= 0) & (v > 0),
        "nn": (g <= 0) & (v <= 0),
    }


def regime_stats(
    g: torch.Tensor,
    v: torch.Tensor,
    topk: int = 32,
    eps: float = EPS,
    product: torch.Tensor | None = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Compute per-position regime statistics.

    Parameters
    ----------
    g, v:
        Pre-activations with shape ``[..., d_ff]``.  They are converted to
        float32 internally.
    topk:
        Number of top signed outputs used for the ``pi_*`` statistics.

    Returns
    -------
    stats:
        Dict of float32 tensors with shape ``[...]`` (one scalar per token).
    o:
        The float32 SwiGLU output with shape ``[..., d_ff]``.
    """
    g = g.float()
    v = v.float()
    # Capture callers pass the actual tensor entering down_proj. This also
    # observes interventions and the model's native-dtype multiplication.
    o = F.silu(g) * v if product is None else product.float()
    if o.shape != g.shape or v.shape != g.shape:
        raise ValueError("gate, up and actual product shapes must agree")
    a = o.abs()
    mass = a.sum(-1).clamp_min(eps)

    masks = regime_tensors(g, v)

    stats: Dict[str, torch.Tensor] = {}
    for name in REGIME_NAMES:
        m = masks[name]
        stats[f"rho_{name}"] = (a * m.to(a.dtype)).sum(-1) / mass

    stats["gate_open_rate"] = (a * (g > 0).to(a.dtype)).sum(-1) / mass
    stats["pos_mass_frac"] = o.clamp(min=0).sum(-1) / mass
    stats["neg_mass_frac"] = (-o).clamp(min=0).sum(-1) / mass
    stats["abs_mass"] = a.sum(-1)

    # Echo amplitude ratio: largest |o| in the nn regime divided by the
    # largest |o| overall.  Values well below 1 mean the echo cannot reach
    # the neuron's main dynamic range.
    o_nn_abs = (a * masks["nn"].to(a.dtype)).max(-1).values
    a_max = a.max(-1).values.clamp_min(eps)
    stats["kappa_echo"] = o_nn_abs / a_max

    # Regime composition of the top-k signed outputs.  This is the quantity
    # an automatic top-k dashboard would see.
    if o.numel() > 0:
        k = min(int(topk), o.shape[-1])
        idx = o.topk(k, dim=-1).indices
        for name in REGIME_NAMES:
            picked = masks[name].gather(-1, idx).to(a.dtype)
            stats[f"pi_{name}"] = picked.mean(-1)
    else:
        for name in REGIME_NAMES:
            stats[f"pi_{name}"] = torch.zeros_like(stats["rho_pp"])

    # Fraction of the strongest positive contributions that are double-negative
    # echoes.  Only positive values are counted in the denominator, matching
    # the "top-k positive dashboard" interpretation.
    if o.numel() > 0:
        k = min(int(topk), o.shape[-1])
        pos_val, pos_idx = o.clamp_min(0).topk(k, dim=-1)
        picked_nn = masks["nn"].gather(-1, pos_idx).to(a.dtype)
        is_pos = (pos_val > 0).to(a.dtype)
        denom = is_pos.sum(-1).clamp_min(1.0)
        stats["strong_nn_share"] = (picked_nn * is_pos).sum(-1) / denom
    else:
        stats["strong_nn_share"] = torch.zeros_like(stats["rho_pp"])

    stats["rho_sum"] = sum(stats[f"rho_{name}"] for name in REGIME_NAMES)
    stats["valid"] = (mass > eps).to(a.dtype)
    return stats, o


def check_completeness(stats: Dict[str, torch.Tensor], tol: float = 1e-5) -> None:
    """Raise if the four regime fractions do not sum to one.

    Positions whose activation mass is zero are ignored: their rho values are
    defined as zero by ``clamp_min(EPS)`` and carry no information.
    """
    rho_sum = stats["rho_sum"]
    valid = stats.get("valid")
    if valid is not None:
        rho_sum = rho_sum[valid > 0]
    if rho_sum.numel() == 0:
        return
    err = (rho_sum - 1.0).abs()
    if err.max().item() > tol:
        raise AssertionError(
            f"regime fractions do not sum to 1: max |sum(rho)-1| = "
            f"{err.max().item():.3e} (tol={tol:g})"
        )
