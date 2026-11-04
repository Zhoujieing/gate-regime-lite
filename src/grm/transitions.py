"""Regime transitions. Missing observations are never converted to evidence."""
from __future__ import annotations

import numpy as np

RHO_NAMES = ("rho_pp", "rho_pn", "rho_np", "rho_nn")


def dominant_regimes(rho):
    rho = np.asarray(rho, dtype=float)
    if rho.ndim != 2 or rho.shape[1] != 4:
        raise ValueError("rho must have shape [tokens, 4]")
    valid = np.isfinite(rho).all(axis=1) & (rho.sum(axis=1) > 0)
    out = np.full(len(rho), -1, dtype=int)
    out[valid] = rho[valid].argmax(axis=1)
    return out


def transition_counts(sequence):
    seq = np.asarray(sequence, dtype=int)
    if seq.ndim != 1 or np.any((seq < -1) | (seq > 3)):
        raise ValueError("states must be a 1-D sequence in {-1,0,1,2,3}")
    counts = np.zeros((4, 4), dtype=np.int64)
    for a, b in zip(seq[:-1], seq[1:]):
        if a >= 0 and b >= 0:
            counts[a, b] += 1
    return counts


def transition_matrix(sequence):
    counts = transition_counts(sequence)
    den = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, den, out=np.full((4, 4), np.nan), where=den > 0)


def self_loop(sequence, state=2):
    counts = transition_counts(sequence)
    den = int(counts[state].sum())
    return (float(counts[state, state] / den) if den else float("nan")), den


def sliding_self_loop(sequence, window=10, past_only=False):
    """At t, use [t-window+1,t] (post) or [t-window,t) (pre).

    Incomplete windows and windows without an observed departure from np
    are NaN. No backfilling and no future token access.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    seq = np.asarray(sequence, dtype=int)
    values = np.full(len(seq), np.nan)
    denominators = np.zeros(len(seq), dtype=int)
    for t in range(len(seq)):
        end = t if past_only else t + 1
        if end >= window:
            values[t], denominators[t] = self_loop(seq[end-window:end])
    return values, denominators


def monitor_summary(sequence, window=10, threshold=0.20):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    seq = np.asarray(sequence, dtype=int)
    values, denominators = sliding_self_loop(seq, window)
    warnings = np.flatnonzero(np.isfinite(values) & (values > threshold))
    loop, support = self_loop(seq)
    valid = seq >= 0
    return {
        "np_self_loop": loop, "np_departures": support,
        "regime_stuck_ratio": float((seq[valid] == 2).mean()) if valid.any() else float("nan"),
        "warning_count": int(len(warnings)),
        "warning_rate": float(len(warnings) / np.isfinite(values).sum()) if np.isfinite(values).any() else float("nan"),
        "eligible_windows": int(np.isfinite(values).sum()),
        "first_warning_token": int(warnings[0]) if len(warnings) else None,
        "warning_positions": warnings.tolist(),
        "np_loop_seq": values.tolist(), "np_loop_support": denominators.tolist(),
        "dom_regime_seq": seq.tolist(),
        "transition_counts": transition_counts(seq).tolist(),
        "trans_matrix": transition_matrix(seq).tolist(),
    }


def regime_dynamics_features(summary):
    """Derive 5 dynamic regime features from the transition matrix in summary."""
    raw_tm = summary.get("trans_matrix")
    if raw_tm is None:
        return {
            "trans_entropy": float("nan"),
            "trans_rate": float("nan"),
            "pn_np_ratio": float("nan"),
            "p2n_rate": float("nan"),
            "nn_pp_ratio": float("nan"),
        }
    # Convert None→nan→0; a completely empty matrix gets skipped below
    tm = np.asarray(raw_tm, dtype=float)
    tm = np.nan_to_num(tm, nan=0.0)
    if tm.sum() == 0:
        return {
            "dyn_trans_entropy": float("nan"),
            "dyn_trans_rate": float("nan"),
            "dyn_pn_np_ratio": float("nan"),
            "dyn_p2n_rate": float("nan"),
            "dyn_nn_pp_ratio": float("nan"),
        }
    # Shannon entropy of the 16-element flattened transition matrix
    flat = tm.ravel()
    positive = flat > 0
    entropy = -np.sum(flat[positive] * np.log(flat[positive]))
    # Overall transition rate = 1 - mean diagonal
    diag = np.diagonal(tm)
    trans_rate = 1.0 - float(diag.mean())
    # pn↔np asymmetry: P(pn→np) / P(np→pn)
    pn_to_np = tm[1, 2]
    np_to_pn = tm[2, 1]
    if np_to_pn > 0 and pn_to_np > 0:
        pn_np_ratio = float(pn_to_np / np_to_pn)
    elif pn_to_np > 0:
        pn_np_ratio = 2.0  # cap extreme ratio
    else:
        pn_np_ratio = 1.0
    # p→n escape rate: P(pp→pn) + P(pp→np)
    p2n_rate = float(tm[0, 1] + tm[0, 2])
    # nn vs pp stability ratio
    nn_self = tm[3, 3]
    pp_self = tm[0, 0]
    if pp_self > 0 and nn_self > 0:
        nn_pp_ratio = float(nn_self / pp_self)
    elif nn_self > 0:
        nn_pp_ratio = 2.0
    else:
        nn_pp_ratio = 1.0
    return {
        "trans_entropy": float(entropy),
        "trans_rate": trans_rate,
        "pn_np_ratio": pn_np_ratio,
        "p2n_rate": p2n_rate,
        "nn_pp_ratio": nn_pp_ratio,
    }


def first_divergence(a, b, tolerance=1e-8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    indices = np.flatnonzero(np.isfinite(a[:n]) & np.isfinite(b[:n]) & (np.abs(a[:n]-b[:n]) > tolerance))
    return int(indices[0]) if len(indices) else None


def joint_transition_kl(p, q, pseudocount=1e-8):
    """KL between normalized joint transition counts, not unnormalized rows."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.shape != (4, 4) or q.shape != (4, 4) or (p < 0).any() or (q < 0).any():
        raise ValueError("expected nonnegative 4x4 transition counts")
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("transition counts must be finite")
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    p, q = p.ravel()+pseudocount, q.ravel()+pseudocount
    p, q = p/p.sum(), q/q.sum()
    return max(0.0, float(np.sum(p*np.log(p/q))))
