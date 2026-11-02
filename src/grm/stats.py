"""Paired statistics, permutation tests and bootstrap confidence intervals."""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score


def paired_effect(d: Sequence[float]) -> Dict[str, float]:
    """Paired mean difference, standardized effect size and Wilcoxon p."""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n < 3:
        return {"n": n, "d_mean": float("nan"), "d_sd": float("nan"),
                "dz": float("nan"), "p_wilcox": float("nan"), "w": float("nan")}
    sd = float(d.std(ddof=1))
    mean = float(d.mean())
    if sd == 0.0:
        # Constant differences carry no standardized effect.  In particular,
        # numerical noise in rho_sum should not produce a spurious p-value.
        return {"n": n, "d_mean": mean, "d_sd": sd,
                "dz": 0.0 if mean == 0.0 else float("nan"),
                "p_wilcox": 1.0, "w": float("nan")}
    dz = mean / sd
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            w, p = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        w, p = float(w), float(p)
    except ValueError:
        w, p = float("nan"), 1.0
    return {"n": n, "d_mean": mean, "d_sd": sd, "dz": float(dz),
            "p_wilcox": p, "w": w}


def sign_flip_perm(d: Sequence[float], rounds: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Two-sided sign-flip permutation test for a paired mean difference."""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"p_perm": float("nan"), "null_q99": float("nan"), "observed": float("nan")}
    rng = np.random.default_rng(seed)
    observed = abs(float(d.mean()))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(rounds), d.size))
    null = np.abs((signs * d).mean(axis=1))
    p = (1.0 + float((null >= observed).sum())) / (1.0 + float(rounds))
    return {
        "p_perm": p,
        "null_q99": float(np.percentile(null, 99)),
        "observed": observed,
    }


def bh_fdr(pvals: Sequence[float], q: float = 0.05) -> Tuple[np.ndarray, int]:
    """Benjamini-Hochberg FDR.  Returns (reject mask, number rejected)."""
    p = np.asarray(pvals, dtype=np.float64)
    ok = np.isfinite(p)
    reject = np.zeros(p.size, dtype=bool)
    if not ok.any():
        return reject, 0
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = order.size
    thr = q * (np.arange(1, m + 1)) / m
    passed = p[order] <= thr
    if not passed.any():
        return reject, 0
    k = int(np.max(np.where(passed)[0])) + 1
    reject[order[:k]] = True
    return reject, k


def _group_index(groups: Sequence) -> Dict:
    mapping: Dict = {}
    for i, g in enumerate(groups):
        mapping.setdefault(g, []).append(i)
    return mapping


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def bootstrap_auc(
    y: Sequence[int],
    p: Sequence[float],
    groups: Sequence,
    rounds: int = 1000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Group-level bootstrap CI for AUROC.

    Resampling groups (pairs) rather than individual sequences preserves the
    paired structure.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    mapping = _group_index(groups)
    unique = list(mapping.keys())
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(int(rounds)):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([mapping[g] for g in chosen])
        a = _auc(y[idx], p[idx])
        if np.isfinite(a):
            vals.append(a)
    point = _auc(y, p)
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_bootstrap_auc_delta(
    y: Sequence[int],
    p_base: Sequence[float],
    p_full: Sequence[float],
    groups: Sequence,
    rounds: int = 1000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Paired group bootstrap CI for AUROC(full) - AUROC(base)."""
    y = np.asarray(y)
    p_base = np.asarray(p_base, dtype=np.float64)
    p_full = np.asarray(p_full, dtype=np.float64)
    mapping = _group_index(groups)
    unique = list(mapping.keys())
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(int(rounds)):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([mapping[g] for g in chosen])
        a = _auc(y[idx], p_full[idx]) - _auc(y[idx], p_base[idx])
        if np.isfinite(a):
            vals.append(a)
    point = _auc(y, p_full) - _auc(y, p_base)
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def permutation_auc_paired(
    y: Sequence[int],
    p: Sequence[float],
    groups: Sequence,
    rounds: int = 200,
    seed: int = 0,
) -> Dict[str, float]:
    """Permutation p-value for an AUROC under within-pair label swapping.

    The null hypothesis is that the correct/hallucinated label within a pair
    is exchangeable.  Swapping labels inside each pair preserves the pairing
    and the class balance.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    mapping = _group_index(groups)
    observed = _auc(y, p)
    rng = np.random.default_rng(seed)
    null: List[float] = []
    for _ in range(int(rounds)):
        y_perm = y.copy()
        for idx in mapping.values():
            if len(idx) == 2 and rng.random() < 0.5:
                y_perm[idx[0]], y_perm[idx[1]] = y_perm[idx[1]], y_perm[idx[0]]
        a = _auc(y_perm, p)
        if np.isfinite(a):
            null.append(a)
    if not null:
        return {"auroc": observed, "p_perm": float("nan"), "null_mean": float("nan")}
    null_arr = np.asarray(null)
    # Two-sided: how often is |AUC-0.5| at least as large as observed?
    obs_dev = abs(observed - 0.5)
    p_val = (1.0 + float((np.abs(null_arr - 0.5) >= obs_dev).sum())) / (1.0 + len(null_arr))
    return {
        "auroc": observed,
        "p_perm": p_val,
        "null_mean": float(null_arr.mean()),
        "null_q95": float(np.percentile(null_arr, 95)),
    }
