"""Aggregate per-token features to answer-level features."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _nanmean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    mask = np.isfinite(x)
    if not mask.any():
        return float("nan")
    return float(x[mask].mean())


def _nanmax(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    mask = np.isfinite(x)
    if not mask.any():
        return float("nan")
    return float(x[mask].max())


def aggregate_token_features(
    tok_feats: Dict[str, np.ndarray],
    common_len: Optional[int] = None,
    head_len: int = 10,
) -> Dict[str, float]:
    """Aggregate each token-level array with several position windows.

    ``first3`` and ``common`` are the primary windows.  ``first3`` uses the
    first three post-answer-token states; ``common`` uses the shared prefix
    length of the correct and hallucinated answers.
    """
    out: Dict[str, float] = {}
    for name, arr in tok_feats.items():
        a = np.asarray(arr, dtype=np.float64).reshape(-1)
        n = a.size
        if n == 0:
            continue
        first = float(a[0]) if np.isfinite(a[0]) else float("nan")
        out[f"{name}|first"] = first
        out[f"{name}|first3"] = _nanmean(a[: min(3, n)])
        out[f"{name}|first10"] = _nanmean(a[: min(head_len, n)])
        if common_len is not None and common_len > 0:
            out[f"{name}|common"] = _nanmean(a[: min(common_len, n)])
        out[f"{name}|mean"] = _nanmean(a)
        out[f"{name}|max"] = _nanmax(a)
    return out


def aggregate(tok_feats: Dict[str, np.ndarray], head_len: int = 10) -> Dict[str, float]:
    return aggregate_token_features(tok_feats, common_len=None, head_len=head_len)
