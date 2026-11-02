"""Discriminative evaluation with pair-grouped cross-validation."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _make_pipeline(C: float = 0.5) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
        )),
    ])


def group_cv_predict(
    X: np.ndarray,
    y: Sequence[int],
    groups: Sequence,
    n_splits: int = 5,
    C: float = 0.5,
    seed: int = 0,
) -> Dict[str, object]:
    """Out-of-fold predictions with pair-grouped stratified CV.

    Both sequences from the same pair always land in the same fold, so the
    classifier cannot memorise the prompt/answer pair identity.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(int(n_splits), n_groups))
    # StratifiedGroupKFold needs at least two groups per class in practice;
    # fall back to GroupKFold if stratification is impossible.
    try:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(cv.split(X, y, groups))
    except Exception:
        from sklearn.model_selection import GroupKFold
        cv = GroupKFold(n_splits=n_splits)
        splits = list(cv.split(X, y, groups))

    oof = np.full(len(y), np.nan, dtype=np.float64)
    fold_aucs: List[float] = []
    for tr, te in splits:
        model = _make_pipeline(C=C)
        model.fit(X[tr], y[tr])
        pred = model.predict_proba(X[te])[:, 1]
        oof[te] = pred
        if len(np.unique(y[te])) >= 2:
            fold_aucs.append(float(roc_auc_score(y[te], pred)))

    mask = np.isfinite(oof)
    if len(np.unique(y[mask])) >= 2:
        auroc = float(roc_auc_score(y[mask], oof[mask]))
        ap = float(average_precision_score(y[mask], oof[mask]))
    else:
        auroc = float("nan")
        ap = float("nan")
    return {
        "auroc": auroc,
        "ap": ap,
        "oof": oof,
        "fold_aucs": fold_aucs,
        "n_splits": n_splits,
    }


def single_feature_auc(y: Sequence[int], x: Sequence[float]) -> Dict[str, float]:
    """Raw and oriented AUROC for one feature.

    ``y=1`` means hallucinated.  A feature that is higher in correct answers
    has raw AUROC < 0.5; ``auc_oriented`` flips it so that >= 0.5 is easier to
    read.
    """
    y = np.asarray(y).astype(int)
    x = np.asarray(x, dtype=np.float64)
    mask = np.isfinite(x)
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
        return {"auroc": float("nan"), "auc_oriented": float("nan"),
                "orientation": "nan", "n": int(mask.sum())}
    raw = float(roc_auc_score(y[mask], x[mask]))
    if raw >= 0.5:
        oriented, orientation = raw, "higher_in_hallucinated"
    else:
        oriented, orientation = 1.0 - raw, "higher_in_correct"
    return {"auroc": raw, "auc_oriented": oriented,
            "orientation": orientation, "n": int(mask.sum())}
