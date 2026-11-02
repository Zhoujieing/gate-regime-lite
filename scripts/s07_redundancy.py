#!/usr/bin/env python
"""Why don't regime features improve the baseline?  Collinearity + residualisation.

Two checks, both CPU only (reuse the already-collected npz shards):

1. Collinearity ("the regime signal rides the same confidence stream as the
   logits"): within-pair differences of every regime feature are correlated
   with the within-pair differences of the logit features and of answer
   length.  We report the distribution of ``|r|`` and the R^2 of each regime
   feature explained by the ``baseline_a`` / ``baseline_b`` / length blocks.

2. Conditional (in)relevance (marginal-significant but conditionally null):
   regress each regime feature on a baseline block *inside every CV training
   fold* (no leakage), train the classifier on the residuals, and measure the
   pair-grouped CV AUROC.  If the regime signal is fully subsumed by the
   baseline, residualised AUROC collapses to ~0.5.

Run once per experiment root, e.g.:

    python scripts/s07_redundancy.py --workdir experiments/length_matched
    python scripts/s07_redundancy.py --workdir experiments/length_exact
    python scripts/s07_redundancy.py            # main experiment
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from grm.config import load_cfg, work_root
from grm.evaluate import _make_pipeline
from grm.stats import bootstrap_auc, paired_bootstrap_auc_delta

import s04_analyze


def _resid_cv(X_regime, X_base, y, groups, n_splits, C, seed):
    """Fold-internal residualisation + logistic CV.

    Returns OOF predictions for (a) the residuals and (b) the raw regime
    features using identical fold definitions, so the deliverable is a paired
    delta between the two.
    """
    n = len(y)
    from sklearn.model_selection import StratifiedGroupKFold
    try:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(cv.split(np.zeros((n, 1)), y, groups))
    except Exception:
        from sklearn.model_selection import GroupKFold
        cv = GroupKFold(n_splits=n_splits)
        splits = list(cv.split(np.zeros((n, 1)), y, groups))

    oof_resid = np.full(n, np.nan)
    oof_raw = np.full(n, np.nan)
    r2_rows = []
    for tr, te in splits:
        Atr = np.column_stack([np.ones(len(tr)), X_base[tr]])
        beta, *_ = np.linalg.lstsq(Atr, X_regime[tr], rcond=None)
        Xr_tr = X_regime[tr] - Atr @ beta
        Ate = np.column_stack([np.ones(len(te)), X_base[te]])
        Xr_te = X_regime[te] - Ate @ beta
        for j in range(X_regime.shape[1]):
            yy = X_regime[tr][:, j]
            ss_res = float(np.sum((yy - Atr @ beta[:, j]) ** 2))
            ss_tot = float(np.sum((yy - yy.mean()) ** 2))
            r2_rows.append(1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"))
        m1 = _make_pipeline(C=C).fit(Xr_tr, y[tr])
        oof_resid[te] = m1.predict_proba(Xr_te)[:, 1]
        m0 = _make_pipeline(C=C).fit(X_regime[tr], y[tr])
        oof_raw[te] = m0.predict_proba(X_regime[te])[:, 1]
    return oof_resid, oof_raw, np.asarray(r2_rows)


def _within_pair_auc(y, p, groups):
    """Fraction of pairs where p(hallucinated) > p(correct), ties = 0.5."""
    df = pd.DataFrame({"y": y, "p": p, "g": groups})
    hits, ties, tot = 0, 0, 0
    for _, g in df.groupby("g"):
        if g["y"].nunique() < 2:
            continue
        pc = float(g.loc[g["y"] == 0, "p"].iloc[0])
        ph = float(g.loc[g["y"] == 1, "p"].iloc[0])
        tot += 1
        if ph > pc:
            hits += 1
        elif ph == pc:
            ties += 1
    return (hits + 0.5 * ties) / tot if tot else float("nan"), tot


def _pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--bootstrap-rounds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    manifest_path = root / "data" / "processed" / "manifest.parquet"

    manifest = s04_analyze._load_manifest(manifest_path)
    seq_df, diff_df, agg_names = s04_analyze._load_sequences(manifest)
    aggs = list(cfg.get("model_aggs", ["first3", "common"]))
    tag = root.name if str(root) != str(PROJECT_ROOT) else "main"
    print(f"[{tag}] {len(diff_df)} pairs, {len(seq_df)} sequences")

    regime_cols = s04_analyze._regime_only_columns(seq_df.columns, aggs)
    logit_cols = s04_analyze._baseline_a_columns(seq_df.columns, aggs)
    abs_cols = s04_analyze._columns_for(seq_df.columns, aggs, ["abs_mass"])
    b_b_cols = logit_cols + abs_cols

    # ------------------------------------------------------- 1. collinearity
    print("\n== R1: |r| of each regime pair-difference vs reference features ==")
    ref_blocks = {
        "answer_logprob": [c for c in logit_cols if c.split("|")[0] == "answer_logprob"],
        "other logit feats": [c for c in logit_cols if c.split("|")[0] != "answer_logprob"],
        "abs_mass": abs_cols,
        "log_answer_len": ["log_answer_len_diff"],
    }
    corr_rows = []
    for c in regime_cols:
        d = diff_df[c].to_numpy(float)
        rec = {"feature": c}
        for label, cols in ref_blocks.items():
            rs = [_pearson(d, diff_df[cc].to_numpy(float)) for cc in cols]
            rs = [abs(r) for r in rs if np.isfinite(r)]
            rec[label] = float(np.nanmax(rs)) if rs else float("nan")
        corr_rows.append(rec)
    corr = pd.DataFrame(corr_rows)
    print("median / p90 / max |r| over", len(corr), "regime features:")
    for label in ref_blocks:
        v = corr[label].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v):
            print(f"  {label:24s} med={np.median(v):.3f}  p90={np.percentile(v, 90):.3f}  "
                  f"max={np.nanmax(v):.3f}")

    # R^2 of each regime feature explained by each baseline block (pair diffs).
    print("\n   R2 of regime features explained by blocks (pair diffs):")
    Xr = diff_df[regime_cols].to_numpy(float)
    for label, block in [("logit (baseline_a)", logit_cols),
                         ("logit+abs_mass (baseline_b)", b_b_cols),
                         ("log_answer_len", ["log_answer_len_diff"])]:
        Xb = diff_df[block].to_numpy(float)
        A = np.column_stack([np.ones(len(Xb)), Xb])
        beta, *_ = np.linalg.lstsq(A, Xr, rcond=None)
        pred = A @ beta
        ss_res = np.nansum((Xr - pred) ** 2, axis=0)
        ss_tot = np.nansum((Xr - Xr.mean(axis=0)) ** 2, axis=0)
        r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
        v = r2[np.isfinite(r2)]
        print(f"    {label:26s} med R2={np.median(v):.3f}  p90={np.percentile(v, 90):.3f}  "
              f"max={np.nanmax(v):.3f}")

    # ------------------------------------------------ 2. residualisation
    print("\n== R2: conditional AUROC after partialling out baseline blocks ==")
    X = seq_df[regime_cols].to_numpy(float)
    Xb = seq_df[b_b_cols].to_numpy(float)
    X_len = seq_df[["log_answer_len"]].to_numpy(float)
    Xb_len = np.column_stack([Xb, X_len])
    y = seq_df["label"].to_numpy(int)
    groups = seq_df["pair_id"].to_numpy()
    n_splits = min(int(cfg.get("cv_folds", 5)), max(2, int(seq_df["pair_id"].nunique())))
    C = float(cfg.get("logreg_C", 0.5))

    from grm.evaluate import group_cv_predict
    raw = group_cv_predict(X, y, groups, n_splits=n_splits, C=C, seed=args.seed)
    _, n_pair = _within_pair_auc(y, raw["oof"], groups)
    print(f"  regime_only (raw, n_features={len(regime_cols)})  AUC={raw['auroc']:.4f}")

    rows = []
    for label, Xbase in [
        ("partial out len (1)", X_len),
        ("partial out logit", Xb[:, : len(logit_cols)]),
        ("partial out baseline_b", Xb),
        ("partial out baseline_b+len", Xb_len),
    ]:
        oof_resid, oof_raw, r2s = _resid_cv(X, Xbase, y, groups, n_splits, C, args.seed)
        auroc, lo, hi = bootstrap_auc(y, oof_resid, groups, rounds=args.bootstrap_rounds, seed=args.seed)
        delta, dlo, dhi = paired_bootstrap_auc_delta(
            y, oof_raw, oof_resid, groups, rounds=args.bootstrap_rounds, seed=args.seed)
        within, _ = _within_pair_auc(y, oof_resid, groups)
        rows.append({
            "model": label,
            "auroc_resid": auroc, "ci_lo": lo, "ci_hi": hi,
            "delta_vs_raw_regime": delta, "delta_ci_lo": dlo, "delta_ci_hi": dhi,
            "within_pair_auc_resid": within,
            "median_feat_R2_of_block": float(np.nanmedian(r2s)),
        })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    out.to_csv(res / "residual_auc.csv", index=False)
    corr.to_csv(res / "redundancy_correlation.csv", index=False)


if __name__ == "__main__":
    main()
