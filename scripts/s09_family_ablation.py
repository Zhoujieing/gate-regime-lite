#!/usr/bin/env python
"""4-way ablation: regime only, logit only, abs_mass only, combined.

Runs on a workdir (default: main). For each combination, reports:
- pooled CV AUROC (pair-grouped)
- within-pair AUC
- median single-feature AUROC within the block

Usage:
    python scripts/s09_family_ablation.py --workdir experiments/length_matched
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from grm.config import load_cfg, work_root
from grm.evaluate import group_cv_predict, single_feature_auc
from grm.stats import bootstrap_auc
import s04_analyze


def _within_pair(y, p, groups):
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
    return (hits + 0.5 * ties) / tot if tot else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    manifest = s04_analyze._load_manifest(root / "data" / "processed" / "manifest.parquet")
    seq_df, diff_df, agg_names = s04_analyze._load_sequences(manifest)
    aggs = list(cfg.get("model_aggs", ["first3", "common"]))

    logit_cols = s04_analyze._baseline_a_columns(seq_df.columns, aggs)
    abs_cols   = s04_analyze._columns_for(seq_df.columns, aggs, ["abs_mass"])
    regime_cols= s04_analyze._regime_only_columns(seq_df.columns, aggs)   # excludes abs_mass
    len_cols   = ["log_answer_len"]
    print(f"[{root.name}] {len(seq_df['pair_id'].unique())} pairs, {len(seq_df)} sequences")
    print(f"  logit: {len(logit_cols)}, abs_mass: {len(abs_cols)}, regime: {len(regime_cols)}")

    y      = seq_df["label"].to_numpy(int)
    groups = seq_df["pair_id"].to_numpy()
    n_splits = min(int(cfg.get("cv_folds", 5)), max(2, int(seq_df["pair_id"].nunique())))
    C = float(cfg.get("logreg_C", 0.5))

    combos = [
        ("regime only",       regime_cols),
        ("logit only",        logit_cols),
        ("abs_mass only",     abs_cols),
        ("regime + logit",    regime_cols + logit_cols),
        ("regime + abs_mass", regime_cols + abs_cols),
        ("logit + abs_mass",  logit_cols + abs_cols),
        ("all three",         regime_cols + logit_cols + abs_cols),
    ]

    rows = []
    for name, cols in combos:
        X = seq_df[cols].to_numpy(float)
        res = group_cv_predict(X, y, groups, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(y, res["oof"], groups, rounds=args.rounds, seed=args.seed)
        wp = _within_pair(y, res["oof"], groups)
        # single-feature AUCs within this block
        sfa = [single_feature_auc(y, X[:, j])["auc_oriented"] for j in range(X.shape[1])]
        sfa = np.array(sfa)
        rows.append({
            "block": name,
            "n_features": len(cols),
            "pooled_auroc": au, "ci_lo": lo, "ci_hi": hi,
            "within_pair_auroc": wp,
            "median_single_feat_auc": float(np.median(sfa)),
            "n_single_feats_above_55": int((sfa > 0.55).sum()),
        })

    out = pd.DataFrame(rows)
    print("\n== 4-way + ablation on regime vs logit vs abs_mass ==")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    out.to_csv(root / "results" / "family_ablation.csv", index=False)


if __name__ == "__main__":
    main()
