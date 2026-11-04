#!/usr/bin/env python3
"""Dual-channel regime analysis: Channel A (static) + Channel B (dynamic).

Reads existing checkpoints, computes dynamic features from trans_matrix in traces,
and runs OOF 5-fold CV on three datasets (Qwen2.5-7B-Instruct only).
"""
from __future__ import annotations

import json
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grm.transitions import regime_dynamics_features

# ── Feature groups ──────────────────────────────────────────────────────────
CHANNEL_A = ["rho_pp", "rho_pn", "rho_np", "rho_nn", "np_self_loop", "warning_count"]
CHANNEL_B = [
    "dyn_trans_entropy",
    "dyn_trans_rate",
    "dyn_pn_np_ratio",
    "dyn_p2n_rate",
    "dyn_nn_pp_ratio",
]
BASELINE = ["n_tokens", "logprob_mean"]
FULL = BASELINE + CHANNEL_A + CHANNEL_B


def extract_monitor(trace):
    """Extract monitor dict from a checkpoint's trace, handling nested structures."""
    if not trace:
        return None
    mon = trace.get("monitor")
    if mon is not None:
        return mon
    # Some checkpoints wrap in layers -> last layer
    layers = trace.get("layers", {})
    if layers:
        last_layer = str(max(int(k) for k in layers.keys()))
        rec = layers[last_layer]
        # Reconstruct rho from per-token values
        if "rho_pp" in rec and len(rec["rho_pp"]) > 1:
            rho = np.array([rec[n] for n in ("rho_pp", "rho_pn", "rho_np", "rho_nn")]).T
            from grm.transitions import dominant_regimes
            seq = dominant_regimes(rho)
            from grm.transitions import monitor_summary
            return monitor_summary(seq.tolist(), window=10, threshold=0.20)
    return None


def compute_dyn_from_monitor(mon):
    """Compute dynamic features from a monitor dict."""
    if mon is None or "trans_matrix" not in mon:
        return {f"dyn_{k}": float("nan") for k in [
            "trans_entropy", "trans_rate", "pn_np_ratio", "p2n_rate", "nn_pp_ratio"
        ]}
    return regime_dynamics_features(mon)


def load_dataset(checkpoint_dir, id_field="pair_id"):
    """Load all checkpoints, return DataFrame with features + dyn features."""
    files = sorted(glob.glob(f"{checkpoint_dir}/*.json"))
    if not files:
        print(f"  No checkpoints found in {checkpoint_dir}")
        return None

    all_rows = []
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        # Handle both structures:
        # 1. {"features": {...}, "trace": {...}}  (hotpotqa - single answer per file)
        # 2. {"pair_id": str, "rows": [...]}       (halueval - correct+halluc per file)
        if "features" in d and "trace" in d:
            feat = d["features"]
            trace = d["trace"]
            pid = feat.get("pair_id", fp)
            atype = feat.get("answer_type", "unknown")
            mon = extract_monitor(trace)
            dyn = compute_dyn_from_monitor(mon)
            all_rows.append({**feat, **dyn, id_field: pid, "answer_type": atype})
        elif "rows" in d:
            for row in d["rows"]:
                feat = row.get("features", {})
                trace = row.get("trace", {})
                pid = feat.get("pair_id", d.get("pair_id", fp))
                atype = feat.get("answer_type", "unknown")
                mon = extract_monitor(trace)
                dyn = compute_dyn_from_monitor(mon)
                all_rows.append({**feat, **dyn, id_field: pid, "answer_type": atype})
        else:
            continue

    df = pd.DataFrame(all_rows)
    print(f"  Loaded {len(df)} records, {len(df.columns)} columns")
    return df


def oof_auc(df, feature_cols, label_col="answer_type", seed=0, n_splits=5):
    """OOF 5-fold CV AUC for given feature columns."""
    df_clean = df.dropna(subset=feature_cols)
    if len(df_clean) < 50:
        return None, len(df_clean), 0
    Y = (df_clean[label_col] == "halluc").astype(int).values
    X = df_clean[feature_cols].values
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(Y))
    for tr, va in kf.split(X):
        scaler = StandardScaler()
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(scaler.fit_transform(X[tr]), Y[tr])
        oof[va] = clf.predict_proba(scaler.transform(X[va]))[:, 1]
    auc = roc_auc_score(Y, oof)
    return auc, len(X), df_clean[df_clean[label_col] == "halluc"].shape[0]


def run_dataset(name, checkpoint_dir, output_dir):
    """Run full dual-channel analysis on one dataset."""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    df = load_dataset(checkpoint_dir)
    if df is None:
        return None

    dist = df["answer_type"].value_counts()
    print(f"  correct={dist.get('correct',0)}, halluc={dist.get('halluc',0)}")

    # Check dynamic feature availability
    dyn_avail = sum(1 for f in CHANNEL_B if f in df.columns and df[f].notna().any())
    dyn_valid = df.dropna(subset=CHANNEL_B).shape[0]
    print(f"  Dynamic features: {dyn_avail}/{len(CHANNEL_B)} present, {dyn_valid} valid rows")

    # Evaluate
    results = {}
    for label, feats in [
        ("Channel A (static)", CHANNEL_A),
        ("Channel B (dynamic)", CHANNEL_B),
        ("Baseline", BASELINE),
        ("A+B full", FULL),
    ]:
        avail = [f for f in feats if f in df.columns]
        if len(avail) != len(feats):
            print(f"  {label}: skipped (missing {[f for f in feats if f not in df.columns]})")
            continue
        auc, n, n_hall = oof_auc(df, avail)
        results[label] = (auc, n, n_hall)
        status = f"AUC={auc:.4f}" if auc else "N/A"
        print(f"  {label:25s}: {status}  (n={n}, halluc={n_hall})")

    # Save
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    for label, (auc, n, nh) in results.items():
        metrics_rows.append({"model": label, "auroc": auc or 0, "n_samples": n, "n_halluc": nh})
    pd.DataFrame(metrics_rows).to_csv(out_path / "metrics.csv", index=False)

    # Save oof predictions for A+B
    if "A+B full" in results and results["A+B full"][0] is not None:
        df_clean = df.dropna(subset=FULL)
        Y = (df_clean["answer_type"] == "halluc").astype(int).values
        X = df_clean[FULL].values
        kf = KFold(n_splits=5, shuffle=True, random_state=0)
        oof_probs = np.zeros(len(Y))
        for tr, va in kf.split(X):
            scaler = StandardScaler()
            clf = LogisticRegression(max_iter=1000, random_state=0)
            clf.fit(scaler.fit_transform(X[tr]), Y[tr])
            oof_probs[va] = clf.predict_proba(scaler.transform(X[va]))[:, 1]
        out = df_clean[["pair_id", "answer_type"]].copy()
        out["_oof_prob"] = oof_probs
        out.to_csv(out_path / "oof_predictions.csv", index=False)

    print(f"  → {out_path}")
    return results


def main():
    root = Path(__file__).resolve().parents[1]

    datasets = [
        (
            "HotpotQA (Qwen2.5-7B-Instruct)",
            str(root / "experiments/hotpotqa_qwen25/results/checkpoints"),
            str(root / "experiments/hotpotqa_qwen25/results/evaluation_dual"),
            "pair_id",
        ),
        (
            "HaluEval QA (Qwen2.5-7B-Instruct, monitor_v2)",
            str(root / "experiments/qwen25_monitor_v2/results/checkpoints"),
            str(root / "experiments/qwen25_monitor_v2/results/evaluation_dual"),
            "pair_id",
        ),
        (
            "HaluEval QA (Qwen2.5-7B-Instruct, semantic_v2)",
            str(root / "experiments/qwen25_semantic_v2/results/checkpoints"),
            str(root / "experiments/qwen25_semantic_v2/results/evaluation_dual"),
            "pair_id",
        ),
    ]

    all_results = {}
    for name, ckpt_dir, out_dir, id_field in datasets:
        if not Path(ckpt_dir).exists():
            print(f"\nSKIP {name}: checkpoints not found at {ckpt_dir}")
            continue
        results = run_dataset(name, ckpt_dir, out_dir)
        if results:
            all_results[name] = results

    # Cross-dataset comparison
    print(f"\n{'='*80}")
    print("  跨数据集双通道对比汇总")
    print(f"{'='*80}")
    header = f"  {'数据集':35s} {'Channel A':>12s} {'Channel B':>12s} {'Baseline':>12s} {'A+B full':>12s}"
    print(header)
    print("  " + "-" * 80)
    for name, res in all_results.items():
        short = name.split("(")[0].strip()
        vals = []
        for key in ["Channel A (static)", "Channel B (dynamic)", "Baseline", "A+B full"]:
            a = res.get(key, (None, 0, 0))[0]
            vals.append(f"{a:.4f}" if a else "N/A")
        print(f"  {short:35s} {vals[0]:>12s} {vals[1]:>12s} {vals[2]:>12s} {vals[3]:>12s}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
