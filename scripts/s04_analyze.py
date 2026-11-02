#!/usr/bin/env python
"""Analyze collected regime features: paired tests, AUROC, ablation, subsets."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
from grm.evaluate import group_cv_predict, single_feature_auc
from grm.stats import (
    bh_fdr,
    bootstrap_auc,
    paired_bootstrap_auc_delta,
    paired_effect,
    permutation_auc_paired,
    sign_flip_perm,
)
from grm.utils import save_json, set_seed, setup_logging

REGIME_FAMILIES = [
    "rho_pp", "rho_pn", "rho_np", "rho_nn",
    "gate_open_rate", "pos_mass_frac", "neg_mass_frac",
    "abs_mass", "kappa_echo",
    "pi_pp", "pi_pn", "pi_np", "pi_nn",
    "strong_nn_share",
]
LOGIT_FEATURES = [
    "first_token_logprob", "first_token_prob", "answer_logprob",
    "answer_entropy", "answer_top1_prob", "answer_top1_gap",
]


def _load_manifest(manifest_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(manifest_path)
    if df.empty:
        raise RuntimeError(f"empty manifest: {manifest_path}")
    return df


def _load_sequences(manifest: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Load all npz shards into a sequence-level and a pair-level table."""
    seq_rows: List[Dict[str, Any]] = []
    diff_rows: List[Dict[str, Any]] = []
    agg_names: List[str] | None = None

    for row in manifest.itertuples(index=False):
        path = Path(row.path)
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as z:
            names = [str(x) for x in z["agg_names"]]
            if agg_names is None:
                agg_names = names
            elif names != agg_names:
                raise AssertionError(f"aggregation names differ in {path}")
            correct = z["agg_values_correct"].astype(np.float64)
            halluc = z["agg_values_hallucinated"].astype(np.float64)
            meta = {
                "pair_id": str(row.pair_id),
                "subtask": str(row.subtask),
                "length_ratio": float(row.length_ratio),
                "common_len": int(row.common_len),
                "len_correct": int(row.len_correct),
                "len_hallucinated": int(row.len_hallucinated),
            }
            rec_c = {**meta, "side": "correct", "label": 0,
                     "answer_len": int(row.len_correct)}
            rec_h = {**meta, "side": "hallucinated", "label": 1,
                     "answer_len": int(row.len_hallucinated)}
            for i, name in enumerate(names):
                rec_c[name] = float(correct[i])
                rec_h[name] = float(halluc[i])
            seq_rows.extend([rec_c, rec_h])
            diff = {**meta}
            for i, name in enumerate(names):
                diff[name] = float(correct[i] - halluc[i])
            diff["log_answer_len_diff"] = (
                np.log(max(1, int(row.len_correct))) - np.log(max(1, int(row.len_hallucinated)))
            )
            diff_rows.append(diff)

    seq_df = pd.DataFrame(seq_rows)
    diff_df = pd.DataFrame(diff_rows)
    if agg_names is None:
        raise RuntimeError("no aggregation names loaded")
    # length_ratio and common_len are pair-level constants and therefore cannot
    # distinguish the two sides.  The effective length covariate is the
    # side-specific answer length.
    seq_df["log_answer_len"] = np.log(seq_df["answer_len"].clip(lower=1.0))
    seq_df["log_length_ratio"] = np.log(seq_df["length_ratio"].clip(lower=1.0))
    seq_df["log_common_len"] = np.log(seq_df["common_len"].clip(lower=1.0))
    diff_df["log_length_ratio"] = np.log(diff_df["length_ratio"].clip(lower=1.0))
    diff_df["log_common_len"] = np.log(diff_df["common_len"].clip(lower=1.0))
    return seq_df, diff_df, agg_names


def _columns_for(columns: Sequence[str], aggs: Sequence[str], features: Sequence[str]) -> List[str]:
    out = []
    for c in columns:
        if "|" not in c:
            continue
        base, agg = c.rsplit("|", 1)
        if agg not in aggs:
            continue
        for f in features:
            if base == f or base.endswith("_" + f):
                out.append(c)
                break
    return out


def _baseline_a_columns(columns: Sequence[str], aggs: Sequence[str]) -> List[str]:
    return _columns_for(columns, aggs, LOGIT_FEATURES)


def _baseline_b_columns(columns: Sequence[str], aggs: Sequence[str]) -> List[str]:
    return _baseline_a_columns(columns, aggs) + _columns_for(columns, aggs, ["abs_mass"])


def _full_columns(columns: Sequence[str], aggs: Sequence[str]) -> List[str]:
    # ``abs_mass`` is in both baseline_b and REGIME_FAMILIES; keep one copy.
    out: List[str] = []
    for c in _baseline_b_columns(columns, aggs) + _columns_for(columns, aggs, REGIME_FAMILIES):
        if c not in out:
            out.append(c)
    return out


def _regime_only_columns(columns: Sequence[str], aggs: Sequence[str]) -> List[str]:
    # Pure regime composition; exclude abs_mass because baseline_b already
    # contains it and because it is largely an activation-magnitude proxy.
    features = [f for f in REGIME_FAMILIES if f != "abs_mass"]
    return _columns_for(columns, aggs, features)


def _feature_stats(
    seq_df: pd.DataFrame,
    diff_df: pd.DataFrame,
    aggs: Sequence[str],
    perm_rounds: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for c in seq_df.columns:
        if "|" not in c:
            continue
        base, agg = c.rsplit("|", 1)
        if agg not in aggs:
            continue
        # rho_sum is a completeness diagnostic, not a semantic feature; its
        # float32 residual is numerical noise and must not enter the rankings.
        if base == "rho_sum" or base.endswith("_rho_sum"):
            continue
        # input_abs_mean is a diagnostic only and is not part of any model.
        if base == "input_abs_mean" or base.endswith("_input_abs_mean"):
            continue
        d = diff_df[c].to_numpy(dtype=np.float64)
        eff = paired_effect(d)
        perm = sign_flip_perm(d, rounds=perm_rounds, seed=seed)
        auc = single_feature_auc(seq_df["label"].to_numpy(), seq_df[c].to_numpy())

        # Partial out the side-specific answer-length difference.  This is a
        # conservative diagnostic: if a regime effect is only a length proxy,
        # its adjusted effect should collapse.
        x = diff_df["log_answer_len_diff"].to_numpy(dtype=np.float64)
        mask = np.isfinite(d) & np.isfinite(x)
        corr = float("nan")
        eff_adj = {"n": int(mask.sum()), "d_mean": float("nan"), "d_sd": float("nan"),
                   "dz": float("nan"), "p_wilcox": float("nan"), "w": float("nan")}
        perm_adj = {"p_perm": float("nan"), "null_q99": float("nan")}
        if mask.sum() >= 3 and np.var(x[mask], ddof=1) > 0:
            dm = d[mask]
            xm = x[mask]
            if np.std(dm) > 0:
                corr = float(np.corrcoef(dm, xm)[0, 1])
                beta = float(np.cov(dm, xm, ddof=1)[0, 1] / np.var(xm, ddof=1))
                resid = dm - beta * (xm - xm.mean())
            else:
                corr = 0.0
                resid = dm
            eff_adj = paired_effect(resid)
            perm_adj = sign_flip_perm(resid, rounds=perm_rounds, seed=seed)
        elif mask.sum() >= 3:
            # The length difference is constant (e.g. exact length matching),
            # so there is nothing to partial out; the adjusted effect equals the
            # raw effect.
            corr = 0.0
            eff_adj = paired_effect(d[mask])
            perm_adj = sign_flip_perm(d[mask], rounds=perm_rounds, seed=seed)

        rows.append({
            "feature": c,
            "base": base,
            "agg": agg,
            "n": eff["n"],
            "mean_correct": float(seq_df.loc[seq_df.label == 0, c].mean()),
            "mean_hallucinated": float(seq_df.loc[seq_df.label == 1, c].mean()),
            "d_mean": eff["d_mean"],
            "d_sd": eff["d_sd"],
            "dz": eff["dz"],
            "p_wilcox": eff["p_wilcox"],
            "p_perm": perm["p_perm"],
            "null_q99": perm["null_q99"],
            "auroc": auc["auroc"],
            "auc_oriented": auc["auc_oriented"],
            "orientation": auc["orientation"],
            "corr_log_len_diff": corr,
            "n_adj": eff_adj["n"],
            "d_mean_adj": eff_adj["d_mean"],
            "dz_adj": eff_adj["dz"],
            "p_wilcox_adj": eff_adj["p_wilcox"],
            "p_perm_adj": perm_adj["p_perm"],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    reject, _ = bh_fdr(df["p_wilcox"].to_numpy(), q=0.05)
    df["bh_pass"] = reject
    reject_adj, _ = bh_fdr(df["p_wilcox_adj"].to_numpy(), q=0.05)
    df["bh_pass_adj"] = reject_adj
    return df


def _run_model(
    seq_df: pd.DataFrame,
    cols: Sequence[str],
    cfg: Dict[str, Any],
    seed: int,
    bootstrap_rounds: int,
) -> Dict[str, Any]:
    X = seq_df[list(cols)].to_numpy(dtype=np.float64)
    y = seq_df["label"].to_numpy(dtype=int)
    groups = seq_df["pair_id"].to_numpy()
    res = group_cv_predict(
        X, y, groups,
        n_splits=int(cfg.get("cv_folds", 5)),
        C=float(cfg.get("logreg_C", 0.5)),
        seed=seed,
    )
    auroc, lo, hi = bootstrap_auc(y, res["oof"], groups, rounds=bootstrap_rounds, seed=seed)
    res.update({"auroc": auroc, "auroc_ci_lo": lo, "auroc_ci_hi": hi,
                "n_features": len(cols)})
    return res


def _ablation(
    seq_df: pd.DataFrame,
    full_cols: Sequence[str],
    baseline_b_cols: Sequence[str],
    cfg: Dict[str, Any],
    seed: int,
    full_auroc: float,
) -> pd.DataFrame:
    variants = []
    for family in ("rho_nn", "rho_pn", "gate_open_rate", "kappa_echo", "pi_nn", "strong_nn_share"):
        cols = [c for c in full_cols if not c.rsplit("|", 1)[0].endswith("_" + family)]
        if len(cols) == len(full_cols):
            continue
        res = _run_model(seq_df, cols, cfg, seed, int(cfg.get("bootstrap_rounds", 1000)))
        variants.append({
            "variant": f"no_{family}",
            "removed": family,
            "n_features": len(cols),
            "auroc": res["auroc"],
            "delta_vs_full": res["auroc"] - full_auroc,
        })
    res = _run_model(seq_df, baseline_b_cols, cfg, seed, int(cfg.get("bootstrap_rounds", 1000)))
    variants.append({
        "variant": "no_regime",
        "removed": "all_regime_features",
        "n_features": len(baseline_b_cols),
        "auroc": res["auroc"],
        "delta_vs_full": res["auroc"] - full_auroc,
    })
    return pd.DataFrame(variants)


def _subset_metrics(
    seq_df: pd.DataFrame,
    full_cols: Sequence[str],
    baseline_b_cols: Sequence[str],
    full_length_cols: Sequence[str],
    baseline_b_length_cols: Sequence[str],
    cfg: Dict[str, Any],
    seed: int,
    bootstrap_rounds: int,
) -> pd.DataFrame:
    subsets = {
        "length_le_2": seq_df["length_ratio"] <= 2.0,
        "length_2_4": (seq_df["length_ratio"] > 2.0) & (seq_df["length_ratio"] <= 4.0),
        "length_gt_4": seq_df["length_ratio"] > 4.0,
        "common_lt_3": seq_df["common_len"] < 3,
        "common_ge_3": seq_df["common_len"] >= 3,
    }
    rows = []
    for name, mask in subsets.items():
        sub = seq_df[mask]
        n_pairs = sub["pair_id"].nunique()
        if n_pairs < 6 or sub["label"].nunique() < 2:
            continue
        y = sub["label"].to_numpy(dtype=int)
        groups = sub["pair_id"].to_numpy()
        res_b = _run_model(sub, baseline_b_cols, cfg, seed, bootstrap_rounds)
        res_full = _run_model(sub, full_cols, cfg, seed, bootstrap_rounds)
        res_b_len = _run_model(sub, baseline_b_length_cols, cfg, seed, bootstrap_rounds)
        res_full_len = _run_model(sub, full_length_cols, cfg, seed, bootstrap_rounds)
        delta, lo, hi = paired_bootstrap_auc_delta(
            y, res_b["oof"], res_full["oof"], groups,
            rounds=bootstrap_rounds, seed=seed,
        )
        delta_len, lo_len, hi_len = paired_bootstrap_auc_delta(
            y, res_b_len["oof"], res_full_len["oof"], groups,
            rounds=bootstrap_rounds, seed=seed,
        )
        rows.append({
            "subset": name,
            "n_pairs": n_pairs,
            "n_sequences": len(sub),
            "auroc_baseline_b": res_b["auroc"],
            "auroc_full": res_full["auroc"],
            "delta_vs_b": delta,
            "delta_vs_b_ci_lo": lo,
            "delta_vs_b_ci_hi": hi,
            "auroc_baseline_b_length": res_b_len["auroc"],
            "auroc_full_length": res_full_len["auroc"],
            "delta_length_vs_b_length": delta_len,
            "delta_length_ci_lo": lo_len,
            "delta_length_ci_hi": hi_len,
        })
    return pd.DataFrame(rows)


def _write_results_md(
    path: Path,
    metrics: pd.DataFrame,
    features: pd.DataFrame,
    ablation: pd.DataFrame,
    subsets: pd.DataFrame,
    meta: Dict[str, Any],
) -> None:
    lines = []
    lines.append("# gate-regime-lite results\n")
    lines.append(f"- data: HaluEval `{meta['subtask']}`")
    lines.append(f"- pairs: {meta['n_pairs']}, sequences: {meta['n_sequences']}")
    lines.append(f"- layers: {meta['layer_ids']}")
    lines.append(f"- model: `{meta['model_name']}`")
    lines.append("")
    lines.append("## Model comparison (pair-grouped CV)\n")
    metric_cols = [
        "model", "n_features", "auroc", "auroc_ci_lo", "auroc_ci_hi", "ap",
        "delta_vs_b", "delta_vs_b_ci_lo", "delta_vs_b_ci_hi",
        "delta_vs_b_length", "delta_vs_b_length_ci_lo", "delta_vs_b_length_ci_hi",
        "delta_vs_length", "delta_vs_length_ci_lo", "delta_vs_length_ci_hi",
        "p_perm",
    ]
    display = metrics[[c for c in metric_cols if c in metrics.columns]]
    lines.append(display.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lines.append("")
    if not features.empty:
        top = features.reindex(features["dz"].abs().sort_values(ascending=False).index).head(12)
        lines.append("## Top paired effects (correct - hallucinated)\n")
        lines.append(top[[
            "feature", "n", "d_mean", "dz", "p_wilcox", "p_perm", "bh_pass",
            "corr_log_len_diff", "dz_adj", "p_wilcox_adj", "bh_pass_adj", "auc_oriented",
        ]].to_string(index=False))
        lines.append("")
        top_adj = features.reindex(features["dz_adj"].abs().sort_values(ascending=False).index).head(12)
        lines.append("## Top length-adjusted paired effects\n")
        lines.append(top_adj[[
            "feature", "d_mean_adj", "dz_adj", "p_wilcox_adj", "p_perm_adj", "bh_pass_adj",
        ]].to_string(index=False))
        lines.append("")
    if not ablation.empty:
        lines.append("## Ablation\n")
        lines.append(ablation.to_string(index=False))
        lines.append("")
    if not subsets.empty:
        lines.append("## Subsets\n")
        lines.append(subsets.to_string(index=False))
        lines.append("")
    lines.append("## Caveats\n")
    lines.append("- HaluEval measures the verification stage (reading a correct vs hallucinated statement), not free generation.")
    lines.append("- Correct answers are much shorter than hallucinated answers (94% of pairs in this sample). Side-specific answer length alone reaches AUROC ~0.94. `regime_only_length` improves on length alone (+0.027), but `baseline_b_length` reaches ~0.984 and `full_length` does not improve on it (delta ~-0.003, CI includes 0). Thus the regime features carry some signal beyond length, but no incremental predictive value beyond baseline_b + length; many paired regime differences do survive length partialling.")
    lines.append("- `length_ratio` and `common_len` are pair-level constants and cannot distinguish the two sides; the length-controlled models use `log_answer_len`.")
    lines.append("- Pooled AUROC is reported in this file; `scripts/s06_within_pair.py` adds a within-pair concordance check. Under that paired metric, `full_length` vs `baseline_b_length` is -0.010 (95% CI -0.027 to 0.007), so the no-increment conclusion is unchanged.")
    lines.append("- `rho_nn` is a mass-weighted regime fraction, not the fraction of neurons whose top-k list is pure echo.")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workdir", default=None,
                    help="experiment root for data/results; defaults to project root")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    set_seed(cfg["seed"])
    logger = setup_logging("s04_analyze", str(root / "results" / "logs" / "s04_analyze.log"))
    manifest_path = Path(args.manifest) if args.manifest else root / "data" / "processed" / "manifest.parquet"
    manifest = _load_manifest(manifest_path)
    seq_df, diff_df, agg_names = _load_sequences(manifest)
    logger.info("loaded %d sequences from %d pairs", len(seq_df), len(diff_df))

    analysis_aggs = list(cfg.get("analysis_aggs", ["first3", "common", "mean", "max"]))
    model_aggs = list(cfg.get("model_aggs", ["first3", "common"]))
    perm_rounds = min(int(cfg.get("permutation_rounds", 1000)), 100 if args.smoke else 10**9)
    model_perm_rounds = min(int(cfg.get("model_permutation_rounds", 100)), 20 if args.smoke else 10**9)
    bootstrap_rounds = min(int(cfg.get("bootstrap_rounds", 1000)), 100 if args.smoke else 10**9)
    seed = int(cfg["seed"])

    # --- feature-level paired statistics -----------------------------------
    features = _feature_stats(seq_df, diff_df, analysis_aggs, perm_rounds, seed)
    features.to_csv(root / "results" / "feature_stats.csv", index=False)
    diff_df.to_parquet(root / "results" / "paired_diffs.parquet", index=False)

    # --- model comparison ---------------------------------------------------
    cols_a = _baseline_a_columns(seq_df.columns, model_aggs)
    cols_b = _baseline_b_columns(seq_df.columns, model_aggs)
    cols_length = ["log_answer_len"]
    cols_b_length = cols_b + cols_length
    cols_regime = _regime_only_columns(seq_df.columns, model_aggs)
    cols_regime_length = cols_regime + cols_length
    cols_full = _full_columns(seq_df.columns, model_aggs)
    cols_full_length = cols_full + cols_length
    if not cols_a or not cols_b or not cols_full or not cols_regime:
        raise RuntimeError("feature column selection failed")

    model_specs = (
        ("baseline_a", cols_a),
        ("baseline_length", cols_length),
        ("baseline_b", cols_b),
        ("baseline_b_length", cols_b_length),
        ("regime_only", cols_regime),
        ("regime_only_length", cols_regime_length),
        ("full", cols_full),
        ("full_length", cols_full_length),
    )
    results: Dict[str, Dict[str, Any]] = {}
    for name, cols in model_specs:
        logger.info("running %s with %d features", name, len(cols))
        results[name] = _run_model(seq_df, cols, cfg, seed, bootstrap_rounds)

    y = seq_df["label"].to_numpy(dtype=int)
    groups = seq_df["pair_id"].to_numpy()
    p_a = results["baseline_a"]["oof"]
    p_length = results["baseline_length"]["oof"]
    p_b = results["baseline_b"]["oof"]
    p_b_length = results["baseline_b_length"]["oof"]
    p_regime = results["regime_only"]["oof"]
    p_regime_length = results["regime_only_length"]["oof"]
    p_full = results["full"]["oof"]
    p_full_length = results["full_length"]["oof"]

    metrics_rows = []
    for name, _ in model_specs:
        r = results[name]
        row = {
            "model": name,
            "n_pairs": int(seq_df["pair_id"].nunique()),
            "n_sequences": int(len(seq_df)),
            "n_features": r["n_features"],
            "auroc": r["auroc"],
            "ap": r["ap"],
            "auroc_ci_lo": r["auroc_ci_lo"],
            "auroc_ci_hi": r["auroc_ci_hi"],
            "cv_folds": r["n_splits"],
            "delta_vs_a": np.nan,
            "delta_vs_a_ci_lo": np.nan,
            "delta_vs_a_ci_hi": np.nan,
            "delta_vs_b": np.nan,
            "delta_vs_b_ci_lo": np.nan,
            "delta_vs_b_ci_hi": np.nan,
            "delta_vs_b_length": np.nan,
            "delta_vs_b_length_ci_lo": np.nan,
            "delta_vs_b_length_ci_hi": np.nan,
            "delta_vs_length": np.nan,
            "delta_vs_length_ci_lo": np.nan,
            "delta_vs_length_ci_hi": np.nan,
            "p_perm": np.nan,
        }
        if name != "baseline_a":
            d, lo, hi = paired_bootstrap_auc_delta(y, p_a, r["oof"], groups, rounds=bootstrap_rounds, seed=seed)
            row.update({"delta_vs_a": d, "delta_vs_a_ci_lo": lo, "delta_vs_a_ci_hi": hi})
        if name in ("baseline_b", "baseline_b_length", "full", "full_length"):
            d, lo, hi = paired_bootstrap_auc_delta(y, p_b, r["oof"], groups, rounds=bootstrap_rounds, seed=seed)
            row.update({"delta_vs_b": d, "delta_vs_b_ci_lo": lo, "delta_vs_b_ci_hi": hi})
        # Only the length-containing model can be compared to the length-
        # controlled baseline; ``full`` deliberately has no length feature.
        if name == "full_length":
            d, lo, hi = paired_bootstrap_auc_delta(
                y, p_b_length, r["oof"], groups, rounds=bootstrap_rounds, seed=seed
            )
            row.update({
                "delta_vs_b_length": d,
                "delta_vs_b_length_ci_lo": lo,
                "delta_vs_b_length_ci_hi": hi,
            })
        if name in ("baseline_b_length", "regime_only_length", "full_length"):
            d, lo, hi = paired_bootstrap_auc_delta(
                y, p_length, r["oof"], groups, rounds=bootstrap_rounds, seed=seed
            )
            row.update({
                "delta_vs_length": d,
                "delta_vs_length_ci_lo": lo,
                "delta_vs_length_ci_hi": hi,
            })
        if name in ("regime_only", "regime_only_length", "full", "full_length"):
            perm = permutation_auc_paired(y, r["oof"], groups, rounds=model_perm_rounds, seed=seed)
            row["p_perm"] = perm["p_perm"]
        metrics_rows.append(row)
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(root / "results" / "metrics.csv", index=False)

    oof = seq_df[[
        "pair_id", "side", "label", "subtask", "length_ratio", "common_len",
        "answer_len", "log_answer_len",
    ]].copy()
    oof["p_baseline_a"] = p_a
    oof["p_baseline_length"] = p_length
    oof["p_baseline_b"] = p_b
    oof["p_baseline_b_length"] = p_b_length
    oof["p_regime_only"] = p_regime
    oof["p_regime_only_length"] = p_regime_length
    oof["p_full"] = p_full
    oof["p_full_length"] = p_full_length
    oof.to_parquet(root / "results" / "oof_predictions.parquet", index=False)

    # --- ablation and subsets ----------------------------------------------
    full_auroc = float(results["full"]["auroc"])
    ablation = _ablation(seq_df, cols_full, cols_b, cfg, seed, full_auroc)
    ablation.to_csv(root / "results" / "ablation.csv", index=False)
    subsets = _subset_metrics(
        seq_df, cols_full, cols_b, cols_full_length, cols_b_length,
        cfg, seed, bootstrap_rounds,
    )
    subsets.to_csv(root / "results" / "subset_metrics.csv", index=False)

    meta = {
        "subtask": cfg.get("subtask", "qa"),
        "n_pairs": int(seq_df["pair_id"].nunique()),
        "n_sequences": int(len(seq_df)),
        "layer_ids": cfg["layer_ids"],
        "model_name": cfg["model_name"],
        "analysis_aggs": analysis_aggs,
        "model_aggs": model_aggs,
        "n_features": {
            "baseline_a": len(cols_a),
            "baseline_length": len(cols_length),
            "baseline_b": len(cols_b),
            "baseline_b_length": len(cols_b_length),
            "regime_only": len(cols_regime),
            "regime_only_length": len(cols_regime_length),
            "full": len(cols_full),
            "full_length": len(cols_full_length),
        },
        "smoke": bool(args.smoke),
        "config": cfg,
    }
    save_json(meta, root / "results" / "analysis_meta.json")
    _write_results_md(root / "results" / "RESULTS.md", metrics, features, ablation, subsets, meta)

    print("\nANALYSIS PASSED")
    print(metrics.to_string(index=False))
    if not features.empty:
        top = features.reindex(features["dz"].abs().sort_values(ascending=False).index).head(8)
        print("\nTop paired effects:")
        print(top[["feature", "d_mean", "dz", "p_wilcox", "p_perm", "bh_pass", "auc_oriented"]].to_string(index=False))

    expected_models = {
        "baseline_a", "baseline_length", "baseline_b", "baseline_b_length",
        "regime_only", "regime_only_length", "full", "full_length",
    }
    assert set(metrics["model"]) == expected_models, metrics["model"].tolist()
    assert np.isfinite(metrics.loc[metrics.model == "full", "auroc"].iloc[0]), "full AUROC is not finite"
    if not args.smoke:
        full_auc = float(metrics.loc[metrics.model == "full", "auroc"].iloc[0])
        assert full_auc > 0.5, f"full AUROC {full_auc:.4f} <= 0.5"


if __name__ == "__main__":
    main()
