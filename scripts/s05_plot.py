#!/usr/bin/env python
"""Make the lightweight result figures from the analysis CSVs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root  # noqa: E402


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _plot_metrics(metrics: pd.DataFrame, out: Path) -> None:
    order = [
        m for m in (
            "baseline_a", "baseline_length", "baseline_b", "baseline_b_length",
            "regime_only", "regime_only_length", "full", "full_length",
        ) if m in set(metrics.model)
    ]
    df = metrics.set_index("model").loc[order].reset_index()
    x = np.arange(len(df))
    y = df["auroc"].to_numpy(dtype=float)
    lo = df["auroc_ci_lo"].to_numpy(dtype=float)
    hi = df["auroc_ci_hi"].to_numpy(dtype=float)
    yerr = np.vstack([np.maximum(0.0, y - lo), np.maximum(0.0, hi - y)])

    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    colors = [
        "#9aa5b1", "#c2a36b", "#6b8cae", "#8aa9c9",
        "#b24c3d", "#d08b7e", "#2f6f4e", "#7a4e9e",
    ]
    ax.bar(x, y, color=colors[: len(df)], width=0.62)
    ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor="black", capsize=4, lw=1.2)
    ax.axhline(0.5, color="black", ls="--", lw=1, label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Pair-grouped CV AUROC")
    ax.set_title("Correct vs hallucinated answer classification")
    for i, (v, n) in enumerate(zip(y, df["n_features"])):
        ax.text(i, v + 0.045, f"{v:.3f}\n({int(n)} feats)", ha="center", va="bottom", fontsize=8)
    ax.legend(loc="lower right")
    _save(fig, out)


def _plot_top_features(
    features: pd.DataFrame,
    out: Path,
    n: int = 15,
    value_col: str = "dz",
    pass_col: str = "bh_pass",
    title: str = "Largest paired regime effects",
) -> None:
    df = features.copy()
    df["_abs_value"] = df[value_col].abs()
    df = df.sort_values("_abs_value", ascending=False).head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 0.35 * len(df) + 1.5))
    colors = ["#2f6f4e" if b else "#b0b7c3" for b in df[pass_col].fillna(False)]
    ax.barh(np.arange(len(df)), df[value_col], color=colors)
    ax.axvline(0.0, color="black", lw=1)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["feature"], fontsize=8)
    ax.set_xlabel(f"Paired effect size {value_col} (correct - hallucinated)")
    ax.set_title(title)
    _save(fig, out)


def _layer_series(features: pd.DataFrame, feature: str, agg: str) -> pd.DataFrame:
    pattern = re.compile(rf"^L(\d+)_{re.escape(feature)}\|{re.escape(agg)}$")
    rows = []
    for row in features.itertuples(index=False):
        m = pattern.match(str(row.feature))
        if not m:
            continue
        rows.append({
            "layer": int(m.group(1)),
            "mean_correct": float(row.mean_correct),
            "mean_hallucinated": float(row.mean_hallucinated),
            "dz": float(row.dz),
        })
    return pd.DataFrame(rows).sort_values("layer")


def _plot_layer_trends(features: pd.DataFrame, agg: str, out: Path) -> None:
    wanted = ["rho_nn", "rho_pn", "gate_open_rate", "kappa_echo"]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6), sharex=True)
    axes = axes.reshape(-1)
    for ax, feature in zip(axes, wanted):
        df = _layer_series(features, feature, agg)
        if df.empty:
            ax.set_visible(False)
            continue
        ax.plot(df["layer"], df["mean_correct"], marker="o", label="correct", color="#2f6f4e")
        ax.plot(df["layer"], df["mean_hallucinated"], marker="s", label="hallucinated", color="#b24c3d")
        ax.set_title(feature)
        ax.set_xlabel("layer")
        ax.set_ylabel(f"mean {feature}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"Layer trends ({agg} aggregation)", y=1.02)
    _save(fig, out)


def _plot_ablation(ablation: pd.DataFrame, out: Path) -> None:
    if ablation.empty:
        return
    df = ablation.sort_values("delta_vs_full")
    fig, ax = plt.subplots(figsize=(8.0, 0.38 * len(df) + 1.5))
    ax.barh(np.arange(len(df)), df["delta_vs_full"], color="#6b8cae")
    ax.axvline(0.0, color="black", lw=1)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["variant"], fontsize=8)
    ax.set_xlabel("AUROC change vs full model")
    ax.set_title("Ablation (full model, no length control)")
    _save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workdir", default=None,
                    help="experiment root for data/results; defaults to project root")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(res / "metrics.csv")
    features = pd.read_csv(res / "feature_stats.csv")
    ablation_path = res / "ablation.csv"
    ablation = pd.read_csv(ablation_path) if ablation_path.exists() else pd.DataFrame()

    _plot_metrics(metrics, fig_dir / "fig_metrics.png")
    _plot_top_features(features, fig_dir / "fig_top_features.png")
    if "dz_adj" in features.columns:
        _plot_top_features(
            features,
            fig_dir / "fig_top_features_length_adjusted.png",
            value_col="dz_adj",
            pass_col="bh_pass_adj",
            title="Largest length-adjusted paired regime effects",
        )
    agg = str(cfg.get("primary_agg", "common"))
    _plot_layer_trends(features, agg, fig_dir / "fig_layer_trends.png")
    if not ablation.empty:
        _plot_ablation(ablation, fig_dir / "fig_ablation.png")

    manifest = {
        "smoke": bool(args.smoke),
        "primary_agg": agg,
        "figures": sorted(p.name for p in fig_dir.glob("*.png")),
        "n_pairs": int(metrics["n_pairs"].iloc[0]),
    }
    (fig_dir / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nPLOTS PASSED")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
