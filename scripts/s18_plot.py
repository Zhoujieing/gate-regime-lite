#!/usr/bin/env python
"""Plot regime monitor diagnostics from s18 results."""
from __future__ import annotations
import sys, argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REGIME_COLOR = {"pp": "#2ecc71", "pn": "#3498db", "np": "#e74c3c", "nn": "#9b59b6"}
REGIME_NAME = {0: "pp", 1: "pn", 2: "np", 3: "nn"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="experiments/regime_monitor/results/monitor_results.csv")
    ap.add_argument("--outdir", default="experiments/regime_monitor/results/fig")
    ap.add_argument("--n-show", type=int, default=6)
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    n = len(df)
    pairs = df["pair_id"].unique()

    # ── 1. Distribution of np_self_loop ────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, label in zip(axes, ["correct", "halluc"]):
        sub = df[df["answer_type"] == label]
        vals = sub["np_self_loop"].values
        ax.hist(vals, bins=20, color="#3498db" if label == "correct" else "#e74c3c",
                alpha=0.7, edgecolor="white")
        ax.set_xlabel("P(np→np) at Layer 20")
        ax.set_ylabel("Count")
        ax.set_title(f"{label.capitalize()} (n={len(sub)}, mean={vals.mean():.3f})")
        ax.axvline(x=0.20, color="gray", ls="--", lw=1, label="threshold=0.20")
        ax.legend()
    plt.tight_layout()
    fig.savefig(f"{args.outdir}/fig_np_distribution.png", dpi=150)
    plt.close(fig)
    print(f"[1] np distribution → {args.outdir}/fig_np_distribution.png")

    # ── 2. Regime trajectory heatmaps (sample pairs) ───────────
    fig, axes = plt.subplots(2, args.n_show, figsize=(args.n_show * 2.2, 4.5))
    if args.n_show == 1:
        axes = axes.reshape(2, 1)
    for pi, pid in enumerate(pairs[:args.n_show]):
        sub = df[df["pair_id"] == pid].sort_values("answer_type")
        for ri, ans_type in enumerate(["correct", "halluc"]):
            row = sub[sub["answer_type"] == ans_type]
            if row.empty:
                continue
            dom_raw = row["dom_regime_sample"].iloc[0]
            if isinstance(dom_raw, str):
                dom = [int(x.strip()) for x in dom_raw.strip("[]").split(",")]
            else:
                dom = dom_raw.tolist()
            n_tok = len(dom)
            rgb = np.array([__import__('matplotlib.colors').colors.to_rgb(
                REGIME_COLOR[REGIME_NAME.get(d, "np")]) for d in dom], dtype=float)
            rgb = np.expand_dims(rgb, axis=0)  # (1, n_tok, 3)
            axes[ri, pi].imshow(rgb, aspect="auto", interpolation="nearest")
            axes[ri, pi].set_xticks([])
            axes[ri, pi].set_yticks([])
            if pi == 0:
                axes[ri, pi].set_ylabel(["Correct", "Halluc"][ri], fontsize=9)
    # Add legend
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=REGIME_COLOR[k], label=k) for k in ["pp","pn","np","nn"]]
    fig.legend(legend_elems, ["pp","pn","np","nn"], loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, 0.02), fontsize=9)
    fig.suptitle(f"Regime Trajectories (Layer 20) — Sample {args.n_show} Pairs", fontsize=11)
    plt.tight_layout()
    fig.savefig(f"{args.outdir}/fig_trajectory_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[2] trajectory heatmap → {args.outdir}/fig_trajectory_heatmap.png")

    # ── 3. Warning count by answer type ────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    for label in ["correct", "halluc"]:
        sub = df[df["answer_type"] == label]
        ax.hist(sub["warning_count"].values, bins=15, alpha=0.6,
                label=f"{label.capitalize()} (mean={sub['warning_count'].mean():.1f})",
                color="#3498db" if label=="correct" else "#e74c3c")
    ax.set_xlabel("Warning count (sequences with P(np→np)>0.20)")
    ax.set_ylabel("Count")
    ax.set_title("Warning Distribution by Answer Type")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{args.outdir}/fig_warning_count.png", dpi=150)
    plt.close(fig)
    print(f"[3] warning count → {args.outdir}/fig_warning_count.png")

    # ── 4. Summary bar chart ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    metrics = ["np self-loop\n(prob)", "regime stuck\n(%)", "warnings\n(per seq)"]
    correct_vals = [
        df[df["answer_type"]=="correct"]["np_self_loop"].mean(),
        df[df["answer_type"]=="correct"]["regime_stuck_ratio"].mean()*100,
        df[df["answer_type"]=="correct"]["warning_count"].mean(),
    ]
    halluc_vals = [
        df[df["answer_type"]=="halluc"]["np_self_loop"].mean(),
        df[df["answer_type"]=="halluc"]["regime_stuck_ratio"].mean()*100,
        df[df["answer_type"]=="halluc"]["warning_count"].mean(),
    ]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w/2, correct_vals, w, label="Correct", color="#3498db")
    ax.bar(x + w/2, halluc_vals, w, label="Hallucinated", color="#e74c3c")
    ax.set_ylabel("Value")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_title("Regime Monitor: Correct vs Hallucinated (Mean)")
    plt.tight_layout()
    fig.savefig(f"{args.outdir}/fig_summary_bars.png", dpi=150)
    plt.close(fig)
    print(f"[4] summary bars → {args.outdir}/fig_summary_bars.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
