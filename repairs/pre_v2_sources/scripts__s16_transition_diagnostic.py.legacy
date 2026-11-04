#!/usr/bin/env python
"""Step 1 diagnostic: regime transition matrix analysis.

From existing token-level regime data, extract per-token regime states and build
transition matrices. Compare transition patterns between correct and hallucinated
answers to establish "anomaly type → hallucination cause" mapping.

Key idea: instead of static regime values, look at DYNAMIC patterns - how the
regime state transitions from token to token. Hallucinated answers may have
different transition patterns (e.g., more frequent switches, or stuck in certain
regimes).

Usage:
    python scripts/s16_transition_diagnostic.py --workdir experiments/length_matched
"""
from __future__ import annotations
import argparse, sys, logging
from pathlib import Path
import numpy as np, pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
import s04_analyze

# Regime indices: pp=0, pn=1, np=2, nn=3
REGIME_IDX = {"rho_pp": 0, "rho_pn": 1, "rho_np": 2, "rho_nn": 3}
FAMS_RHO = ["rho_pp", "rho_pn", "rho_np", "rho_nn"]


def _dominant_regime(rho_values):
    """Return index of dominant regime (argmax over 4 rho values)."""
    return np.argmax(rho_values)


def _build_transition_matrix(seq):
    """Build 4x4 transition matrix from a sequence of dominant regime indices."""
    n = len(seq)
    if n < 2:
        return np.zeros((4, 4))
    mat = np.zeros((4, 4))
    for i in range(n - 1):
        src = seq[i]
        dst = seq[i + 1]
        if 0 <= src < 4 and 0 <= dst < 4:
            mat[src, dst] += 1
    # Row-normalize
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return mat / row_sums


def _kl_divergence(P, Q):
    """KL divergence D(P || Q)."""
    mask = (P > 0) & (Q > 0)
    return float(np.sum(P[mask] * np.log(P[mask] / Q[mask])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/length_matched")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("s16_diag")
    logging.basicConfig(level=logging.INFO)
    logger.info("loading data from %s", root)

    manifest = s04_analyze._load_manifest(root / "data" / "processed" / "manifest.parquet")
    layers = [int(x) for x in cfg.get("layer_ids", [16, 18, 20, 22, 24, 26, 28, 30])]

    # Collect per-pair transition data
    all_trans = []  # list of dicts per (pair_id, side)
    for row in manifest.itertuples(index=False):
        with np.load(Path(row.path)) as z:
            for side in ("correct", "hallucinated"):
                # Extract rho features for each layer
                rho_seqs = {}
                for lid in layers:
                    rho_vals = np.stack([
                        np.asarray(z[f"{side}__tok__L{lid}_{f}"], dtype=np.float64)
                        for f in FAMS_RHO
                    ], axis=1)  # (n_tokens, 4)
                    if rho_vals.shape[0] == 0:
                        continue
                    # Dominant regime per token
                    dom = np.argmax(rho_vals, axis=1).astype(int)
                    # Transition matrix
                    trans_mat = _build_transition_matrix(dom)
                    rho_seqs[lid] = {"dom": dom, "trans": trans_mat, "n_tokens": len(dom)}

                all_trans.append({
                    "pair_id": str(row.pair_id),
                    "side": side,
                    "rho_seqs": rho_seqs,
                })

    print(f"Loaded {len(all_trans)} sequences from {root.name}")

    # Aggregate transition matrices by (side, layer)
    layer_trans = {}
    for lid in layers:
        layer_trans[lid] = {"correct": [], "hallucinated": []}

    for rec in all_trans:
        for lid, data in rec["rho_seqs"].items():
            layer_trans[lid][rec["side"]].append(data["trans"])

    # Compute average transition matrices
    print("\n=== Average Transition Matrices (Correct vs Hallucinated) ===")
    diffs = []
    for lid in layers:
        c_mat = np.mean(layer_trans[lid]["correct"], axis=0)
        h_mat = np.mean(layer_trans[lid]["hallucinated"], axis=0)
        kl = _kl_divergence(c_mat, h_mat)
        diffs.append({"layer": lid, "kl": kl, "c_mat": c_mat, "h_mat": h_mat})
        print(f"\nLayer {lid} (n_correct={len(layer_trans[lid]['correct'])}, "
              f"n_halluc={len(layer_trans[lid]['hallucinated'])}):")
        print(f"  KL(correct||halluc) = {kl:.4f}")
        print(f"  Correct trans:\n{c_mat.round(3)}")
        print(f"  Halluc trans:\n{h_mat.round(3)}")

    # Find most diagnostic transitions
    print("\n=== Most Diagnostic Transitions (by KL divergence) ===")
    sorted_diffs = sorted(diffs, key=lambda x: x["kl"], reverse=True)
    for d in sorted_diffs[:3]:
        lid = d["layer"]
        diff_mat = d["h_mat"] - d["c_mat"]
        # Find largest positive differences (transitions more common in hallucinated)
        idx = np.unravel_index(np.argmax(diff_mat), diff_mat.shape)
        print(f"\nLayer {lid}: most diagnostic transition "
              f"{idx[0]}→{idx[1]} (diff={diff_mat[idx]:.3f})")
        print(f"  Correct P({idx[0]}→{idx[1]}): {d['c_mat'][idx]:.3f}")
        print(f"  Halluc  P({idx[0]}→{idx[1]}): {d['h_mat'][idx]:.3f}")

    # Save results
    results = []
    for d in diffs:
        results.append({
            "layer": d["layer"],
            "kl_divergence": d["kl"],
            "most_diagnostic_transition": str(
                np.unravel_index(np.argmax(d["h_mat"] - d["c_mat"]), d["h_mat"].shape)
            ),
        })
    pd.DataFrame(results).to_csv(res / "transition_diagnostic.csv", index=False)
    print(f"\nSaved to {res / 'transition_diagnostic.csv'}")


if __name__ == "__main__":
    main()
