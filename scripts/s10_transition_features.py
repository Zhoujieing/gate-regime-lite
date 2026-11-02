#!/usr/bin/env python
"""Step 1: regime *transition / rate-of-change* features from existing npz.

Static aggregates (first3/common/mean/max) collapse the per-token regime state
to one number, which s08 showed loses the token structure.  This script
derives *dynamic* regime features directly from the saved token arrays (no
GPU re-collection):

- L1 change  : |rho_t - rho_{t-1}| summed across regime stats (per layer)
- signed      : (rho_t - rho_{t-1})
- open-rate delta : gate_open_rate_t - gate_open_rate_{t-1}
- regime switch count : fraction of tokens where the dominant regime (argmax
  over the 4 rho classes) differs from the previous token
- abs_mass ratio : abs_mass_t / abs_mass_{t-1} (activation surge)

These are aggregated to answer level with the same first3/common/mean/max
convention and compared against the existing static regime_only model.

Usage:
    python scripts/s10_transition_features.py --workdir experiments/length_matched
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from grm.config import load_cfg, work_root
from grm.evaluate import group_cv_predict
from grm.stats import bootstrap_auc
import s04_analyze

REGIME_FAMILIES = [f for f in s04_analyze.REGIME_FAMILIES if f != "abs_mass"]


def _transition_block(tok_arrays, layers, fams):
    """Return a dict of transition features (answer-level aggregated)."""
    out = {}
    n_tokens = tok_arrays[f"L16_rho_pp"].shape[0]
    # Build the dense token matrix (n_tokens, n_layers, len(fams))
    F = np.stack([tok_arrays[f"L{lid}_{f}"] for lid in layers for f in fams], axis=1)
    F = F.reshape(n_tokens, len(layers), len(fams))  # (T, L, F)

    # L1 change between adjacent tokens (mean over features)
    if n_tokens >= 2:
        diff = np.abs(F[1:] - F[:-1])  # (T-1, L, F)
        # answer-level: mean and max of the per-layer L1 change
        mean_l1 = diff.mean(axis=(0, 2))  # (L,)
        max_l1  = diff.max(axis=(0, 2))   # (L,)
        # regime switch: argmax regime class changes between tokens
        rho_idx = [fams.index(f) for f in fams if f in ("rho_pp", "rho_pn", "rho_np", "rho_nn")]
        rho = F[:, :, rho_idx]            # (T, L, 4)
        dom = rho.argmax(axis=2)          # (T, L)
        switch = (dom[1:] != dom[:-1]).astype(np.float64)  # (T-1, L)
        switch_rate = switch.mean(axis=0) # (L,)
        # open-rate delta
        og_idx = [fams.index(f) for f in fams if f == "gate_open_rate"]
        if og_idx:
            gate = F[:, :, og_idx[0]]
            gate_delta = np.abs(gate[1:] - gate[:-1]).mean(axis=0)
        else:
            gate_delta = np.zeros(len(layers))
    else:
        mean_l1 = max_l1 = switch_rate = gate_delta = np.zeros(len(layers))

    for lid in layers:
        i = layers.index(lid)
        out[f"L{lid}_l1_change_mean"] = mean_l1[i]
        out[f"L{lid}_l1_change_max"]  = max_l1[i]
        out[f"L{lid}_switch_rate"]    = switch_rate[i]
        out[f"L{lid}_gate_delta"]     = gate_delta[i]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    layers = [int(x) for x in cfg.get("layer_ids", [16, 18, 20, 22, 24, 26, 28, 30])]
    manifest = s04_analyze._load_manifest(root / "data" / "processed" / "manifest.parquet")

    # Build two sequence-level tables: static regime_only (existing) vs transition
    y_rows, g_rows, trans_rows = [], [], []
    for row in manifest.itertuples(index=False):
        with np.load(Path(row.path)) as z:
            for side, lab in (("correct", 0), ("hallucinated", 1)):
                tok = {}
                for lid in layers:
                    for f in REGIME_FAMILIES:
                        key = f"{side}__tok__L{lid}_{f}"
                        if key in z:
                            tok[f"L{lid}_{f}"] = np.asarray(z[key], dtype=np.float64)
                trans = _transition_block(tok, layers, REGIME_FAMILIES)
                trans_rows.append({k: float(v) for k, v in trans.items()})
                y_rows.append(lab); g_rows.append(str(row.pair_id))
    trans_df = pd.DataFrame(trans_rows)
    y = np.asarray(y_rows, dtype=int)
    groups = np.asarray(g_rows)

    # Existing static regime_only model as baseline (s04 alignment: correct then
    # hallucinated per pair, same order as y_rows above).
    seq_df, _, _ = s04_analyze._load_sequences(manifest)
    aggs = list(cfg.get("model_aggs", ["first3", "common"]))
    static_cols = s04_analyze._regime_only_columns(seq_df.columns, aggs)
    X_static = seq_df[static_cols].to_numpy(float)
    X_trans = trans_df.to_numpy(float)
    assert len(X_static) == len(y), f"alignment mismatch: {len(X_static)} vs {len(y)}"

    n_splits = min(int(cfg.get("cv_folds", 5)), max(2, int(seq_df["pair_id"].nunique())))
    C = float(cfg.get("logreg_C", 0.5))

    results = {}
    for name, X in [("static_regime_only", X_static),
                    ("transition_features", X_trans)]:
        res = group_cv_predict(X, y, groups, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(y, res["oof"], groups, rounds=args.rounds, seed=args.seed)
        results[name] = {"pooled_auroc": au, "ci_lo": lo, "ci_hi": hi}
        print(f"  {name:24s} pooled_auroc={au:.4f}  CI=[{lo:.4f},{hi:.4f}]  n_feat={X.shape[1]}")

    # Reference from s04
    ref = pd.read_csv(root / "results" / "metrics.csv").set_index("model")
    for m in ("regime_only", "baseline_b"):
        if m in ref.index:
            print(f"  {m:24s} pooled_auroc={ref.loc[m, 'auroc']:.4f}  (existing)")

    out = pd.DataFrame(results).T
    out.to_csv(root / "results" / "transition_features.csv")
    print(f"\nwrote {root / 'results' / 'transition_features.csv'}")


if __name__ == "__main__":
    main()
