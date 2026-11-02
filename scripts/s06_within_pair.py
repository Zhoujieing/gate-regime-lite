#!/usr/bin/env python
"""Within-pair robustness check for the saved OOF predictions.

Pooled AUROC also compares a positive from one pair with a negative from a
different pair.  In a paired design the cleaner question is: within the same
pair, does the model score the hallucinated answer above the correct one?
This script reports that concordance (ties count 0.5) and a paired bootstrap
for the key model comparisons.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import work_root  # noqa: E402


def _within_pair_table(oof: pd.DataFrame) -> pd.DataFrame:
    piv = oof.pivot(index="pair_id", columns="side")
    rows = []
    for col in sorted(c for c in oof.columns if c.startswith("p_")):
        correct = piv[(col, "correct")].to_numpy(dtype=float)
        halluc = piv[(col, "hallucinated")].to_numpy(dtype=float)
        wins = halluc > correct
        ties = halluc == correct
        concordance = float(wins.mean())
        tie_rate = float(ties.mean())
        rows.append({
            "model": col[2:],
            "n_pairs": int(len(correct)),
            "concordance": concordance,
            "tie_rate": tie_rate,
            "within_pair_auc": concordance + 0.5 * tie_rate,
        })
    return pd.DataFrame(rows)


def _bootstrap_delta(
    oof: pd.DataFrame,
    model_a: str,
    model_b: str,
    rounds: int,
    seed: int,
) -> Tuple[float, float, float]:
    piv = oof.pivot(index="pair_id", columns="side")
    ca = piv[(f"p_{model_a}", "correct")].to_numpy(dtype=float)
    ha = piv[(f"p_{model_a}", "hallucinated")].to_numpy(dtype=float)
    cb = piv[(f"p_{model_b}", "correct")].to_numpy(dtype=float)
    hb = piv[(f"p_{model_b}", "hallucinated")].to_numpy(dtype=float)
    per_pair_a = (ha > ca).astype(float) + 0.5 * (ha == ca).astype(float)
    per_pair_b = (hb > cb).astype(float) + 0.5 * (hb == cb).astype(float)
    rng = np.random.default_rng(seed)
    n = len(per_pair_a)
    draws = np.empty(rounds, dtype=float)
    for i in range(rounds):
        idx = rng.integers(0, n, n)
        draws[i] = per_pair_b[idx].mean() - per_pair_a[idx].mean()
    delta = float(per_pair_b.mean() - per_pair_a.mean())
    return delta, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workdir", default=None,
                    help="experiment root for data/results; defaults to project root")
    args = ap.parse_args()

    root = work_root(override=args.workdir)
    res = root / "results"
    oof_path = res / "oof_predictions.parquet"
    oof = pd.read_parquet(oof_path)
    table = _within_pair_table(oof)
    table.to_csv(res / "within_pair_metrics.csv", index=False)

    comparisons: Sequence[Tuple[str, str]] = (
        ("baseline_b", "full"),
        ("baseline_b_length", "full_length"),
        ("baseline_length", "regime_only_length"),
    )
    rows: List[Dict[str, float]] = []
    for base, other in comparisons:
        delta, lo, hi = _bootstrap_delta(oof, base, other, args.rounds, args.seed)
        rows.append({
            "baseline": base,
            "model": other,
            "delta_within_pair_auc": delta,
            "ci_lo": lo,
            "ci_hi": hi,
            "rounds": args.rounds,
        })
    deltas = pd.DataFrame(rows)
    deltas.to_csv(res / "within_pair_deltas.csv", index=False)

    print("Within-pair AUC (ties = 0.5)")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nPaired bootstrap deltas")
    print(deltas.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
