#!/usr/bin/env python
"""Is the regime signal lost by answer-level aggregation?

The answer-level models collapse each answer into ``first3``/``common``
aggregates.  This script looks at the *per-token* regime states that are
already saved in the npz shards (no GPU needed) and asks:

1. Can a classifier tell "correct vs hallucinated" tokens apart from their
   per-token regime state alone?  (token-level pooled AUC, group CV by pair)
2. Within a pair, do aligned token positions rank hallucinated above correct?
   (paired token concordance, ties = 0.5)
3. If instead of logistic-on-aggregates we *average the token-level scores
   within each answer*, what answer-level AUC do we get?  This is the
   apples-to-apples test of whether aggregation discards signal.

Reference answer-level numbers (from ``results/metrics.csv`` for the same
workdir) are printed alongside.

Usage:

    python scripts/s08_token.py --workdir experiments/length_matched
    python scripts/s08_token.py --workdir experiments/length_exact
    python scripts/s08_token.py              # main experiment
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
from grm.evaluate import group_cv_predict
from grm.stats import bootstrap_auc

import s04_analyze

TOKEN_LOGIT = ["answer_logprob", "answer_entropy", "answer_top1_prob", "answer_top1_gap"]


def _within_pair_concordance(y, p, groups):
    """Fraction of aligned token positions where p(hall) > p(corr), ties = 0.5."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap-rounds", type=int, default=1000)
    ap.add_argument("--no-position", action="store_true",
                    help="exclude relative/absolute token-position features")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    layer_ids = [int(x) for x in cfg.get("layer_ids", [16, 18, 20, 22, 24, 26, 28, 30])]
    fams = [f for f in s04_analyze.REGIME_FAMILIES if f != "abs_mass"]
    tag = root.name if str(root) != str(PROJECT_ROOT) else "main"

    manifest = s04_analyze._load_manifest(root / "data" / "processed" / "manifest.parquet")

    # ---- assemble token-level matrices ----------------------------------------
    X_reg, X_log, y_rows, g_rows, pair, side, j = [], [], [], [], [], [], []
    regime_cols: list[str] = []
    for row in manifest.itertuples(index=False):
        with np.load(Path(row.path)) as z:
            for sname, lab in (("correct", 0), ("hallucinated", 1)):
                n = int(row.len_correct if sname == "correct" else row.len_hallucinated)
                if n == 0:
                    continue
                feats = []
                for lid in layer_ids:
                    for fam in fams:
                        key = f"{sname}__tok__L{lid}_{fam}"
                        if key not in z:
                            continue
                        arr = z[key]
                        if arr.shape[0] != n:
                            continue
                        if not regime_cols:
                            regime_cols.append(f"L{lid}_{fam}")
                        feats.append(np.asarray(arr, dtype=np.float64).reshape(-1))
                feats_log = []
                for fname in TOKEN_LOGIT:
                    key = f"{sname}__tok__{fname}"
                    if key not in z:
                        continue
                    arr = z[key]
                    if arr.shape[0] != n:
                        continue
                    feats_log.append(np.asarray(arr, dtype=np.float64).reshape(-1))
                if not feats or len(feats_log) != len(TOKEN_LOGIT):
                    continue
                F = np.stack(feats, axis=1)          # (n, n_regime)
                Flog = np.stack(feats_log, axis=1)   # (n, 4)
                if not args.no_position:
                    posj = np.arange(n, dtype=np.float64)
                    F = np.column_stack([F, posj / max(1, n), posj])
                for t in range(n):
                    X_reg.append(F[t])
                    X_log.append(Flog[t])
                    y_rows.append(lab)
                    g_rows.append(str(row.pair_id))
                    pair.append(str(row.pair_id))
                    side.append(sname)
                    j.append(t)
    if not X_reg:
        raise RuntimeError("no token rows assembled")

    X_reg = np.asarray(X_reg, dtype=np.float64)
    X_log = np.asarray(X_log, dtype=np.float64)
    y = np.asarray(y_rows, dtype=int)
    groups = np.asarray(g_rows)
    pair_arr = np.asarray(pair)
    side_arr = np.asarray(side)
    j_arr = np.asarray(j)
    n_tokens = len(y)
    print(f"[{tag}] {n_tokens} tokens from {manifest['pair_id'].nunique()} pairs, "
          f"{X_reg.shape[1]} regime token features "
          f"({'with' if not args.no_position else 'without'} position)")

    n_splits = min(int(cfg.get("cv_folds", 5)), max(2, int(manifest["pair_id"].nunique())))
    C = float(cfg.get("logreg_C", 0.5))

    models = [
        ("regime_tok", X_reg),
        ("logit_tok", X_log),
        ("regime+logit_tok", np.column_stack([X_reg, X_log])),
    ]
    out = []
    for name, Xm in models:
        resm = group_cv_predict(Xm, y, groups, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(y, resm["oof"], groups, rounds=args.bootstrap_rounds, seed=args.seed)

        # aligned within-pair concordance across tokens
        df = pd.DataFrame({"y": y, "p": resm["oof"], "g": groups, "side": side_arr, "j": j_arr})
        conc, n_align = 0.0, 0
        for _, g in df.groupby("g"):
            corr = g[(g["side"] == "correct")]
            hall = g[(g["side"] == "hallucinated")]
            common = np.intersect1d(corr["j"].to_numpy(), hall["j"].to_numpy())
            # only single alignment (the npz stores per-token sequences, no repeats)
            cc = corr.set_index("j")["p"].reindex(common)
            hh = hall.set_index("j")["p"].reindex(common)
            for ic in cc.index:
                if ic not in hh.index:
                    continue
                pc, ph = float(cc[ic]), float(hh[ic])
                n_align += 1
                conc += 1.0 if ph > pc else (0.5 if ph == pc else 0.0)
        conc = conc / n_align if n_align else float("nan")

        # answer-level by averaging token OOF scores
        sc = pd.Series(resm["oof"]).groupby([pair_arr, side_arr]).mean()
        sc_df = sc.reset_index()
        sc_df.columns = ["pair", "side", "score"]
        sc_w = sc_df.pivot(index="pair", columns="side", values="score")
        y_ans = np.r_[np.zeros(len(sc_w)), np.ones(len(sc_w))]
        x_ans = np.r_[sc_w["correct"].to_numpy(), sc_w["hallucinated"].to_numpy()]
        pa = np.r_[sc_w.index.to_numpy(), sc_w.index.to_numpy()]
        from sklearn.metrics import roc_auc_score
        auc_ans = float(roc_auc_score(y_ans, x_ans))

        out.append({
            "model": name,
            "token_auc": au, "ci_lo": lo, "ci_hi": hi,
            "token_auc_ci": f"[{lo:.3f},{hi:.3f}]",
            "aligned_pair_concordance": conc,
            "n_aligned": n_align,
            "answer_auc_mean_of_token_scores": auc_ans,
        })
    out_df = pd.DataFrame(out)
    print("\n== Token-level classification (unit = token) ==")
    for _, r in out_df.iterrows():
        print(f"  {r['model']:18s} token_auc={r['token_auc']:.4f} "
              f"ci={r['token_auc_ci']}  aligned_concord={r['aligned_pair_concordance']:.4f} "
              f"(n={r['n_aligned']})  answer_auc(mean)= {r['answer_auc_mean_of_token_scores']:.4f}")

    mf = res / "metrics.csv"
    wf = res / "within_pair_metrics.csv"
    if mf.exists():
        m = pd.read_csv(mf).set_index("model")
        w = pd.read_csv(wf).set_index("model") if wf.exists() else None
        print("\n== Reference answer-level AUC (results/metrics.csv) ==")
        for name in ("regime_only", "baseline_a", "baseline_b", "full", "full_length"):
            if name in m.index:
                wline = f" within={w.loc[name, 'within_pair_auc']:.4f}" if w is not None and name in w.index else ""
                print(f"  {name:12s} pooled={m.loc[name, 'auroc']:.4f}{wline}")
    out_df.to_csv(res / "token_level_metrics.csv", index=False)


if __name__ == "__main__":
    main()
