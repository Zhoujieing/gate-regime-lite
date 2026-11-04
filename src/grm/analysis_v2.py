"""Comparable pair-grouped OOF evaluation and machine-readable evidence."""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from grm.evaluate import group_cv_predict
from grm.stats import bootstrap_auc, paired_bootstrap_auc_delta
from grm.run_store import atomic_json

SEMANTIC = ["cosine_sim_mean", "cosine_sim_std", "semantic_drift", "norm_mean", "norm_std", "norm_trend"]
REGIME = ["rho_pp", "rho_pn", "rho_np", "rho_nn", "np_self_loop"]
LOGIT = ["logprob_mean", "logprob_sum", "entropy_mean", "top1_prob_mean", "logit_gap_mean"]


def feature_groups(frame, legacy=False):
    def available(names):
        return [n for n in names if n in frame and pd.to_numeric(frame[n], errors="coerce").notna().any()]
    length = available(["n_tokens"])
    semantic = available(SEMANTIC)
    regime = available(REGIME)
    activation = available(["abs_mass"])
    logits = available(LOGIT)
    attention = [] if legacy else available([c for c in frame if c.startswith("attn_entropy_normalized_L")])
    groups = {"length": length, "semantic": semantic, "regime": regime,
              "activation": activation, "logit": logits, "attention": attention,
              "baseline": length+logits+activation,
              "full": length+logits+activation+regime+semantic+attention}
    if regime and semantic:
        groups["regime+semantic"] = regime+semantic
    if length and semantic:
        groups["length+semantic"] = length+semantic
    if regime:
        groups["baseline+regime"] = length+logits+activation+regime
    if semantic:
        groups["baseline+semantic"] = length+logits+activation+semantic
    groups = {k: list(dict.fromkeys(v)) for k, v in groups.items() if v}
    for label in ("pre", "pre_no_boundary"):
        cols = available([f"{label}_{n}" for n in SEMANTIC])
        if cols:
            groups[f"semantic_{label}"] = cols
    return groups


def paired_frame(frame):
    d = frame.copy()
    d["pair_id"] = d.pair_id.astype(str)
    if not set(d.answer_type).issubset({"correct", "halluc", "hallucinated"}):
        raise ValueError("unknown label: source/generated texts are not factuality labels")
    d["answer_type"] = d.answer_type.replace({"hallucinated": "halluc"})
    if d.duplicated(["pair_id", "answer_type"]).any():
        raise ValueError("duplicate pair/side rows")
    complete = d.groupby("pair_id").answer_type.agg(lambda x: set(x) == {"correct", "halluc"})
    ids = complete.index[complete]
    d = d[d.pair_id.isin(ids)].sort_values(["pair_id", "answer_type"]).reset_index(drop=True)
    if d.pair_id.nunique() < 5:
        raise ValueError("need at least 5 complete pairs")
    return d


def evaluate_frame(frame, output, seed=0, rounds=200, legacy=False, subcohorts=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    d = paired_frame(frame)
    groups = feature_groups(d, legacy)
    y = d.answer_type.eq("halluc").astype(int).to_numpy()
    pair_ids = d.pair_id.to_numpy()
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(d, y, pair_ids))
    oof = d[["pair_id", "answer_type", "n_tokens"]].copy()
    metrics, predictions = [], {}
    for name, cols in groups.items():
        result = group_cv_predict(d[cols].to_numpy(float), y, pair_ids, C=0.5, seed=seed, splits=splits)
        pred = result["oof"]
        predictions[name] = pred
        oof[name] = pred
        oof["fold"] = result["fold_id"]
        au, lo, hi = bootstrap_auc(y, pred, pair_ids, rounds=rounds, seed=seed)
        metrics.append({"model": name, "n_pairs": d.pair_id.nunique(), "n_sequences": len(d),
                        "auroc": au, "ci_lo": lo, "ci_hi": hi,
                        "features": ",".join(cols), "imputation": "fold_median_with_missing_indicators",
                        "status": "legacy_audit_only" if legacy else "development_oof"})
    comparisons = [("semantic", "regime+semantic"), ("length", "length+semantic"),
                   ("baseline", "baseline+regime"), ("baseline", "baseline+semantic"), ("baseline+semantic", "full")]
    deltas = []
    for base, full in comparisons:
        if base not in predictions or full not in predictions:
            continue
        point, lo, hi = paired_bootstrap_auc_delta(y, predictions[base], predictions[full], pair_ids, rounds, seed)
        deltas.append({"base": base, "full": full, "delta": point, "ci_lo": lo, "ci_hi": hi})
    # Raw fixed-direction scores: same samples per metric within each cohort.
    pivot = d.pivot(index="pair_id", columns="answer_type", values="n_tokens")
    cohorts = {"all": d.pair_id.unique(),
               "length_exact": pivot.index[pivot.correct == pivot.halluc],
               "length_near": pivot.index[(pivot.correct-pivot.halluc).abs() <= 1]}
    raw_rows = []
    for cohort, ids in cohorts.items():
        sub = d[d.pair_id.isin(ids)]
        for col in ["n_tokens", "norm_trend", "cosine_sim_mean", "np_self_loop"]:
            if col not in sub:
                continue
            # Remove entire pairs when either side lacks this raw measurement.
            ok = sub.groupby("pair_id")[col].agg(lambda s: np.isfinite(s).all())
            a = sub[sub.pair_id.isin(ok.index[ok])]
            if not len(a):
                continue
            au, lo, hi = bootstrap_auc(a.answer_type.eq("halluc").astype(int), a[col], a.pair_id, rounds, seed)
            raw_rows.append({"cohort": cohort, "feature": col, "n_pairs": a.pair_id.nunique(),
                             "auroc": au, "ci_lo": lo, "ci_hi": hi})
    metric_df, delta_df = pd.DataFrame(metrics), pd.DataFrame(deltas)
    metric_df.to_csv(output/"metrics.csv", index=False)
    delta_df.to_csv(output/"deltas.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(output/"raw_scores.csv", index=False)
    oof.to_csv(output/"oof_predictions.csv", index=False)
    missing = []
    for label, sub in d.groupby("answer_type"):
        for col in sorted(set(sum(groups.values(), []))):
            missing.append({"answer_type": label, "feature": col, "n": len(sub), "missing": int(sub[col].isna().sum())})
    pd.DataFrame(missing).to_csv(output/"missingness.csv", index=False)
    atomic_json(output/"analysis.json", {"seed": seed, "bootstrap_rounds": rounds,
        "folds": 5, "split": "StratifiedGroupKFold_by_pair_id", "feature_groups": groups,
        "input_rows": len(frame), "complete_pair_rows": len(d), "legacy": legacy,
        "interpretation": "development associations only; no causal, onset or online claims"})
    lines = ["# Evaluation generated from saved OOF predictions", "",
             "Legacy audit: measurements retain known boundary/label limitations." if legacy else "Protocol v2; development evaluation, not independent confirmation.", "",
             "All models use identical complete pairs and folds. Missing values are imputed inside training folds; coverage is recorded separately.", "",
             "| Model | AUROC | Bootstrap 95% CI |", "|---|---:|---|" ]
    for row in metrics:
        lines.append(f"| {row['model']} | {row['auroc']:.6f} | [{row['ci_lo']:.6f}, {row['ci_hi']:.6f}] |")
    lines += ["", "| Comparison | Delta AUROC | Bootstrap 95% CI |", "|---|---:|---|"]
    for row in deltas:
        lines.append(f"| {row['full']} vs {row['base']} | {row['delta']:+.6f} | [{row['ci_lo']:.6f}, {row['ci_hi']:.6f}] |")
    lines += ["", "Exact feature lists, sample counts, folds and missingness are in analysis.json, metrics.csv, oof_predictions.csv and missingness.csv.",
              "Bootstrap intervals condition on these OOF predictions; they do not include retraining uncertainty.",
              "No result here establishes low power, semantic stagnation, an attractor, or a causal mechanism."]
    (output/"REPORT.md").write_text("\n".join(lines)+"\n")
    if subcohorts:
        exact = d[d.pair_id.isin(cohorts["length_exact"])]
        if exact.pair_id.nunique() >= 10:
            evaluate_frame(exact, output/"length_exact", seed, rounds, legacy, subcohorts=False)
        # Fixed-K comparisons use only pairs whose BOTH sides have K states.
        # Imputing absent heads would reintroduce answer-length leakage.
        labels = sorted({m.group(1) for c in d for m in [re.match(r"(head\d+)_norm_mean$", c)] if m})
        for label in labels:
            head_cols = [f"{label}_{name}" for name in SEMANTIC if f"{label}_{name}" in d]
            eligible = d.groupby("pair_id")[head_cols].agg(lambda s: s.notna().all()).all(axis=1)
            sub = d[d.pair_id.isin(eligible.index[eligible])].copy()
            if sub.pair_id.nunique() < 10:
                continue
            for name in SEMANTIC:
                if f"{label}_{name}" in sub:
                    sub[name] = sub[f"{label}_{name}"]
            sub = sub[["pair_id", "answer_type", "n_tokens", *[name for name in SEMANTIC if name in sub]]]
            evaluate_frame(sub, output/label, seed, rounds, legacy, subcohorts=False)
    return metric_df
