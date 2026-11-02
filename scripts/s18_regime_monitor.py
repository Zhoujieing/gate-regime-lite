#!/usr/bin/env python
"""Stage 3: Regime monitor — detect hallucination risk without intervention.

Based on Stage 1 & 2 findings:
- Hallucinated answers "get stuck" in np regime (gate-closed, positive content)
  at Layer 20 (correct P(np→np)=7.7% vs halluc P(np→np)=34.1%)
- Direct regime intervention is impossible: regime is a robust statistical
  invariant under additive/multiplicative/input perturbations

Design:
- Monitor P(np→np) at Layer 20 in real-time during teacher-forcing
- Use sliding window (size=10) to compute local P(np→np) per token
- Trigger a "warning" when local P(np→np) > np_loop_threshold (default 0.20)
- Final prediction: warning_count >= threshold (default 1)
- Compare: correct answers vs hallucinated answers

Usage:
    python scripts/s18_regime_monitor.py --subtask qa --n-pairs 50
    python scripts/s18_regime_monitor.py --subtask qa --n-pairs 0 --threshold 1
"""
from __future__ import annotations
import argparse, sys, logging, json
from pathlib import Path
import numpy as np, pandas as pd
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
from grm.hooks import RegimeCapture
from grm.utils import set_seed, gpu_info
from grm.pairs import build_chat_prefix, post_answer_slice

FAMS = ["rho_pp", "rho_pn", "rho_np", "rho_nn"]
REGIME_NAME = {0: "pp", 1: "pn", 2: "np", 3: "nn"}


@dataclass
class RegimeMonitorResult:
    pair_id: str
    answer_type: str  # "correct" or "hallucinated"
    n_tokens: int
    prompt_text: str
    answer_text: str
    # Per-token dominant regime at Layer 20
    dom_regime_seq: list = field(default_factory=list)
    # Warning positions (indices where P(np→np) > threshold)
    warning_positions: list = field(default_factory=list)
    # Transition matrix at Layer 20
    trans_matrix: np.ndarray | None = field(default=None)
    np_self_loop: float = 0.0
    regime_stuck_ratio: float = 0.0  # Fraction of tokens in np
    warning_count: int = 0
    first_warning_token: int = -1  # Token index of first warning


def _compute_dom_regime_and_trans(rho_layer: np.ndarray, n_layers: int, layer_idx: int):
    """Compute dominant regime sequence and transition matrix from rho values."""
    # rho_layer: (n_tokens, n_layers * 4)
    n_tokens = rho_layer.shape[0]
    start = layer_idx * 4
    rho_4 = rho_layer[:, start:start+4]
    dom = np.argmax(rho_4, axis=1).astype(int)

    if n_tokens < 2:
        return dom, np.zeros((4, 4))

    trans = np.zeros((4, 4))
    for i in range(n_tokens - 1):
        src, dst = dom[i], dom[i + 1]
        if 0 <= src < 4 and 0 <= dst < 4:
            trans[src, dst] += 1
    row_sums = trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans = trans / row_sums
    return dom, trans


def collect_with_monitor(model, tok, cfg, prompt_text, answer_text, max_new=200):
    """Run one teacher-forcing pass, collect regime trajectory at Layer 20."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    ans_ids = tok(answer_text, add_special_tokens=False)["input_ids"][:max_new]
    if not ans_ids:
        return None
    full_ids = prefix + ans_ids
    n_prefix = len(prefix)
    n_ans = len(ans_ids)
    full = torch.tensor([full_ids], dtype=torch.long, device=device)
    sl = post_answer_slice(n_prefix, n_ans)

    with torch.no_grad(), RegimeCapture(
        model, cfg["layer_ids"], sl=sl, topk=8, check=False, save_topk=False,
    ) as cap:
        out = model(input_ids=full, attention_mask=torch.ones_like(full),
                    use_cache=False)

    lids = [int(x) for x in cfg["layer_ids"]]
    nfeat = len(lids) * len(FAMS)
    feat_per_step = np.zeros((n_ans, nfeat), dtype=np.float64)
    for li, lid in enumerate(lids):
        arr = cap.out[lid]
        for fi, fam in enumerate(FAMS):
            if fam in arr:
                feat_per_step[:, li * len(FAMS) + fi] = np.asarray(
                    arr[fam], dtype=np.float64)

    layer_idx = lids.index(20) if 20 in lids else 0
    dom, trans = _compute_dom_regime_and_trans(feat_per_step, len(lids), layer_idx)
    np_self_loop = float(trans[2, 2]) if trans.sum() > 0 else 0.0
    regime_stuck = float((dom == 2).mean())

    return {
        "n_tokens": n_ans,
        "dom_regime_seq": dom.tolist(),
        "trans": trans,
        "np_self_loop": np_self_loop,
        "regime_stuck_ratio": regime_stuck,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/regime_monitor")
    ap.add_argument("--subtask", default="qa", choices=["qa", "dialogue", "summarization"])
    ap.add_argument("--n-pairs", type=int, default=50)
    ap.add_argument("--threshold", type=int, default=1,
                    help="Minimum warning count to classify as positive (default: 1)")
    ap.add_argument("--np-loop-thresh", type=float, default=0.20,
                    help="Local P(np→np) threshold to trigger a single warning (default: 0.20)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s18_monitor")
    logging.basicConfig(level=logging.INFO)
    logger.info("loaded model on %s", gpu_info())

    # ── Load data ──────────────────────────────────────────────
    if args.subtask == "qa":
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/qa_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        max_idx = len(recs) if args.n_pairs == 0 else args.n_pairs
        for i, r in enumerate(recs[:max_idx]):
            correct = r.get("right_answer", "")
            hallucinated = r.get("hallucinated_answer", "")
            if correct and hallucinated:
                pairs.append({
                    "pair_id": f"qa-{i}",
                    "prompt": r.get("question", ""),
                    "correct": correct,
                    "hallucinated": hallucinated,
                })
    elif args.subtask == "dialogue":
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/dialogue_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        max_idx = len(recs) if args.n_pairs == 0 else args.n_pairs
        for i, r in enumerate(recs[:max_idx]):
            right = r.get("right_response", "")
            hall = r.get("hallucinated_response", "")
            if right and hall:
                pairs.append({
                    "pair_id": f"dlg-{i}",
                    "prompt": r.get("dialogue_history", ""),
                    "correct": right,
                    "hallucinated": hall,
                })
    else:  # summarization
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/summarization_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        max_idx = len(recs) if args.n_pairs == 0 else args.n_pairs
        for i, r in enumerate(recs[:max_idx]):
            correct = r.get("golden_summary", "")
            hallucinated = r.get("hallucinated_summary", "")
            if correct and hallucinated:
                pairs.append({
                    "pair_id": f"sum-{i}",
                    "prompt": r.get("document", ""),
                    "correct": correct,
                    "hallucinated": hallucinated,
                })

    print(f"[{args.subtask}] {len(pairs)} pairs loaded, "
          f"min_warnings={args.threshold}, np_loop_thresh={args.np_loop_thresh}")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )

    # ── Collect results ────────────────────────────────────────
    results: list[dict] = []
    for i, p in enumerate(pairs):
        prompt = p["prompt"]
        print(f"[{i+1}/{len(pairs)}] {prompt[:40]}...", end=" ", flush=True)
        for ans_key, ans_label in [("correct", "correct"), ("hallucinated", "halluc")]:
            try:
                out = collect_with_monitor(
                    model, tok, cfg, prompt, p[ans_key])
            except Exception as e:
                logger.warning("Failed %s-%s: %s", p["pair_id"], ans_label, e)
                continue
            # Detect warnings
            dom_seq = out["dom_regime_seq"]
            n = len(dom_seq)
            trans = out["trans"]
            warn_pos = []
            first_warn = -1
            # Walk the trajectory and compute sliding-window P(np→np)
            window = 10
            for t in range(window, n):
                sub_dom = dom_seq[t-window:t]
                if len(sub_dom) == 0:
                    continue
                np_count = sum(1 for x in sub_dom if x == 2)
                np_starts = sum(1 for j, x in enumerate(sub_dom) if x == 2 and j > 0)
                if np_starts == 0:
                    np_starts = 1
                local_np_loop = np_count / max(np_starts, 1)
                if local_np_loop > args.np_loop_thresh:
                    warn_pos.append(t)
                    if first_warn < 0:
                        first_warn = t
            results.append({
                "pair_id": p["pair_id"],
                "answer_type": ans_label,
                "n_tokens": out["n_tokens"],
                "prompt": prompt,
                "answer": p[ans_key],
                "np_self_loop": out["np_self_loop"],
                "regime_stuck_ratio": out["regime_stuck_ratio"],
                "warning_count": len(warn_pos),
                "first_warning_token": first_warn,
                "dom_regime_sample": dom_seq[:30] if n >= 30 else dom_seq,
                "trans_matrix": trans.tolist(),
            })
        print(f"corr_stuck={results[-2]['regime_stuck_ratio']:.1%} "
              f"hall_stuck={results[-1]['regime_stuck_ratio']:.1%} "
              f"warn_cnt={results[-1]['warning_count']}")

    if not results:
        raise RuntimeError("no results")

    df = pd.DataFrame(results)
    df.to_csv(res / "monitor_results.csv", index=False)

    # ── Summary ────────────────────────────────────────────────
    from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
    print(f"\n=== Regime Monitor Results ({len(df)} sequences) ===")
    print(f"Per-token warning: local P(np→np) > {args.np_loop_thresh} (window=10)")
    print(f"Sequence prediction: warning_count >= {args.threshold}")

    # AUC on warning_count (binary: warn>=threshold vs not)
    labels = []
    preds_warn = []
    preds_np = []
    for label in ["correct", "halluc"]:
        sub = df[df["answer_type"] == label]
        labels.extend([0 if label=="correct" else 1] * len(sub))
        preds_warn.extend(sub["warning_count"].tolist())
        preds_np.extend(sub["np_self_loop"].tolist())
    labels = np.array(labels)
    preds_warn = np.array(preds_warn)
    preds_np = np.array(preds_np)
    pred_bin = (preds_warn >= args.threshold).astype(int)
    tp = ((pred_bin==1) & (labels==1)).sum()
    fp = ((pred_bin==1) & (labels==0)).sum()
    fn = ((pred_bin==0) & (labels==1)).sum()
    tn = ((pred_bin==0) & (labels==0)).sum()
    tpr = tp/(tp+fn) if (tp+fn)>0 else 0
    fpr = fp/(fp+tn) if (fp+tn)>0 else 0
    prec = tp/(tp+fp) if (tp+fp)>0 else 0
    f1 = 2*prec*tpr/(prec+tpr) if (prec+tpr)>0 else 0
    auc_wc = roc_auc_score(labels, preds_warn)
    auc_np = roc_auc_score(labels, preds_np)
    print(f"\n--- AUC ---")
    print(f"  AUC(warning_count >= {args.threshold}): {auc_wc:.4f}")
    print(f"  AUC(np_self_loop):                     {auc_np:.4f}")
    print(f"\n--- Classification (warn>= {args.threshold}) ---")
    print(f"  TPR (hall):       {tpr*100:.1f}%")
    print(f"  FPR (correct):    {fpr*100:.1f}%")
    print(f"  Prec (hall):      {prec*100:.1f}%")
    print(f"  F1:               {f1:.3f}")

    for label in ["correct", "halluc"]:
        sub = df[df["answer_type"] == label]
        print(f"\n--- {label.upper()} (n={len(sub)}) ---")
        print(f"  np self-loop:   {sub['np_self_loop'].mean():.3f} ± {sub['np_self_loop'].std():.3f}")
        print(f"  regime stuck:   {sub['regime_stuck_ratio'].mean()*100:.1f}%")
        print(f"  warnings:       {sub['warning_count'].mean():.1f} per seq "
              f"(med={sub['warning_count'].median():.0f})")
        print(f"  first warn pos: {sub['first_warning_token'].mean():.1f} tokens in")
        print(f"  warn≥{args.threshold}: {(sub['warning_count']>=args.threshold).mean()*100:.1f}%")

    # Delta: halluc - correct
    c = df[df["answer_type"]=="correct"]["np_self_loop"].mean()
    h = df[df["answer_type"]=="halluc"]["np_self_loop"].mean()
    c_s = df[df["answer_type"]=="correct"]["regime_stuck_ratio"].mean()
    h_s = df[df["answer_type"]=="halluc"]["regime_stuck_ratio"].mean()
    c_w = df[df["answer_type"]=="correct"]["warning_count"].mean()
    h_w = df[df["answer_type"]=="halluc"]["warning_count"].mean()
    print(f"\n=== Delta (halluc - correct) ===")
    print(f"  np self-loop:    {h-c:+.3f}")
    print(f"  regime stuck:    {(h_s-c_s)*100:+.1f}%")
    print(f"  warning count:   {h_w-c_w:+.1f}")

    # Within-pair comparison
    pair_ids = df["pair_id"].unique()
    deltas = []
    for pid in pair_ids:
        sub = df[df["pair_id"] == pid]
        if len(sub) == 2:
            h_row = sub[sub["answer_type"]=="halluc"].iloc[0]
            c_row = sub[sub["answer_type"]=="correct"].iloc[0]
            deltas.append({
                "pair_id": pid,
                "np_loop_diff": h_row["np_self_loop"] - c_row["np_self_loop"],
                "stuck_diff": h_row["regime_stuck_ratio"] - c_row["regime_stuck_ratio"],
                "warn_diff": h_row["warning_count"] - c_row["warning_count"],
            })
    if deltas:
        dd = pd.DataFrame(deltas)
        print(f"\n=== Within-pair deltas (n={len(dd)}) ===")
        print(f"  np_loop  mean={dd['np_loop_diff'].mean():+.3f} "
              f"CI=[{dd['np_loop_diff'].mean()-1.96*dd['np_loop_diff'].std()/np.sqrt(len(dd)):.3f}, "
              f"{dd['np_loop_diff'].mean()+1.96*dd['np_loop_diff'].std()/np.sqrt(len(dd)):.3f}]")
        print(f"  stuck    mean={dd['stuck_diff'].mean()*100:+.1f}%")
        print(f"  warnings mean={dd['warn_diff'].mean():+.1f}")

    logger.info("done: %d sequences, threshold=%.2f", len(df), args.threshold)
    print(f"\nSaved: {res / 'monitor_results.csv'}")


if __name__ == "__main__":
    main()
