#!/usr/bin/env python
"""Streaming regime detection on HaluEval dialogue / summarization subtasks.

Reuses the s11_streaming_detector pipeline but loads from local HaluEval JSON
instead of FActScore/Mu-SHROOM.

Usage:
    python scripts/s14_halueval_subtask.py --subtask dialogue --n-pairs 200
    python scripts/s14_halueval_subtask.py --subtask summarization --n-pairs 200 --max-ratio 2.0
"""
from __future__ import annotations
import argparse, sys, logging, json
from pathlib import Path
import numpy as np, pandas as pd

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
from grm.hooks import RegimeCapture
from grm.utils import set_seed, gpu_info
from grm.pairs import build_chat_prefix, post_answer_slice
from grm.evaluate import group_cv_predict
from grm.stats import bootstrap_auc

FAMS = ["rho_pp", "gate_open_rate", "abs_mass"]


def _load_halueval(subtask, max_ratio=None):
    """Load HaluEval subtask records, optionally filter by length ratio."""
    path = f"/home/wyj/test/surface_bias_study/repos/HaluEval/data/{subtask}_data.json"
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    tok_tmp = AutoTokenizer.from_pretrained("/home/wyj/models/Qwen3-8B")
    kept = []
    for r in recs:
        if subtask == "dialogue":
            c_text, h_text = r.get("right_response", ""), r.get("hallucinated_response", "")
        else:
            c_text, h_text = r.get("right_summary", ""), r.get("hallucinated_summary", "")
        if not c_text or not h_text:
            continue
        c_ids = tok_tmp(c_text, add_special_tokens=False)["input_ids"]
        h_ids = tok_tmp(h_text, add_special_tokens=False)["input_ids"]
        ratio = max(len(c_ids), len(h_ids)) / max(1, min(len(c_ids), len(h_ids)))
        if max_ratio is not None and ratio > max_ratio + 1e-9:
            continue
        kept.append({
            "pair_id": f"{subtask}-{len(kept)}",
            "prompt_text": str(r.get("dialogue_history", r.get("document", "")))[:500],
            "correct": c_text,
            "hallucinated": h_text,
            "len_correct": len(c_ids),
            "len_hallucinated": len(h_ids),
            "length_ratio": ratio,
        })
    return kept


def _collect_streaming(model, tok, cfg, prompt_text, answer_text, max_new_tokens=200):
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    ans_ids = tok(answer_text, add_special_tokens=False)["input_ids"][:max_new_tokens]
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
        out = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False)
    lids = [int(x) for x in cfg["layer_ids"]]
    nfeat = len(lids) * len(FAMS)
    feat_per_step = np.zeros((n_ans, nfeat), dtype=np.float64)
    for li, lid in enumerate(lids):
        arr = cap.out[lid]
        for fi, fam in enumerate(FAMS):
            if fam in arr:
                feat_per_step[:, li * len(FAMS) + fi] = np.asarray(arr[fam], dtype=np.float64)
    logit_sl = slice(max(0, n_prefix - 1), n_prefix - 1 + n_ans)
    logits = out.logits[0, logit_sl, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(ans_ids, dtype=torch.long, device=lp.device)
    token_lp = lp.gather(1, target[:, None]).squeeze(1).float().cpu().numpy().astype(np.float64)
    return {"n": n_ans, "feat": feat_per_step, "lp": token_lp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--subtask", default="dialogue", choices=["dialogue", "summarization"])
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--max-ratio", type=float, default=None)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os; os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    workdir = args.workdir or f"experiments/halueval_{args.subtask}"
    root = work_root(cfg, workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s14_halueval")
    logging.basicConfig(level=logging.INFO)
    logger.info("loaded model on %s", gpu_info())

    pairs = _load_halueval(args.subtask, max_ratio=args.max_ratio)
    pairs = pairs[:args.n_pairs]
    print(f"[{args.subtask}] {len(pairs)} pairs loaded"
          + (f" (ratio<= {args.max_ratio})" if args.max_ratio else ""))

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )

    all_rows = []
    skipped = 0
    for i, p in enumerate(pairs):
        for side, lab in (("correct", 0), ("hallucinated", 1)):
            txt = p[side]
            if not txt or len(txt) < 10:
                skipped += 1
                continue
            out = _collect_streaming(model, tok, cfg, p["prompt_text"], txt,
                                     max_new_tokens=200)
            if out is None:
                skipped += 1
                continue
            n = out["n"]
            w = args.window
            for t in range(n):
                t0 = max(0, t - w)
                feat_window = out["feat"][t0:t].mean(axis=0) if t > t0 else np.zeros_like(out["feat"][0])
                row = {
                    "pair_id": p["pair_id"],
                    "label": lab,
                    "step": t,
                    "logprob": float(out["lp"][t]),
                    **{f"feat_{j}": float(feat_window[j]) for j in range(len(feat_window))},
                }
                all_rows.append(row)
    if not all_rows:
        raise RuntimeError("no token rows assembled")
    df = pd.DataFrame(all_rows)
    df.to_csv(res / "streaming_tokens.csv", index=False)

    y = df["label"].to_numpy(int)
    groups = df["pair_id"].to_numpy()
    regime_cols = [c for c in df.columns if c.startswith("feat_")]
    logit_col = ["logprob"]
    n_splits = min(5, max(2, len(np.unique(groups))))
    C = 0.5
    results = {}
    for name, cols in [("regime_stream", regime_cols),
                       ("logit_stream", logit_col),
                       ("regime+logit_stream", regime_cols + logit_col)]:
        X = df[cols].to_numpy(float)
        resm = group_cv_predict(X, y, groups, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(y, resm["oof"], groups, rounds=args.rounds, seed=args.seed)
        results[name] = {"pooled_auroc": au, "ci_lo": lo, "ci_hi": hi}
        print(f"  {name:24s} pooled_auroc={au:.4f}  CI=[{lo:.4f},{hi:.4f}]")

    # length stats
    print(f"\nLength stats:")
    print(f"  total tokens: {len(df)}")
    print(f"  hallucinated ratio: {(df['label']==1).mean()*100:.1f}%")

    pd.DataFrame(results).T.to_csv(res / "streaming_metrics.csv")
    logger.info("done: %d tokens from %d pairs, %d skipped", len(df), len(np.unique(groups)), skipped)


if __name__ == "__main__":
    main()
