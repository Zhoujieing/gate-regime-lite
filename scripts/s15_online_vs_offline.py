#!/usr/bin/env python
"""Online generation vs offline teacher-forcing: does regime work in real-time?

We compare two modes on the same dataset:
1. Teacher-forcing (offline): given the ground-truth answer, run model and capture regime
2. Greedy generation (online): let model generate its own answer, capture regime at each step

Hypothesis: If regime works for online detection, it can be used for real-time
hallucination warning during generation.

Usage:
    python scripts/s15_online_vs_offline.py --subtask dialogue --n-pairs 100
    python scripts/s15_online_vs_hallucination.py --subtask qa --n-pairs 100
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


def _teacher_forcing(model, tok, cfg, prompt_text, answer_text, max_new=200):
    """Run model on [prompt + answer], capture per-token regime (offline)."""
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
    return {"n": n_ans, "feat": feat_per_step, "lp": token_lp, "ids": ans_ids}


def _greedy_generation(model, tok, cfg, prompt_text, max_new=200):
    """Greedy generate answer from prompt, capture per-token regime (online)."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    prompt_ids = torch.tensor([prefix], dtype=torch.long, device=device)
    with torch.no_grad():
        gen = model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=max_new,
            min_new_tokens=2,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )
    full_ids = gen[0]
    n_prefix = len(prefix)
    gen_ids = full_ids[n_prefix:].tolist()
    if not gen_ids or gen_ids == [tok.eos_token_id]:
        return None
    n_gen = len(gen_ids)
    # Run full forward to get regime for generated tokens
    full = torch.tensor([full_ids.tolist()], dtype=torch.long, device=device)
    sl = post_answer_slice(n_prefix, n_gen)
    with torch.no_grad(), RegimeCapture(
        model, cfg["layer_ids"], sl=sl, topk=8, check=False, save_topk=False,
    ) as cap:
        out = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False)
    lids = [int(x) for x in cfg["layer_ids"]]
    nfeat = len(lids) * len(FAMS)
    feat_per_step = np.zeros((n_gen, nfeat), dtype=np.float64)
    for li, lid in enumerate(lids):
        arr = cap.out[lid]
        for fi, fam in enumerate(FAMS):
            if fam in arr:
                feat_per_step[:, li * len(FAMS) + fi] = np.asarray(arr[fam], dtype=np.float64)
    # Per-token logprob of generated token
    logit_sl = slice(max(0, n_prefix - 1), n_prefix - 1 + n_gen)
    logits = out.logits[0, logit_sl, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(gen_ids, dtype=torch.long, device=lp.device)
    token_lp = lp.gather(1, target[:, None]).squeeze(1).float().cpu().numpy().astype(np.float64)
    return {"n": n_gen, "feat": feat_per_step, "lp": token_lp, "ids": gen_ids}


def _run_detection(df, regime_cols, logit_col, y, groups, n_splits, C, seed):
    """Run CV detection on combined dataframe."""
    results = {}
    for name, cols in [("regime_stream", regime_cols),
                       ("logit_stream", logit_col),
                       ("combined", regime_cols + logit_col)]:
        X = df[cols].to_numpy(float)
        res = group_cv_predict(X, y, groups, n_splits=n_splits, C=C, seed=seed)
        au, lo, hi = bootstrap_auc(y, res["oof"], groups, rounds=2000, seed=seed)
        results[name] = {"auroc": au, "ci_lo": lo, "ci_hi": hi}
        print(f"  {name:12s} AUC={au:.4f}  CI=[{lo:.4f},{hi:.4f}]")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/online_vs_offline")
    ap.add_argument("--subtask", default="qa", choices=["qa", "dialogue"])
    ap.add_argument("--n-pairs", type=int, default=100)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os; os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s15_online")
    logging.basicConfig(level=logging.INFO)
    logger.info("loaded model on %s", gpu_info())

    # Load data
    if args.subtask == "qa":
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/qa_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        for i, r in enumerate(recs[:args.n_pairs]):
            correct = r.get("right_answer", "")
            hallucinated = r.get("hallucinated_answer", "")
            if correct and hallucinated:
                pairs.append({
                    "pair_id": f"qa-{i}",
                    "prompt": r.get("question", ""),
                    "correct": correct,
                    "hallucinated": hallucinated,
                })
    else:
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/dialogue_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        for i, r in enumerate(recs[:args.n_pairs]):
            right = r.get("right_response", "")
            hall = r.get("hallucinated_response", "")
            if right and hall:
                pairs.append({
                    "pair_id": f"dlg-{i}",
                    "prompt": r.get("dialogue_history", ""),
                    "correct": right,
                    "hallucinated": hall,
                })
    print(f"[{args.subtask}] {len(pairs)} pairs loaded")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )

    # Collect both modes
    all_rows = []
    skipped = 0
    for i, p in enumerate(pairs):
        prompt = p["prompt"]
        correct = p["correct"]
        hallucinated = p["hallucinated"]
        print(f"[{i+1}/{len(pairs)}] {prompt[:40]}...", end=" ", flush=True)

        # Mode 1: Teacher-forcing (offline)
        try:
            tf_correct = _teacher_forcing(model, tok, cfg, prompt, correct)
            tf_hall = _teacher_forcing(model, tok, cfg, prompt, hallucinated)
        except Exception as e:
            logger.warning("TF failed %s: %s", p["pair_id"], e)
            skipped += 1
            continue

        # Mode 2: Greedy generation (online)
        try:
            gen_out = _greedy_generation(model, tok, cfg, prompt)
        except Exception as e:
            logger.warning("Gen failed %s: %s", p["pair_id"], e)
            gen_out = None

        w = args.window
        # Teacher-forcing rows
        for side, lab, out in [("correct", 0, tf_correct), ("hallucinated", 1, tf_hall)]:
            if out is None:
                continue
            n = out["n"]
            for t in range(n):
                t0 = max(0, t - w)
                feat_window = out["feat"][t0:t].mean(axis=0) if t > t0 else np.zeros_like(out["feat"][0])
                row = {
                    "pair_id": p["pair_id"],
                    "side": side,
                    "label": lab,
                    "step": t,
                    "logprob": float(out["lp"][t]),
                    **{f"feat_{j}": float(feat_window[j]) for j in range(len(feat_window))},
                }
                all_rows.append(row)

        # Generated rows: compare with hallucinated to see if regime detects model's own errors
        if gen_out is not None:
            n = gen_out["n"]
            for t in range(n):
                t0 = max(0, t - w)
                feat_window = gen_out["feat"][t0:t].mean(axis=0) if t > t0 else np.zeros_like(gen_out["feat"][0])
                row = {
                    "pair_id": p["pair_id"],
                    "side": "generated",
                    "step": t,
                    "logprob": float(gen_out["lp"][t]),
                    **{f"feat_{j}": float(feat_window[j]) for j in range(len(feat_window))},
                }
                all_rows.append(row)
        print("ok")

    if not all_rows:
        raise RuntimeError("no rows assembled")
    df = pd.DataFrame(all_rows)
    df.to_csv(res / "streaming_tokens.csv", index=False)

    # Split by mode
    df_tf = df[df["side"].isin(["correct", "hallucinated"])]
    df_gen = df[df["side"] == "generated"]

    print(f"\n=== Results ===")
    print(f"Total rows: {len(df)}, TF rows: {len(df_tf)}, Generated rows: {len(df_gen)}")

    n_splits = min(5, max(2, len(np.unique(df_tf["pair_id"]))))
    C = 0.5
    regime_cols = [c for c in df_tf.columns if c.startswith("feat_")]
    logit_col = ["logprob"]

    print("\n--- Teacher-forcing (offline) ---")
    y_tf = df_tf["label"].to_numpy(int)
    g_tf = df_tf["pair_id"].to_numpy()
    results_tf = _run_detection(df_tf, regime_cols, logit_col, y_tf, g_tf, n_splits, C, args.seed)

    print("\n--- Generated (online) distribution comparison ---")
    if len(df_gen) > 0:
        # Compare regime distribution between generated vs hallucinated (offline)
        df_hall = df[df["side"] == "hallucinated"]
        df_corr = df[df["side"] == "correct"]
        print(f"  Correct tokens: {len(df_corr)}, Hallucinated: {len(df_hall)}, Generated: {len(df_gen)}")

        # Simple distribution test: is generated regime closer to hallucinated or correct?
        for col in regime_cols[:3]:  # first 3 features
            mean_corr = df_corr[col].mean()
            mean_hall = df_hall[col].mean()
            mean_gen = df_gen[col].mean()
            print(f"  {col}: correct={mean_corr:.4f}, halluc={mean_hall:.4f}, gen={mean_gen:.4f}")
    else:
        results_gen = {}
        print("  (no generated rows)")

    # Save summary
    import json as _json
    summary = {"n_pairs": len(pairs), "n_tf_rows": len(df_tf), "n_gen_rows": len(df_gen)}
    with open(res / "summary.json", "w") as f:
        _json.dump(summary, f, indent=2)

    logger.info("done: %d pairs, %d TF rows, %d generated rows",
                len(pairs), len(df_tf), len(df_gen))


if __name__ == "__main__":
    main()
