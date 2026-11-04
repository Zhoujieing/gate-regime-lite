#!/usr/bin/env python
"""Step 2: generation-stage streaming regime anomaly detection.

The task from the paper idea: during generation, can per-step regime
statistics flag "the model is about to hallucinate / is hallucinating" on a
per-token basis?

We take pairs of the form: prompt + correct answer (ground-truth sequence
provided by HaluEval) and prompt + hallucinated answer, do a full greedy
generation starting from the prompt, and record:

- regime state at each generated step (via the existing RegimeCapture hook,
  no code reuse of the teacher-forcing slicing is needed because we slice
  the generated trajectory directly)
- the token log-probability at each step (from the model's own prediction)

Task: a *token-level* classifier that sees a short window of the generated
trajectory (k most recent regime stats + log-probs + position) and predicts
whether the just-emitted token belongs to a hallucinated stream (label 1)
or a correct stream (label 0).  This is the natural regime-based "streaming
detector" the paper idea was aiming at.

We run it on a small sample of pairs (default 60) to keep GPU cost low, and
report token-level pooled AUC vs a logit-only reference model, plus a
"first-few-tokens" subset that isolates the *generation* regime signal from
the *reading* regime signal.

Usage:
    python scripts/s11_streaming_detector.py --workdir experiments/length_matched \
        --n-pairs 60 --window 3 --gpu-id 2
"""
from __future__ import annotations
import argparse, sys, logging
from pathlib import Path
import numpy as np, pandas as pd

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
from grm.hooks import RegimeCapture
from grm.utils import set_seed, setup_logging, gpu_info
from grm.pairs import build_chat_prefix, post_answer_slice
from grm.evaluate import group_cv_predict
from grm.stats import bootstrap_auc

FAMS = [f for f in ("rho_pp", "rho_pn", "rho_np", "rho_nn",
                    "gate_open_rate", "pos_mass_frac", "neg_mass_frac",
                    "abs_mass", "kappa_echo") if f]


def _generate_and_collect(model, tok, cfg, prompt_text, answer_text,
                          max_new_tokens=32):
    """Greedy-generate up to max_new_tokens, capture regime + logit per step."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg["system_prompt"])
    ans_ids = tok(answer_text, add_special_tokens=False)["input_ids"][:max_new_tokens]
    if not ans_ids:
        return None
    full_ids = prefix + ans_ids
    n_prefix = len(prefix)
    n_ans = len(ans_ids)
    full = torch.tensor([full_ids], dtype=torch.long, device=device)
    sl = post_answer_slice(n_prefix, n_ans)
    logit_sl = slice(max(0, n_prefix - 1), n_prefix - 1 + n_ans)
    with torch.no_grad(), RegimeCapture(
        model, cfg["layer_ids"], sl=sl, topk=8, check=False, save_topk=False,
    ) as cap:
        out = model(input_ids=full, attention_mask=torch.ones_like(full),
                    use_cache=False)
    fams = ["rho_pp", "gate_open_rate", "abs_mass"]
    lids = [int(x) for x in cfg["layer_ids"]]
    nfeat = len(lids) * len(fams)
    feat_per_step = np.zeros((n_ans, nfeat), dtype=np.float64)
    for li, lid in enumerate(lids):
        arr = cap.out[lid]
        for fi, fam in enumerate(fams):
            if fam in arr:
                feat_per_step[:, li * len(fams) + fi] = np.asarray(arr[fam], dtype=np.float64)
    # per-step log-prob of the answer token given [prompt + previous tokens]
    logits = out.logits[0, logit_sl, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(ans_ids, dtype=torch.long, device=lp.device)
    token_lp = lp.gather(1, target[:, None]).squeeze(1).float().cpu().numpy().astype(np.float64)
    return {
        "prompt_text": prompt_text,
        "answer_text": answer_text,
        "n_answer_tokens": n_ans,
        "feat_per_step": feat_per_step,  # (n_ans, n_layers)
        "token_lp": token_lp,             # (n_ans,)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--n-pairs", type=int, default=60,
                    help="number of pairs to sample for streaming generation")
    ap.add_argument("--window", type=int, default=3,
                    help="number of previous tokens to include as context")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    set_seed(args.seed)
    logger = setup_logging("s11_streaming", str(root / "results" / "logs" / "s11_streaming.log"))

    manifest = pd.read_parquet(root / "data" / "processed" / "manifest.parquet")
    pairs_df = pd.read_parquet(root / "data" / "processed" / "pairs.parquet")
    pair_ids = list(manifest["pair_id"].head(args.n_pairs))
    pairs = pairs_df[pairs_df["pair_id"].isin(pair_ids)].to_dict(orient="records")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )
    logger.info("loaded model on %s", gpu_info())

    all_rows = []
    for rec in pairs:
        for side, lab in (("correct", 0), ("hallucinated", 1)):
            out = _generate_and_collect(
                model, tok, cfg, rec["prompt_text"], rec[side],
                max_new_tokens=args.max_new_tokens,
            )
            if out is None:
                logger.warning("pair %s side %s: no generation", rec["pair_id"], side)
                continue
            n = out["n_answer_tokens"]
            w = args.window
            for t in range(n):
                t0 = max(0, t - w)
                feat_window = out["feat_per_step"][t0:t].mean(axis=0) if t > t0 else np.zeros_like(out["feat_per_step"][0])
                row = {
                    "pair_id": rec["pair_id"],
                    "label": lab,
                    "step": t,
                    "window": w,
                    "logprob": out["token_lp"][t],
                    **{f"feat_{i}": feat_window[i] for i in range(len(feat_window))},
                }
                all_rows.append(row)
    df = pd.DataFrame(all_rows)
    df.to_csv(root / "results" / "streaming_tokens.csv", index=False)

    # Build two models: regime-only vs logit-only, on the *token-level* sample
    groups = df["pair_id"].to_numpy()
    y = df["label"].to_numpy(int)
    regime_cols = [c for c in df.columns if c.startswith("feat_")]
    logit_cols = ["logprob"]

    n_splits = min(5, max(2, len(np.unique(groups))))
    C = 0.5

    results = {}
    for name, cols in [("regime_stream", regime_cols),
                      ("logit_stream", logit_cols),
                      ("regime+logit_stream", regime_cols + logit_cols)]:
        X = df[cols].to_numpy(float)
        res = group_cv_predict(X, y, groups, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(y, res["oof"], groups, rounds=args.rounds, seed=args.seed)
        results[name] = {"pooled_auroc": au, "ci_lo": lo, "ci_hi": hi, "n_tokens": len(df)}
        print(f"  {name:24s} pooled_auroc={au:.4f}  CI=[{lo:.4f},{hi:.4f}]")

    # Early-tokens subset: only first few tokens
    early = df[df["step"] <= args.window]
    print(f"\n== Early-tokens subset (first {args.window + 1} tokens) ==")
    for name, cols in [("regime_stream", regime_cols),
                       ("logit_stream", logit_cols),
                       ("regime+logit_stream", regime_cols + logit_cols)]:
        X = early[cols].to_numpy(float)
        yy = early["label"].to_numpy(int)
        gg = early["pair_id"].to_numpy()
        res = group_cv_predict(X, yy, gg, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(yy, res["oof"], gg, rounds=args.rounds, seed=args.seed)
        print(f"  {name:24s} pooled_auroc={au:.4f}  CI=[{lo:.4f},{hi:.4f}]")

    pd.DataFrame(results).T.to_csv(root / "results" / "streaming_metrics.csv")
    logger.info("streaming analysis done, %d tokens from %d pairs",
                len(df), len(np.unique(groups)))


if __name__ == "__main__":
    main()
