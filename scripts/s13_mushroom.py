#!/usr/bin/env python
"""Step 2.5: Mu-SHROOM streaming regime detection.

Uses the Mu-SHROOM labeled validation data (helsinki-nlp/mu-shroom).
Each record: model_input (question) + model_output_text (LLM answer) +
hard_labels (char-level [start, end] spans of hallucination).

We run Qwen3-8B teacher-forced on each model_output_text after the prompt,
capturing per-token regime state + logit, then compare regime vs logit
AUC on character-level binary labels (hallucinated vs non-hallucinated).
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

LOGITS_FAMS = ["rho_pp", "gate_open_rate", "abs_mass"]


def _collect_tokens(model, tok, cfg, prompt_text, answer_text, max_new_tokens=200):
    """Teacher-force answer_text through model, return per-token features."""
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
    logit_sl = slice(max(0, n_prefix - 1), n_prefix - 1 + n_ans)
    with torch.no_grad(), RegimeCapture(
        model, cfg["layer_ids"], sl=sl, topk=8, check=False, save_topk=False,
    ) as cap:
        out = model(input_ids=full, attention_mask=torch.ones_like(full),
                    use_cache=False)
    lids = [int(x) for x in cfg["layer_ids"]]
    nfeat = len(lids) * len(LOGITS_FAMS)
    feat_per_step = np.zeros((n_ans, nfeat), dtype=np.float64)
    for li, lid in enumerate(lids):
        arr = cap.out[lid]
        for fi, fam in enumerate(LOGITS_FAMS):
            if fam in arr:
                feat_per_step[:, li * len(LOGITS_FAMS) + fi] = \
                    np.asarray(arr[fam], dtype=np.float64)
    logits = out.logits[0, logit_sl, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(ans_ids, dtype=torch.long, device=lp.device)
    token_lp = lp.gather(1, target[:, None]).squeeze(1).float().cpu().numpy().astype(np.float64)
    return {"n": n_ans, "feat": feat_per_step, "lp": token_lp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/mushroom")
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os; os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s13_mushroom")
    logging.basicConfig(level=logging.INFO)
    logger.info("loaded model on %s", gpu_info())

    # Load data
    data_path = root / "data" / "mushroom.en-val.v2.extra.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    recs = [json.loads(l) for l in open(data_path, encoding="utf-8") if l.strip()]
    recs = recs[:args.n_samples]
    print(f"[mushroom] {len(recs)} records from {data_path}")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )

    # Build per-token data
    all_rows = []
    for i, rec in enumerate(recs):
        prompt = rec["model_input"]
        answer = rec["model_output_text"]
        hard_labels = rec.get("hard_labels", [])
        logger.info("[%d/%d] %s... %d labels", i+1, len(recs),
                    prompt[:30], len(hard_labels))
        try:
            out = _collect_tokens(model, tok, cfg, prompt, answer,
                                  max_new_tokens=200)
        except Exception as e:
            logger.warning("failed %s: %s", rec["id"], e)
            continue
        if out is None:
            continue
        # Build char-to-token mapping via wordpiece offsets
        n = out["n"]
        tokens = tok(answer, add_special_tokens=False)["input_ids"]
        # Build character spans for each token
        token_spans = []
        offset = 0
        for tid in tokens:
            token_str = tok.decode([tid])
            token_spans.append((offset, offset + len(token_str)))
            offset += len(token_str)
        # Build per-token label
        tok_labels = [0] * n
        for span in hard_labels:
            s, e = span
            for t in range(n):
                ts, te = token_spans[t]
                # Overlap: token overlaps with hallucination span
                if ts < e and te > s:
                    tok_labels[t] = 1
        for t in range(n):
            t0 = max(0, t - args.window)
            feat_window = out["feat"][t0:t].mean(axis=0) if t > t0 else np.zeros_like(out["feat"][0])
            row = {
                "id": rec["id"],
                "label": tok_labels[t],
                "step": t,
                "logprob": float(out["lp"][t]),
                "answer_len": n,
                **{f"feat_{j}": float(feat_window[j]) for j in range(len(feat_window))},
            }
            all_rows.append(row)

    if not all_rows:
        raise RuntimeError("no rows assembled")
    df = pd.DataFrame(all_rows)
    df.to_csv(res / "streaming_tokens.csv", index=False)

    y = df["label"].to_numpy(int)
    groups = df["id"].to_numpy()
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

    # Character-level metrics
    char_preds = df.groupby("id").apply(
        lambda g: pd.Series({
            "regime_score": g["feat_0"].mean(),
            "logit_score": g["logprob"].mean(),
            "has_hallucination": int(g["label"].sum() > 0),
        })
    )
    pd.DataFrame(results).T.to_csv(res / "streaming_metrics.csv")
    char_preds.to_csv(res / "char_level_scores.csv")
    logger.info("done: %d tokens from %d samples", len(df), len(np.unique(groups)))


if __name__ == "__main__":
    main()
