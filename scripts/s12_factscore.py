#!/usr/bin/env python
"""Step 2 extended: FActScore streaming regime detection.

FActScore raw data (from dskar/FActScore) has 500 entities with prompt
text + Wikipedia full text, but no human annotations / no correct-hallucinated
pair. We construct pairs ourselves:

  - correct side    : Wikipedia first paragraph (ground-truth facts)
  - hallucinated side: model-generated biography in response to the FActScore
                       prompt (written "from memory", without looking at Wiki)

Then we run the same teacher-forcing streaming regime detection as s11 on
both sides, comparing pooled AUC.

Usage:
    python scripts/s12_factscore.py --n-pairs 60 --workdir experiments/factscore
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
from grm.utils import set_seed, gpu_info
from grm.pairs import build_chat_prefix, post_answer_slice
from grm.evaluate import group_cv_predict
from grm.stats import bootstrap_auc

LOGITS_FAMS = ["answer_logprob", "answer_entropy", "answer_top1_prob", "answer_top1_gap"]


def _make_pair(rec):
    """Construct a (correct_text, hallucinated_text) pair from one FActScore record."""
    wiki = rec.get("wikipedia_text", "").strip()
    first_para = wiki.split("\n\n")[0] if wiki else ""
    prompt = rec.get("factscore_prompt", rec.get("around_100", rec.get("hundredw_prompt", ""))).strip()
    return {
        "pair_id": f"fs-{rec['entity']}",
        "entity": rec["entity"],
        "prompt_text": prompt,
        "correct": first_para,
        "hallucinated": "",   # placeholder; filled after generation
        "wiki_full": wiki,
    }


def _generate_bio(model, tok, cfg, prompt_text, max_new_tokens=200):
    """Greedy-generate a biography from the FActScore prompt (no Wikipedia)."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    prompt_ids = torch.tensor([prefix], dtype=torch.long, device=device)
    with torch.no_grad():
        gen = model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=max_new_tokens,
            min_new_tokens=4,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )
    full_ids = gen[0]
    n_prefix = len(prefix)
    answer_ids = full_ids[n_prefix:].tolist()
    return tok.decode(answer_ids) if answer_ids else ""


def _collect_streaming(model, tok, cfg, prompt_text, answer_text, max_new_tokens=200):
    """Teacher-force the given answer through model, capture regime + logit per step."""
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
        out = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False)
    fams = ["rho_pp", "gate_open_rate", "abs_mass"]
    lids = [int(x) for x in cfg["layer_ids"]]
    nfeat = len(lids) * len(fams)
    feat_per_step = np.zeros((n_ans, nfeat), dtype=np.float64)
    for li, lid in enumerate(lids):
        arr = cap.out[lid]
        for fi, fam in enumerate(fams):
            if fam in arr:
                feat_per_step[:, li * len(fams) + fi] = np.asarray(arr[fam], dtype=np.float64)
    logits = out.logits[0, logit_sl, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(ans_ids, dtype=torch.long, device=lp.device)
    token_lp = lp.gather(1, target[:, None]).squeeze(1).float().cpu().numpy().astype(np.float64)
    return {
        "n_answer_tokens": n_ans,
        "feat_per_step": feat_per_step,
        "token_lp": token_lp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/factscore")
    ap.add_argument("--n-pairs", type=int, default=60,
                    help="number of pairs to process (<=0 means all)")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s12_factscore")
    logging.basicConfig(level=logging.INFO)
    logger.info("loaded model on %s", gpu_info())

    # Load raw FActScore data
    raw_path = root / "raw.jsonl"
    if not raw_path.exists():
        raise FileNotFoundError(f"raw FActScore data not found at {raw_path}")
    raw = [json.loads(l) for l in open(raw_path, encoding="utf-8")]
    n_pairs = len(raw) if args.n_pairs <= 0 else min(args.n_pairs, len(raw))
    recs = raw[:n_pairs]

    # Build pairs (generate hallucinated side if missing)
    pairs = [_make_pair(r) for r in recs]
    print(f"[factscore] {len(pairs)} pairs loaded from {raw_path}")
    for i, rec in enumerate(recs):
        pairs[i]["entity"] = rec["entity"]
    # Generate hallucinated bios
    print(f"\n--- Generating {len(pairs)} hallucinated biographies ---")
    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )
    for i, p in enumerate(pairs):
        if p["hallucinated"]:
            continue
        print(f"  [{i+1}/{len(pairs)}] {p['entity'][:50]}...", flush=True)
        try:
            gen = _generate_bio(model, tok, cfg, p["prompt_text"],
                                max_new_tokens=args.max_new_tokens)
            pairs[i]["hallucinated"] = gen
        except Exception as e:
            logger.warning("generation failed for %s: %s", p["pair_id"], e)
            pairs[i]["hallucinated"] = ""
    # Save generated pairs
    import json as _json
    with open(res / "pairs.jsonl", "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(_json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nwrote {res / 'pairs.jsonl'}")

    # Streaming detection
    print("\n--- Running streaming regime detection ---")
    all_rows = []
    skipped = 0
    for i, p in enumerate(pairs):
        for side, lab in (("correct", 0), ("hallucinated", 1)):
            txt = p[side]
            if not txt or len(txt) < 10:
                skipped += 1
                continue
            out = _collect_streaming(model, tok, cfg, p["prompt_text"], txt,
                                     max_new_tokens=args.max_new_tokens)
            if out is None:
                skipped += 1
                continue
            n = out["n_answer_tokens"]
            w = args.window
            for t in range(n):
                t0 = max(0, t - w)
                feat_window = out["feat_per_step"][t0:t].mean(axis=0) if t > t0 else np.zeros_like(out["feat_per_step"][0])
                row = {
                    "pair_id": p["pair_id"],
                    "label": lab,
                    "step": t,
                    "window": w,
                    "logprob": float(out["token_lp"][t]),
                    "entity": p["entity"],
                    "side": side,
                    **{f"feat_{j}": float(feat_window[j]) for j in range(len(feat_window))},
                }
                all_rows.append(row)
    if not all_rows:
        raise RuntimeError("no token rows assembled")
    df = pd.DataFrame(all_rows)
    df.to_csv(res / "streaming_tokens.csv", index=False)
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
        resm = group_cv_predict(X, y, groups, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(y, resm["oof"], groups, rounds=args.rounds, seed=args.seed)
        results[name] = {"pooled_auroc": au, "ci_lo": lo, "ci_hi": hi, "n_tokens": len(df)}
        print(f"  {name:24s} pooled_auroc={au:.4f}  CI=[{lo:.4f},{hi:.4f}]")

    # Early-tokens subset
    early = df[df["step"] <= args.window]
    print(f"\n== Early-tokens subset (first {args.window+1} tokens) ==")
    for name, cols in [("regime_stream", regime_cols),
                       ("logit_stream", logit_cols),
                       ("regime+logit_stream", regime_cols + logit_cols)]:
        X_early = early[cols].to_numpy(float)
        yy = early["label"].to_numpy(int)
        gg = early["pair_id"].to_numpy()
        resm = group_cv_predict(X_early, yy, gg, n_splits=n_splits, C=C, seed=args.seed)
        au, lo, hi = bootstrap_auc(yy, resm["oof"], gg, rounds=args.rounds, seed=args.seed)
        print(f"  {name:24s} pooled_auroc={au:.4f}  CI=[{lo:.4f},{hi:.4f}]")

    pd.DataFrame(results).T.to_csv(res / "streaming_metrics.csv")
    logger.info("done: %d tokens from %d pairs, %d skipped (empty)",
                len(df), len(np.unique(groups)), skipped)


if __name__ == "__main__":
    import json
    main()
