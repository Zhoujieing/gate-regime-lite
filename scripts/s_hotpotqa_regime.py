#!/usr/bin/env python3
"""HotpotQA regime analysis — single-record mode (no pairing needed).

Adapted from s18_regime_monitor.py / s23_semantic_drift.py.
Each record has: input_ids (full seq), response_start, response_end, label.
We extract prompt=ids[:response_start], answer=ids[response_start:response_end].
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grm.config import load_cfg, work_root
from grm.measurements import measure_sequence
from grm.model_io import load_model
from grm.run_store import RunStore


def decode_ids(tok, ids):
    return tok.decode(ids, skip_special_tokens=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen25_7b.json")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--n-pairs", type=int, default=0,
                    help="0 means all; per-type cap when positive")
    ap.add_argument("--max-new", type=int, default=50)
    ap.add_argument("--head-k", type=int, default=3)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--np-loop-thresh", type=float, default=0.20)
    ap.add_argument("--warning-threshold", type=int, default=1)
    ap.add_argument("--subtask", default="qa")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    store = RunStore(root / "results", "hotpotqa")

    print(f"Loading model: {cfg['model_name']}")
    model, tok = load_model(cfg)

    # Load HotpotQA data
    data_dir = Path(cfg.get("hotpotqa_path",
                "/home/wyj/test/ICR-prob/outputs/hotpot_repo_v1_20261025_172356"))
    with open(data_dir / "records.jsonl") as f:
        recs = [json.loads(l) for l in f]
    with open(data_dir / "labels.jsonl") as f:
        labs = [json.loads(l) for l in f]
    lab_by_id = {l["id"]: l for l in labs}

    # Filter by split if needed
    split = cfg.get("hotpotqa_split", "test")
    if split:
        recs = [r for r in recs if r.get("split") == split]
        ids_set = {r["id"] for r in recs}
        recs = [r for r in recs if r["id"] in ids_set]
        labs = [lab_by_id[r["id"]] for r in recs]

    print(f"Records: {len(recs)}, split={split}")

    # Sort by id
    pairs = []
    for r, l in zip(recs, labs):
        prompt_ids = r["input_ids"][:r["response_start"]]
        ans_ids = r["input_ids"][r["response_start"]:r["response_end"]]
        if not ans_ids:
            continue
        pair_id = f"hotpot-{r['id']}"
        pairs.append({
            "pair_id": pair_id,
            "prompt": decode_ids(tok, prompt_ids),
            "answer_text": decode_ids(tok, ans_ids),
            "answer_type": "correct" if l["label"] == 0 else "halluc",
            "n_tokens": len(ans_ids),
            "source_id": r["source_id"],
        })

    print(f"Valid pairs: {len(pairs)}")
    n_corr = sum(1 for p in pairs if p["answer_type"] == "correct")
    n_hall = sum(1 for p in pairs if p["answer_type"] == "halluc")
    print(f"  correct={n_corr}, halluc={n_hall}")

    # Cap if requested
    if args.n_pairs > 0:
        kept = []
        cnt = {"correct": 0, "halluc": 0}
        for p in pairs:
            if cnt[p["answer_type"]] < args.n_pairs:
                kept.append(p)
                cnt[p["answer_type"]] += 1
        pairs = kept
        print(f"After cap: {len(pairs)}")

    records, failures = [], []
    todo = [p for p in pairs if store.load(p["pair_id"]) is None]
    print(f"To process: {len(todo)} / {len(pairs)}")

    t0 = time.time()
    for i, pair in enumerate(pairs):
        key = pair["pair_id"]
        if store.load(key) is not None:
            cached = store.load(key)
            records.append(cached)
            continue
        try:
            feature, trace = measure_sequence(
                model, tok, cfg,
                pair["prompt"], pair["answer_text"],
                max_new=args.max_new,
                attention=False,
                semantic=True,
                regimes=True,
                head_k=args.head_k,
                window=args.window,
                threshold=args.np_loop_thresh,
            )
            row = {"features": {**feature, "pair_id": key, "answer_type": pair["answer_type"],
                                "n_tokens_raw": pair["n_tokens"],
                                "source_id": pair["source_id"]},
                   "trace": trace}
            records.append(row)
            store.save(key, row)
        except Exception as exc:
            failures.append({"pair_id": key, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  FAIL [{key}]: {exc}", file=sys.stderr, flush=True)

        if (i + 1) % 500 == 0 or i == len(pairs) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(pairs) - i - 1) / rate if rate > 0 else 0
            print(f"[{i+1}/{len(pairs)}] {key} saved/reused "
                  f"({rate:.1f}/s, ETA {eta:.0f}s)", flush=True)

    frame = pd.DataFrame([r["features"] for r in records])
    frame.to_csv(store.root / "features.csv", index=False)
    if failures:
        with open(store.root / "failures.json", "w") as f:
            json.dump(failures, f, indent=2)
    print(f"\nDone. {len(records)} records, {len(failures)} failures.")
    print(f"Output: {store.root}")

    # Quick summary
    for label in ["correct", "halluc"]:
        sub = frame[frame["answer_type"] == label]
        print(f"\n  {label}: n={len(sub)}")
        for col in ["rho_pp", "rho_pn", "rho_np", "rho_nn", "np_self_loop",
                     "logprob_mean", "cosine_sim_mean", "norm_trend"]:
            if col in sub.columns:
                vals = pd.to_numeric(sub[col], errors="coerce")
                print(f"    {col}: mean={vals.mean():.4f}  std={vals.std():.4f}")


if __name__ == "__main__":
    main()
