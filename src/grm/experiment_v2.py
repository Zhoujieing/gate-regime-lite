"""Versioned, pair-atomic extraction shared by the repaired entry points."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from grm.analysis_v2 import evaluate_frame
from grm.config import load_cfg, project_root, work_root
from grm.data_v2 import load_pairs
from grm.measurements import PROTOCOL, measure_sequence
from grm.model_io import load_model
from grm.run_store import RunStore, atomic_json, file_hash, source_hashes
from grm.transitions import first_divergence
from grm.utils import package_versions, set_seed


def model_identity(cfg):
    path = Path(cfg["model_name"])
    if not path.is_dir():
        raise ValueError("v2 requires a local pinned model directory")
    return {"path": str(path.resolve()),
            "metadata_sha256": {p.name: file_hash(p) for p in sorted(path.glob("*.json"))},
            "weight_files": [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                             for p in sorted(path.glob("*.safetensors"))],
            "note": "weight identity uses filename/size/mtime; full weight hashing is not claimed"}


def parser(task):
    p = argparse.ArgumentParser(description=f"{task}: {PROTOCOL}; new outputs never overwrite legacy results")
    p.add_argument("--config")
    p.add_argument("--workdir", default=f"experiments/{task}_v2")
    p.add_argument("--subtask", choices=["qa", "dialogue", "summarization"], default="qa")
    p.add_argument("--n-pairs", type=int, default=20)
    p.add_argument("--max-new", "--max-new-tokens", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-id", default="2")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--layers", help="comma separated, otherwise config layer_ids")
    p.add_argument("--head-k", type=int, default=3)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--np-loop-thresh", type=float, default=.20)
    p.add_argument("--warning-threshold", "--threshold", dest="warning_threshold", type=int, default=1)
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--analyze-only", action="store_true", help="use this run's validated checkpoints; never load model")
    p.add_argument("--onsets", help="independent JSONL: pair_id, answer_type, onset_token (0-based answer token)")
    return p


def main(task="integration"):
    args = parser(task).parse_args()
    if args.max_new < 1 or args.head_k < 1 or args.rounds < 1 or args.warning_threshold < 1:
        raise ValueError("positive max-new, head-k and rounds required")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    cfg = load_cfg(args.config)
    if args.device:
        cfg["device"] = args.device
    if args.layers:
        cfg["layer_ids"] = [int(x) for x in args.layers.split(",")]
    attention = task in {"attention", "integration"}
    cfg["attn_implementation"] = "eager" if attention else "sdpa"
    pairs, data_path = load_pairs(cfg, args.subtask, args.n_pairs)
    root = work_root(cfg, args.workdir)
    identity = {"protocol": PROTOCOL, "task": task, "cfg": cfg,
                "arguments": {k: v for k, v in vars(args).items() if k not in {"analyze_only", "rounds"}},
                "data_sha256": file_hash(data_path), "model": model_identity(cfg),
                "sources": source_hashes(project_root()), "packages": package_versions(),
                "onsets_sha256": file_hash(args.onsets) if args.onsets else None}
    store = RunStore(root/"results", identity)
    set_seed(args.seed)
    failures, records, generated_records = [], [], []
    todo = [p for p in pairs if store.load(p["pair_id"]) is None]
    model = tok = None
    if todo and not args.analyze_only:
        store.status("loading_model", pending=len(todo), total=len(pairs))
        model, tok = load_model(cfg)
    for i, pair in enumerate(pairs):
        key = pair["pair_id"]
        store.status("running", completed=i, total=len(pairs), current=key, failed=len(failures))
        cached = store.load(key)
        if cached is None:
            if args.analyze_only:
                failures.append({"pair_id": key, "error": "missing checkpoint"})
                continue
            try:
                pair_rows = []
                for side, label in (("correct", "correct"), ("hallucinated", "halluc")):
                    feature, trace = measure_sequence(model, tok, cfg, pair["prompt"], pair[side],
                        args.max_new, attention=attention, semantic=task not in {"monitor", "temporal"},
                        regimes=task != "attention", head_k=args.head_k, window=args.window,
                        threshold=args.np_loop_thresh)
                    pair_rows.append({"features": {**feature, "pair_id": key, "answer_type": label}, "trace": trace})
                cached = {"pair_id": key, "rows": pair_rows}
                if task == "online_vs_offline":
                    from grm.generation import generate_with_monitor
                    generated = generate_with_monitor(model, tok, cfg, pair["prompt"], args.max_new,
                        temperature=0, monitor=False, seed=args.seed+i)
                    if generated["text"]:
                        feature, trace = measure_sequence(model, tok, cfg, pair["prompt"], generated["text"], args.max_new,
                            head_k=args.head_k, window=args.window, threshold=args.np_loop_thresh)
                        cached["generated"] = {"features": {**feature, "pair_id": key, "factuality_label": None},
                                               "generation": generated, "trace": trace}
                    else:
                        cached["generated"] = {"features": {"pair_id": key, "factuality_label": None, "empty_generation": True},
                                               "generation": generated}
                store.save(key, cached)
            except Exception as exc:
                failures.append({"pair_id": key, "error": f"{type(exc).__name__}: {exc}"})
                atomic_json(store.root/"failures.json", failures)
                print(f"ERROR {key}: {exc}", flush=True)
                continue
        records.extend(cached["rows"])
        if "generated" in cached:
            generated_records.append(cached["generated"]["features"])
        print(f"[{i+1}/{len(pairs)}] {key} saved/reused", flush=True)
    if not records:
        store.status("failed", failed=len(failures), total=len(pairs))
        raise RuntimeError("no complete pairs; see failures.json")
    frame = pd.DataFrame([r["features"] for r in records])
    frame.to_csv(store.root/"features.csv", index=False)
    if "warning_count" in frame:
        monitor_operating_points(frame, args.warning_threshold).to_csv(store.root/"monitor_operating_points.csv", index=False)
    if generated_records:
        pd.DataFrame(generated_records).to_csv(store.root/"unverified_generated_features.csv", index=False)
        atomic_json(store.root/"generation_scope.json", {"factuality_verified": False,
            "claim": "distribution comparison only; similarity to labelled examples does not validate hallucination detection"})
    if task == "temporal":
        temporal_rows = []
        for pair in pairs:
            cached = store.load(pair["pair_id"])
            if cached is None:
                continue
            c, h = [r["trace"]["monitor"] for r in cached["rows"]]
            temporal_rows.append({"pair_id": pair["pair_id"],
                "first_state_difference": first_divergence(
                    [np.nan if x < 0 else x for x in c["dom_regime_seq"]],
                    [np.nan if x < 0 else x for x in h["dom_regime_seq"]]),
                "first_loop_difference": first_divergence(c["np_loop_seq"], h["np_loop_seq"]),
                "status": "descriptive_post_token_difference_not_error_onset"})
        pd.DataFrame(temporal_rows).to_csv(store.root/"pair_results.csv", index=False)
        atomic_json(store.root/"temporal_scope.json", {"granger_performed": False,
            "reason": "no justified factual-error time series; regime-derived onset is prohibited"})
    if args.onsets:
        annotate_onsets(records, args.onsets, store.root)
    store.status("analyzing", completed=len(records)//2, total=len(pairs), failed=len(failures))
    evaluate_frame(frame, store.root/"evaluation", args.seed, args.rounds)
    atomic_json(store.root/"failures.json", failures)
    store.status("complete_with_errors" if failures else "complete", completed=len(records)//2,
                 failed=len(failures), total=len(pairs))
    if failures:
        raise RuntimeError(f"{len(failures)} pairs failed; run is incomplete, see failures.json")


def monitor_operating_points(frame, warning_threshold=1):
    """Fixed thresholds, with explicit observation coverage and length cohorts."""
    if warning_threshold < 1:
        raise ValueError("warning threshold must be positive")
    pivot = frame.pivot(index="pair_id", columns="answer_type", values="n_tokens")
    exact = pivot.index[pivot.correct == pivot.halluc]
    rows = []
    for name, sub in [("all", frame), ("length_exact", frame[frame.pair_id.isin(exact)])]:
        for label, group in sub.groupby("answer_type"):
            rows.append({"cohort": name, "answer_type": label, "n": len(group),
                "warning_threshold": warning_threshold,
                "alarm_rate": float(group.warning_count.ge(warning_threshold).mean()),
                "eligible_sequence_fraction": float(group.eligible_windows.gt(0).mean()),
                "scope": "descriptive_answer_label; unobserved_windows_cannot_alarm; not_error_onset"})
    return pd.DataFrame(rows)


def annotate_onsets(records, path, output):
    annotations = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    index = {}
    for a in annotations:
        key = (a["pair_id"], a["answer_type"])
        if key in index:
            raise ValueError("duplicate independent onset annotation")
        if a["onset_token"] is not None and (not isinstance(a["onset_token"], int) or a["onset_token"] < 0):
            raise ValueError("onset_token must be a nonnegative integer or null")
        if not a.get("annotation_source"):
            raise ValueError("independent onset annotations require annotation_source provenance")
        index[key] = a["onset_token"]
    rows = []
    for r in records:
        f = r["features"]
        key = (f["pair_id"], f["answer_type"])
        if key not in index:
            continue
        onset, warning = index[key], f.get("first_warning_token")
        observed = onset is not None and onset < f["n_tokens"]
        rows.append({"pair_id": key[0], "answer_type": key[1], "onset_token": onset,
            "first_warning_token": warning,
            "lead_tokens": onset-warning if observed and warning is not None else None,
            "onset_observed": observed,
            "warning_on_annotated_error_free_answer": onset is None and warning is not None,
            "scope": "post_token_monitor; independent annotations required"})
    pd.DataFrame(rows).to_csv(Path(output)/"independent_onset_comparison.csv", index=False)
