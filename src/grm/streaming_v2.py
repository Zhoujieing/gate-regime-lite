"""Teacher-forced, causally available token features with explicit label scope."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from grm.config import load_cfg, project_root, work_root
from grm.data_v2 import load_pairs
from grm.evaluate import group_cv_predict
from grm.experiment_v2 import model_identity
from grm.hooks import RegimeCapture
from grm.model_io import load_model, model_device
from grm.pairs import build_chat_prefix
from grm.run_store import RunStore, atomic_json, file_hash, source_hashes
from grm.stats import bootstrap_auc, paired_bootstrap_auc_delta
from grm.transitions import RHO_NAMES
from grm.utils import package_versions, set_seed


def span_token_labels(offsets, spans, text_length):
    for a, b in spans:
        if not 0 <= a < b <= text_length:
            raise ValueError("invalid character span")
    return [int(any(a < end and b > start for a, b in spans)) if end > start else None
            for start, end in offsets]


def collect_tokens(model, tok, cfg, prompt, answer, max_tokens=200, window=3):
    if window < 1:
        raise ValueError("window must be positive")
    prefix = build_chat_prefix(tok, prompt, cfg.get("system_prompt", ""))
    encoded = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    ans, offsets = encoded["input_ids"][:max_tokens], encoded["offset_mapping"][:max_tokens]
    if not ans:
        raise ValueError("empty answer")
    ids = torch.tensor([prefix+ans], device=model_device(model), dtype=torch.long)
    if ids.shape[1] > min(int(cfg.get("max_length", model.config.max_position_embeddings)), model.config.max_position_embeddings):
        raise ValueError("sequence exceeds context limit; no silent prompt truncation")
    p, n = len(prefix), len(ans)
    with torch.inference_mode(), RegimeCapture(model, cfg["layer_ids"], sl=slice(p, p+n), save_topk=False) as cap:
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    lp = out.logits[0, p-1:p+n-1].float().log_softmax(-1)
    probabilities = lp.exp()
    target = torch.tensor(ans, device=lp.device)
    target_lp = lp.gather(-1, target[:, None]).squeeze(-1).cpu().numpy()
    entropy = -(probabilities*lp).sum(-1).cpu().numpy()
    top1 = probabilities.max(-1).values.cpu().numpy()
    gap = lp.topk(2, dim=-1).values.diff(dim=-1).abs().squeeze(-1).cpu().numpy()
    rows = []
    for t in range(n):
        row = {"step": t, "log_step": float(np.log1p(t)), "logprob": float(target_lp[t]),
               "entropy": float(entropy[t]), "top1_prob": float(top1[t]), "logit_gap": float(gap[t]),
               "char_start": int(offsets[t][0]), "char_end": int(offsets[t][1])}
        for lid in cfg["layer_ids"]:
            for name in [*RHO_NAMES, "abs_mass"]:
                a = cap.out[lid][name].numpy()
                # Only earlier answer states are used to detect token t.
                row[f"L{lid}_{name}"] = float(a[max(0, t-window):t].mean()) if t else float("nan")
        rows.append(row)
    return rows, offsets


def evaluate_tokens(frame, output, seed, rounds, scope):
    if frame.empty or frame.label.nunique() != 2 or frame.pair_id.nunique() < 5:
        raise ValueError("token evaluation requires two classes and >=5 groups")
    y, groups = frame.label.to_numpy(int), frame.pair_id.to_numpy()
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(frame, y, groups))
    regime = [c for c in frame if any(c.endswith("_"+r) for r in RHO_NAMES)]
    mass = [c for c in frame if c.endswith("_abs_mass")]
    logits = ["logprob", "entropy", "top1_prob", "logit_gap"]
    position = ["log_step"]
    families = {"position": position, "logit": logits+position, "activation": mass+position,
                "regime": regime+position, "baseline": logits+mass+position,
                "baseline+regime": logits+mass+position+regime}
    preds, metric_rows = {}, []
    oof = frame[["pair_id", "label", "step", "char_start", "char_end"]].copy()
    for name, cols in families.items():
        r = group_cv_predict(frame[cols].to_numpy(float), y, groups, splits=splits, seed=seed)
        preds[name] = r["oof"]
        oof[name], oof["fold"] = r["oof"], r["fold_id"]
        au, lo, hi = bootstrap_auc(y, r["oof"], groups, rounds, seed)
        metric_rows.append({"model": name, "auroc": au, "ci_lo": lo, "ci_hi": hi,
                            "n_tokens": len(frame), "n_groups": len(np.unique(groups)), "label_scope": scope})
    delta, lo, hi = paired_bootstrap_auc_delta(y, preds["baseline"], preds["baseline+regime"], groups, rounds, seed)
    pd.DataFrame(metric_rows).to_csv(output/"streaming_metrics.csv", index=False)
    oof.to_csv(output/"oof_predictions.csv", index=False)
    atomic_json(output/"evaluation.json", {"feature_groups": families, "label_scope": scope,
        "bootstrap_rounds": rounds, "seed": seed, "alignment": "past_post_answer_states_and_current_token_logprob",
        "delta_regime_vs_strong_baseline": {"delta": delta, "ci_lo": lo, "ci_hi": hi},
        "scope": "teacher_forced_detection; free_generation_prevention_not_validated"})


def main(dataset="qa"):
    ap = argparse.ArgumentParser(description="Protocol v2 teacher-forced token detection; label scope is explicit")
    ap.add_argument("--config")
    ap.add_argument("--workdir", default=f"experiments/streaming_{dataset}_v2")
    ap.add_argument("--subtask", choices=["qa", "dialogue", "summarization"], default="qa")
    ap.add_argument("--n-pairs", "--n-samples", dest="n_pairs", type=int, default=20)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--gpu-id", default="2")
    ap.add_argument("--data", help="Mu-SHROOM JSONL or independently annotated paired factuality JSONL")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.n_pairs < 0 or args.max_new_tokens < 1 or args.rounds < 1:
        raise ValueError("invalid limits")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    cfg = load_cfg(args.config)
    set_seed(args.seed)
    if dataset == "factscore":
        if not args.data:
            raise ValueError("FActScore requires --data with independently verified correct/hallucinated pairs and label_source; model-generated != hallucinated")
        path = Path(args.data)
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()][:args.n_pairs or None]
        for r in records:
            if not all(r.get(k) for k in ["pair_id", "prompt", "correct", "hallucinated", "label_source"]):
                raise ValueError("missing independently annotated pair fields or label_source")
        scope = "independently_annotated_answer_label_not_token_onset"
    elif dataset == "mushroom":
        if not args.data:
            raise ValueError("--data must point to the Mu-SHROOM JSONL")
        path = Path(args.data)
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()][:args.n_pairs or None]
        scope = "token_overlap_with_independent_character_spans"
    else:
        records, path = load_pairs(cfg, args.subtask if dataset == "halueval" else "qa", args.n_pairs)
        scope = "answer_label_broadcast_to_tokens_not_error_onset"
    keys = [str(r.get("pair_id", r.get("id"))) for r in records]
    if len(set(keys)) != len(keys) or not records or any(k == "None" for k in keys):
        raise ValueError("empty dataset or duplicate/missing record identity")
    store = RunStore(work_root(cfg, args.workdir)/"results", {"protocol": "streaming_v2", "cfg": cfg,
        "args": {k:v for k,v in vars(args).items() if k != "analyze_only"}, "label_scope": scope,
        "data_sha256": file_hash(path), "sources": source_hashes(project_root()),
        "model": model_identity(cfg), "packages": package_versions()})
    todo = [k for k in keys if store.load(k) is None]
    model = tok = None
    if todo and not args.analyze_only:
        store.status("loading_model", pending=len(todo))
        model, tok = load_model(cfg)
        if not tok.is_fast:
            raise ValueError("fast tokenizer offset_mapping is required")
    all_rows, failures = [], []
    for i, (key, rec) in enumerate(zip(keys, records)):
        store.status("running", completed=i, total=len(records), current=key)
        cached = store.load(key)
        if cached is None:
            try:
                if args.analyze_only:
                    raise ValueError("missing checkpoint")
                assembled = []
                sides = [(rec["model_output_text"], None)] if dataset == "mushroom" else [(rec["correct"], 0), (rec["hallucinated"], 1)]
                for answer, label in sides:
                    prompt = rec["model_input"] if dataset == "mushroom" else rec["prompt"]
                    rows, offsets = collect_tokens(model, tok, cfg, prompt, answer, args.max_new_tokens, args.window)
                    labels = span_token_labels(offsets, rec["hard_labels"], len(answer)) if dataset == "mushroom" else [label]*len(rows)
                    for row, lab in zip(rows, labels):
                        if lab is not None:
                            assembled.append({**row, "pair_id": key, "label": lab,
                                              "label_scope": scope, "side": label})
                cached = {"rows": assembled}
                store.save(key, cached)
            except Exception as exc:
                failures.append({"pair_id": key, "error": f"{type(exc).__name__}: {exc}"})
                atomic_json(store.root/"failures.json", failures)
                print(f"ERROR {key}: {exc}", flush=True)
                continue
        all_rows.extend(cached["rows"])
        print(f"[{i+1}/{len(records)}] {key} saved/reused", flush=True)
    frame = pd.DataFrame(all_rows)
    frame.to_csv(store.root/"streaming_tokens.csv", index=False)
    store.status("analyzing", completed=len(records)-len(failures), failed=len(failures))
    evaluate_tokens(frame, store.root, args.seed, args.rounds, scope)
    if dataset == "mushroom":
        evaluate_characters(records, pd.read_csv(store.root/"oof_predictions.csv"), store.root, args.rounds, args.seed)
    atomic_json(store.root/"failures.json", failures)
    store.status("complete_with_errors" if failures else "complete", completed=len(records)-len(failures), failed=len(failures))
    if failures:
        raise RuntimeError("incomplete streaming run")


def evaluate_characters(records, oof, output, rounds=200, seed=0):
    scored, coverage = [], []
    for rec in records:
        text = rec["model_output_text"]
        sub = oof[oof.pair_id.astype(str) == str(rec["id"])]
        scores, count = np.zeros(len(text)), np.zeros(len(text))
        labels = np.zeros(len(text), dtype=int)
        for a, b in rec["hard_labels"]:
            labels[a:b] = 1
        for _, row in sub.iterrows():
            start, end = int(row.char_start), int(row.char_end)
            scores[start:end] += row["baseline+regime"]
            count[start:end] += 1
        valid = count > 0
        for pos in np.flatnonzero(valid):
            scored.append({"pair_id": str(rec["id"]), "char_position": int(pos), "label": int(labels[pos]), "oof_score": scores[pos]/count[pos]})
        coverage.append({"id": str(rec["id"]), "total_characters": len(text), "scored_characters": int(valid.sum())})
    frame = pd.DataFrame(scored)
    frame.to_csv(output/"character_oof_scores.csv", index=False)
    pd.DataFrame(coverage).to_csv(output/"character_coverage.csv", index=False)
    au, lo, hi = bootstrap_auc(frame.label, frame.oof_score, frame.pair_id, rounds, seed)
    atomic_json(output/"character_metrics.json", {"auroc": au, "ci_lo": lo, "ci_hi": hi,
        "scope": "character_labels_with_token_OOF_scores; overlapping token offsets averaged; unscored characters excluded"})
