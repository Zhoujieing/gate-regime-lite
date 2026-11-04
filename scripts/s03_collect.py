#!/usr/bin/env python
"""Collect teacher-forcing regime features for HaluEval pairs.

Each pair produces one ``.npz`` file containing:

* aggregated answer-level features for the correct and hallucinated answers
* token-level feature arrays for both answers
* top-k positive/negative neuron indices and values for the first
  ``topk_positions`` post-answer positions

The manifest is written atomically every ``--shard-size`` pairs, and restart
skips pair ids already present in the manifest.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.aggregate import aggregate_token_features
from grm.config import load_cfg, work_root
from grm.data import load_pairs
from grm.features import token_features
from grm.hooks import RegimeCapture
from grm.model_io import load_model, model_device
from grm.pairs import answer_logit_slice, build_pair_sequences, post_answer_slice
from grm.utils import gpu_info, package_versions, save_json, set_seed, setup_logging
from grm.run_store import RunStore, file_hash, source_hashes


def _atomic_save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _atomic_write_manifest(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _collect_side(
    model,
    tok,
    cfg,
    ids: torch.Tensor,
    answer_ids: List[int],
    ans_start: int,
    common_len: int,
    prefix: str,
) -> Dict[str, Any]:
    device = model_device(model)
    ans_len = len(answer_ids)
    sl = post_answer_slice(ans_start, ans_len)
    logit_sl = answer_logit_slice(ans_start, ans_len)
    with torch.no_grad(), RegimeCapture(
        model,
        cfg["layer_ids"],
        sl=sl,
        topk=int(cfg["topk_neurons"]),
        check=True,
        save_topk=bool(cfg.get("save_topk", True)),
        topk_positions=int(cfg.get("topk_positions", 32)),
    ) as cap:
        outs = model(
            input_ids=ids.to(device),
            attention_mask=torch.ones_like(ids).to(device),
            use_cache=False,
        )
    logits = outs.logits[0]
    tok_feats = token_features(cap.out, logits, answer_ids, ans_start)
    agg = aggregate_token_features(
        tok_feats,
        common_len=common_len,
        head_len=int(cfg.get("head_len", 10)),
    )

    arrays: Dict[str, np.ndarray] = {}
    for name, arr in tok_feats.items():
        arrays[f"{prefix}__tok__{name}"] = np.asarray(arr, dtype=np.float32)
    for lid, rec in cap.out.items():
        for name in ("topk_pos_idx", "topk_pos_val", "topk_neg_idx", "topk_neg_val"):
            if name in rec:
                arrays[f"{prefix}__{name}__L{lid}"] = rec[name].numpy()

    del outs, logits
    return {"agg": agg, "arrays": arrays, "ans_len": ans_len}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only collect the first N pairs")
    ap.add_argument("--shard-size", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workdir", default=None,
                    help="experiment root for data/results; defaults to project root")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    set_seed(cfg["seed"])
    logger = setup_logging("s03_collect", str(root / "results" / "logs" / "s03_collect.log"))

    pairs_df = load_pairs(root / "data" / "processed" / "pairs.parquet")
    pairs = pairs_df.to_dict(orient="records")
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        raise RuntimeError("no pairs to collect")

    manifest_path = root / "data" / "processed" / "manifest.parquet"
    protocol_dir = root / "data" / "capture_v2"
    if manifest_path.exists() and not (protocol_dir / "manifest.json").exists():
        raise ValueError("Legacy activation manifest: do not append v2 capture to it. Build pairs in a new --workdir.")
    protocol = RunStore(protocol_dir, {"capture": "actual_gate_up_down_input_v2", "cfg": cfg,
        "pairs_sha256": file_hash(root / "data" / "processed" / "pairs.parquet"),
        "sources": source_hashes(PROJECT_ROOT)})
    shards_dir = root / "data" / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    existing = pd.DataFrame()
    done_ids = set()
    if manifest_path.exists() and not args.overwrite:
        existing = pd.read_parquet(manifest_path)
        done_ids = set(existing["pair_id"].astype(str))
        logger.info("resume: %d pairs already in manifest", len(done_ids))

    model, tok = load_model(cfg)
    logger.info("model device: %s", model_device(model))

    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for idx, pair in enumerate(tqdm(pairs, desc="collect")):
        pair_id = str(pair["pair_id"])
        if pair_id in done_ids:
            continue
        try:
            seq = build_pair_sequences(
                tok,
                pair["prompt_text"],
                pair["correct"],
                pair["hallucinated"],
                cfg["system_prompt"],
            )
        except Exception as exc:
            logger.warning("pair %s: sequence construction failed: %s", pair_id, exc)
            skipped.append({"pair_id": pair_id, "reason": f"sequence: {exc}"})
            continue

        seq_len_c = int(seq["ids_correct"].shape[1])
        seq_len_h = int(seq["ids_hallucinated"].shape[1])
        seq_len = max(seq_len_c, seq_len_h)
        if seq_len > int(cfg["max_length"]):
            logger.warning(
                "pair %s: sequence lengths correct=%d hallucinated=%d > max_length=%d; skipping",
                pair_id, seq_len_c, seq_len_h, int(cfg["max_length"]),
            )
            skipped.append({
                "pair_id": pair_id,
                "reason": f"too_long:correct={seq_len_c},hallucinated={seq_len_h}",
            })
            continue

        arrays: Dict[str, np.ndarray] = {}
        try:
            left = _collect_side(
                model, tok, cfg, seq["ids_correct"],
                seq["answer_ids_correct"], seq["ans_start"],
                int(pair["common_len"]), "correct",
            )
            right = _collect_side(
                model, tok, cfg, seq["ids_hallucinated"],
                seq["answer_ids_hallucinated"], seq["ans_start"],
                int(pair["common_len"]), "hallucinated",
            )
        except Exception as exc:
            logger.exception("pair %s: collection failed: %s", pair_id, exc)
            skipped.append({"pair_id": pair_id, "reason": f"collect: {exc}"})
            continue

        arrays.update(left["arrays"])
        arrays.update(right["arrays"])
        agg_names = sorted(left["agg"].keys())
        if sorted(right["agg"].keys()) != agg_names:
            raise AssertionError("correct/hallucinated aggregation keys differ")
        arrays["agg_names"] = np.asarray(agg_names)
        arrays["agg_values_correct"] = np.asarray(
            [left["agg"][k] for k in agg_names], dtype=np.float32
        )
        arrays["agg_values_hallucinated"] = np.asarray(
            [right["agg"][k] for k in agg_names], dtype=np.float32
        )
        arrays["meta_ans_start"] = np.asarray([seq["ans_start"]], dtype=np.int32)
        arrays["meta_len_correct"] = np.asarray([left["ans_len"]], dtype=np.int32)
        arrays["meta_len_hallucinated"] = np.asarray([right["ans_len"]], dtype=np.int32)
        arrays["meta_common_len"] = np.asarray([pair["common_len"]], dtype=np.int32)
        arrays["meta_length_ratio"] = np.asarray([pair["length_ratio"]], dtype=np.float32)

        npz_path = shards_dir / f"{pair_id}.npz"
        _atomic_save_npz(npz_path, arrays)

        rows.append({
            "pair_id": pair_id,
            "subtask": pair.get("subtask", cfg.get("subtask", "qa")),
            "path": str(npz_path),
            "ans_start": int(seq["ans_start"]),
            "len_correct": int(left["ans_len"]),
            "len_hallucinated": int(right["ans_len"]),
            "common_len": int(pair["common_len"]),
            "length_ratio": float(pair["length_ratio"]),
            "status": "ok",
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        done_ids.add(pair_id)

        if len(rows) % max(1, int(args.shard_size)) == 0:
            combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
            combined = combined.drop_duplicates(subset=["pair_id"], keep="last")
            _atomic_write_manifest(combined, manifest_path)
            logger.info("manifest updated: %d rows", len(combined))

    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True) if (len(existing) or rows) else pd.DataFrame()
    if len(combined):
        combined = combined.drop_duplicates(subset=["pair_id"], keep="last")
        _atomic_write_manifest(combined, manifest_path)

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "versions": package_versions(),
        "gpu": gpu_info(),
        "n_pairs_requested": len(pairs),
        "n_pairs_collected_this_run": len(rows),
        "n_pairs_in_manifest": int(len(combined)) if len(combined) else 0,
        "n_sequences": int(len(combined) * 2) if len(combined) else 0,
        "skipped": skipped,
    }
    save_json(meta, root / "results" / "run_meta.json")

    logger.info("collection done: %d pairs this run, %d in manifest", len(rows), meta["n_pairs_in_manifest"])
    protocol.status("complete_with_errors" if skipped else "complete", collected=len(rows), skipped=len(skipped))
    print("\nCOLLECT INCOMPLETE" if skipped else "\nCOLLECT PASSED")
    print(f"pairs this run: {len(rows)}")
    print(f"pairs in manifest: {meta['n_pairs_in_manifest']}")
    print(f"sequences: {meta['n_sequences']}")
    if skipped:
        print(f"skipped: {len(skipped)} (see results/run_meta.json)")

    if len(combined) == 0:
        raise RuntimeError("no pairs collected")
    # Sanity: all collected npz files exist and contain both sides.
    for path in combined["path"].head(min(5, len(combined))):
        with np.load(path) as z:
            assert "agg_values_correct" in z and "agg_values_hallucinated" in z
            assert z["agg_values_correct"].shape == z["agg_values_hallucinated"].shape
    if skipped:
        raise RuntimeError("collection has skipped pairs; see run_meta.json")


if __name__ == "__main__":
    main()
