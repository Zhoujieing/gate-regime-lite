#!/usr/bin/env python
"""Build the HaluEval pair table and record data provenance."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from transformers import AutoTokenizer

from grm.config import load_cfg, work_root
from grm.data import (
    build_pairs,
    ensure_halueval,
    length_summary,
    load_halueval_records,
    save_pairs,
)
from grm.utils import save_json, set_seed, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-pairs", type=int, default=None,
                    help="number of pairs; <=0 means all matching pairs")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--subtask", default=None)
    ap.add_argument("--workdir", default=None,
                    help="experiment root for data/results; defaults to project root")
    ap.add_argument("--scan-all", action="store_true",
                    help="filter the full record pool instead of random sampling first")
    ap.add_argument("--max-length-ratio", type=float, default=None,
                    help="keep only pairs with max(len)/min(len) <= this value")
    ap.add_argument("--max-length-diff", type=int, default=None,
                    help="keep only pairs with |len(correct)-len(hallucinated)| <= this value")
    ap.add_argument("--min-common-len", type=int, default=1,
                    help="drop pairs whose common answer prefix is shorter than this")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    n_pairs = int(args.n_pairs if args.n_pairs is not None else cfg["n_pairs"])
    limit = None if n_pairs <= 0 else n_pairs
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    subtask = args.subtask or cfg.get("subtask", "qa")
    set_seed(seed)
    logger = setup_logging("s01_build_data", str(root / "results" / "logs" / "s01_build_data.log"))

    path, prov = ensure_halueval(cfg, subtask)
    records = load_halueval_records(path, subtask)
    logger.info("loaded %d unique records from %s", len(records), path)

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    pairs = build_pairs(
        records,
        tok,
        n=limit,
        seed=seed,
        max_length_ratio=args.max_length_ratio,
        max_length_diff=args.max_length_diff,
        min_common_len=args.min_common_len,
        scan_all=args.scan_all,
    )
    if limit is not None and len(pairs) < limit:
        logger.warning("requested %d pairs but built %d (filters/empty answers)", limit, len(pairs))
    if not pairs:
        raise RuntimeError("no pairs built")

    out_path = root / "data" / "processed" / "pairs.parquet"
    save_pairs(pairs, out_path)

    summary = length_summary(pairs)
    summary.update({
        "requested_pairs": "all" if limit is None else limit,
        "scan_all": bool(args.scan_all),
        "max_length_ratio": args.max_length_ratio,
        "max_length_diff": args.max_length_diff,
        "min_common_len": int(args.min_common_len),
        "seed": seed,
        "subtask": subtask,
        "pairs_path": str(out_path),
    })
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "HaluEval",
        "subtask": subtask,
        "data": prov,
        "pairs": summary,
        "config": cfg,
    }
    save_json(provenance, root / "data" / "processed" / "PROVENANCE.json")

    logger.info("length summary: %s", summary)
    print("\nDATA BUILD PASSED")
    print(f"pairs: {len(pairs)} -> {out_path}")
    print(f"length ratio median={summary['length_ratio_median']:.2f}, "
          f"p90={summary['length_ratio_p90']:.2f}, "
          f"<=2: {summary['length_ratio_le_2']}/{summary['n_pairs']}")
    print(f"common_len median={summary['common_len_median']}, "
          f"min={summary['common_len_min']}, "
          f"first-token-same={summary['first_token_same_rate']:.3f}")

    assert len(pairs) >= 1, "not enough pairs"
    assert summary["common_len_min"] >= 1, "some pair has no common prefix token"
    assert summary["n_pairs"] == len(pairs)


if __name__ == "__main__":
    main()
