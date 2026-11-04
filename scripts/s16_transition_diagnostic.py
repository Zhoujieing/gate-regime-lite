#!/usr/bin/env python
"""Exploratory pooled transition-count comparison; no causal attribution."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from grm.config import load_cfg, work_root, project_root
from grm.run_store import RunStore, file_hash, source_hashes, atomic_json
from grm.transitions import RHO_NAMES, dominant_regimes, transition_counts, transition_matrix, joint_transition_kl
_build_transition_matrix = transition_matrix
_kl_divergence = joint_transition_kl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--workdir", default="experiments/length_matched")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    manifest_path = root/"data/processed/manifest.parquet"
    manifest = pd.read_parquet(manifest_path)
    shards = [Path(x) for x in manifest.path]
    shards = [x if x.is_absolute() else root/x for x in shards]
    store = RunStore(root/"results/transition_v2", {"protocol": "pooled_transition_counts_v2",
        "cfg": cfg, "manifest_sha256": file_hash(manifest_path),
        "shards_sha256": {str(x): file_hash(x) for x in shards}, "sources": source_hashes(project_root())})
    counts = {int(lid): {s: np.zeros((4,4), dtype=np.int64) for s in ["correct", "hallucinated"]} for lid in cfg["layer_ids"]}
    for i, shard in enumerate(shards):
        with np.load(shard) as data:
            for lid in counts:
                for side in counts[lid]:
                    rho = np.stack([data[f"{side}__tok__L{lid}_{r}"] for r in RHO_NAMES], axis=1)
                    counts[lid][side] += transition_counts(dominant_regimes(rho))
        store.status("running", completed=i+1, total=len(shards))
    rows = []
    for lid, sides in counts.items():
        c, h = sides["correct"], sides["hallucinated"]
        rows.append({"layer": lid, "joint_kl": joint_transition_kl(c,h),
            "correct_np_departures": int(c[2].sum()), "halluc_np_departures": int(h[2].sum()),
            "correct_np_self_loop": c[2,2]/c[2].sum() if c[2].sum() else np.nan,
            "halluc_np_self_loop": h[2,2]/h[2].sum() if h[2].sum() else np.nan,
            "scope": "pooled_counts_token_weighted_exploratory"})
    pd.DataFrame(rows).to_csv(store.root/"transition_diagnostic.csv", index=False)
    atomic_json(store.root/"counts.json", counts)
    store.status("complete", completed=len(shards))


if __name__ == "__main__":
    main()
