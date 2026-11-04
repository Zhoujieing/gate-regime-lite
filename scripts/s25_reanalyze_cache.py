#!/usr/bin/env python
"""CPU-only audit of legacy CSVs. Does not repair contaminated measurements."""
import argparse
import ast
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from grm.analysis_v2 import evaluate_frame
from grm.config import project_root
from grm.run_store import RunStore, atomic_json, file_hash, source_hashes
from grm.transitions import monitor_summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="experiments/multi_layer_integration/results/integration_features.csv")
    p.add_argument("--monitor", default="experiments/regime_monitor/results/monitor_results.csv")
    p.add_argument("--output", default="experiments/cache_audit_v2_final/results")
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    root = project_root()
    src, monitor = root/args.input, root/args.monitor
    store = RunStore(root/args.output, {"protocol": "legacy_cache_audit_v2", "input_sha256": file_hash(src),
        "monitor_sha256": file_hash(monitor), "seed": args.seed, "bootstrap_rounds": args.rounds,
        "sources": source_hashes(root)})
    store.status("running", phase="legacy_feature_evaluation")
    evaluate_frame(pd.read_csv(src), store.root/"evaluation", args.seed, args.rounds, legacy=True)
    m = pd.read_csv(monitor)
    rows = []
    for row in m.itertuples():
        seq = ast.literal_eval(row.dom_regime_sample)
        if len(seq) != row.n_tokens:
            continue
        summary = monitor_summary(seq)
        rows.append({"pair_id": row.pair_id, "answer_type": row.answer_type,
            "n_tokens": row.n_tokens, "old_warning_count": row.warning_count,
            **{k:v for k,v in summary.items() if k in {"np_self_loop", "np_departures", "warning_count", "warning_rate", "eligible_windows", "first_warning_token"}}})
    corrected = pd.DataFrame(rows)
    corrected.to_csv(store.root/"monitor_complete_trajectories.csv", index=False)
    atomic_json(store.root/"limitations.json", {"legacy_rows": len(m), "fully_saved_trajectories": len(corrected),
        "excluded_incomplete_trajectories": len(m)-len(corrected),
        "measurement_repaired": False, "invalid_attention_excluded": True,
        "semantic_prompt_boundary_still_contaminated": True,
        "scope": "exploratory cache audit only; new model/data extraction has not been run"})
    store.status("complete", phase="cache_audit_only", rows=len(corrected))
    print(store.root/"evaluation/REPORT.md")


if __name__ == "__main__":
    main()
