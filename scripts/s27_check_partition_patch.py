#!/usr/bin/env python
"""CPU-only interface preflight, with a random tiny Qwen3; no real experiments."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from grm.config import project_root
from grm.run_store import RunStore,atomic_json,file_hash,source_hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default="experiments/partition_interfaces_cpu_v1/results")
    args=p.parse_args()
    root=project_root()
    store=RunStore(root/args.output,{"protocol":"partition_interfaces_cpu_v1",
        "frozen_protocol_sha256":file_hash(root/"protocols/partition_causal_v1.json"),
        "dataset_manifest_sha256":file_hash(root/"data/partition_causal_v1/manifest.json"),
        "sources":source_hashes(root),"device":"cpu","pretrained_loader":False})
    store.status("running",phase="synthetic_cpu_interface_preflight")
    import torch
    torch.set_num_threads(1)
    from grm.partition_cpu import run_cpu_preflight
    report=run_cpu_preflight()
    atomic_json(store.root/"preflight.json",report)
    store.status("complete",scope=report["scope"],
                 synthetic_cpu_forward_calls=report["synthetic_cpu_forward_calls"],
                 real_model_forward_calls=0)
    print(store.root/"preflight.json")


if __name__=="__main__":main()
