#!/usr/bin/env python
"""Freeze the contextual fact-selection dataset using only a local tokenizer."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from grm.config import project_root
from grm.partition_data import build_dataset,write_dataset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",default="protocols/partition_causal_v1.json")
    p.add_argument("--output",default="data/partition_causal_v1")
    args=p.parse_args()
    root=project_root()
    protocol_path=root/args.protocol
    protocol=json.loads(protocol_path.read_text())
    model_config=json.loads((Path(protocol["model_path"])/"config.json").read_text())
    if model_config["num_hidden_layers"] <= protocol["primary"]["layer_index_zero_based"]:
        raise ValueError("primary layer does not exist")
    if model_config.get("hidden_act")!="silu":raise ValueError("protocol requires SwiGLU with SiLU")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(protocol["model_path"],local_files_only=True,trust_remote_code=False)
    if not tokenizer.is_fast:raise ValueError("fast tokenizer with offsets required")
    splits=build_dataset(tokenizer,protocol)
    manifest=write_dataset(splits,protocol,protocol_path,protocol["model_path"],root/args.output)
    print(json.dumps({"output":str(root/args.output),"counts":manifest["counts"],
                      "model_weights_loaded":False,"model_forward_calls":0},ensure_ascii=False,indent=2))


if __name__=="__main__":main()
