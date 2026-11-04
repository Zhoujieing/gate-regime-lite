"""Engineering-only v2 recheck. Scientific data and original gates unchanged."""
import argparse
import json
import os
from pathlib import Path
import shutil
import traceback
from importlib.metadata import version

import torch

from grm.config import project_root
from grm.experiment_v2 import model_identity
from grm.partition_controls_v2 import NativeAwareOutputNormMatcher
from grm.partition_experiment import PartitionExperiment,GateFailure
from grm.run_store import RunStore,atomic_json,file_hash,source_hashes


UNCHANGED_KEYS=("dtype","attention_implementation","tf32","minimum_free_GPU_GiB",
    "repeatability_max_abs_logit_error","native_recipient_activation_repeatability",
    "matching_relative_output_norm_tolerance","matching_max_norm_only_updates",
    "matching_scale_range","matching_counts","random_sampling","engineering_seed_scored",
    "engineering_all_random_seeds_must_be_matchable","engineering_calibration")


def validate_v2_gates(old,new):
    for key in UNCHANGED_KEYS:
        if old[key]!=new[key]:raise GateFailure(f"v2 relaxed/changed frozen gate: {key}")
    if new.get("allowed_stage")!="engineering_only" or new.get("matching_algorithm")!=NativeAwareOutputNormMatcher.ALGORITHM:
        raise GateFailure("v2 must use the declared native-aware matcher for engineering only")


class EngineeringExperimentV2(PartitionExperiment):
    def __init__(self,model,protocol,execution,store):
        super().__init__(model,protocol,execution,store)
        self.matcher=NativeAwareOutputNormMatcher(model,20,execution["matching_relative_output_norm_tolerance"],
            tuple(execution["matching_scale_range"]),execution["matching_max_norm_only_updates"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-id",default="2")
    p.add_argument("--output",default="experiments/partition_validation_v2/results")
    args=p.parse_args();os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu_id
    root=project_root();base=root/"protocols/partition_causal_v1.json"
    old_path=root/"protocols/partition_execution_v1.json";new_path=root/"protocols/partition_execution_v2.json"
    protocol=json.loads(base.read_text());old=json.loads(old_path.read_text());execution=json.loads(new_path.read_text())
    validate_v2_gates(old,execution)
    data=root/"data/partition_causal_v1";frozen=json.loads((data/"manifest.json").read_text())
    if file_hash(base)!=frozen["identity"]["protocol_sha256"]:raise GateFailure("frozen primary protocol differs")
    for name,digest in frozen["identity"]["file_sha256"].items():
        if file_hash(data/name)!=digest:raise GateFailure("frozen data differs")
    model_path=Path(protocol["model_path"])
    for name,digest in frozen["identity"]["tokenizer_sha256"].items():
        if file_hash(model_path/name)!=digest:raise GateFailure("frozen tokenizer differs")
    if file_hash(model_path/"config.json")!=frozen["identity"]["model_config_sha256"] or file_hash(model_path/"merges.txt")!=frozen["identity"]["merges_sha256"]:
        raise GateFailure("model config/tokenizer merges differ")
    cfg={"model_name":protocol["model_path"],"device":"cuda","dtype":execution["dtype"],"attn_implementation":execution["attention_implementation"]}
    current_model_identity=model_identity(cfg)
    store=RunStore(root/args.output,{"protocol_sha256":file_hash(base),"old_execution_sha256":file_hash(old_path),
        "execution_sha256":file_hash(new_path),"data_manifest_sha256":file_hash(data/"manifest.json"),
        "model":current_model_identity,"sources":source_hashes(root),"gpu_id":args.gpu_id,
        "allowed_stage":"engineering_only","versions":{"torch":torch.__version__,"transformers":version("transformers")}})
    try:
        if not torch.cuda.is_available():raise GateFailure("CUDA unavailable; no CPU fallback")
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        free,total=torch.cuda.mem_get_info()
        atomic_json(store.root/"hardware.json",{"gpu_id":args.gpu_id,"name":torch.cuda.get_device_name(),"free_bytes":free,"total_bytes":total})
        if free<execution["minimum_free_GPU_GiB"]*1024**3:raise GateFailure("insufficient free GPU memory")
        # Reuse the recorded full shard hashes only when the local model's
        # path/config/index/tokenizer/filesizes/mtimes equal the hashed v1 run.
        v1=root/"experiments/partition_validation_v1/results"
        v1_identity=json.loads((v1/"manifest.json").read_text())["identity"]
        hashes=v1/"model_weight_sha256.json"
        if v1_identity["model"]!=current_model_identity:raise GateFailure("model metadata changed since v1 weight hashing; fresh verification required")
        recorded=json.loads(hashes.read_text())
        if set(recorded)!={p.name for p in model_path.glob("*.safetensors")}:raise GateFailure("weight shard list mismatch")
        shutil.copyfile(hashes,store.root/"model_weight_sha256.json")
        atomic_json(store.root/"weight_verification.json",{"source_run":"partition_validation_v1", "source_hash_file_sha256":file_hash(hashes),
            "model_metadata_equal":True,"fresh_full_rehash":False})
        store.status("loading_model",gpu_id=args.gpu_id)
        from grm.model_io import load_model
        model,_=load_model(cfg)
        engine=EngineeringExperimentV2(model,protocol,execution,store)
        rows=[json.loads(line) for line in (data/"engineering.jsonl").read_text().splitlines()]
        if len(rows)!=8:raise GateFailure("engineering cohort must remain all eight cases")
        report=engine.engineering(rows)
        report.update(execution_id="partition_execution_v2",allowed_stage="engineering_only",thresholds_unchanged=True,
            development_forward_calls=0,confirmation_forward_calls=0)
        atomic_json(store.root/"engineering/report.json",report)
        store.status("complete",through="engineering",real_model_forward_calls=engine.calls,
            development_forward_calls=0,confirmation_forward_calls=0)
        atomic_json(store.root/"DONE.json",{"status":"complete","through":"engineering","forward_calls":engine.calls})
    except Exception as exc:
        store.status("stopped_at_gate",error=f"{type(exc).__name__}: {exc}",development_forward_calls=0,confirmation_forward_calls=0)
        atomic_json(store.root/"STOP.json",{"status":"stopped_at_gate","reason":f"{type(exc).__name__}: {exc}",
            "thresholds_relaxed":False,"traceback":traceback.format_exc()})
        print(f"GATE_FAIL {type(exc).__name__}: {exc}",flush=True)
        raise SystemExit(2)


if __name__=="__main__":main()
