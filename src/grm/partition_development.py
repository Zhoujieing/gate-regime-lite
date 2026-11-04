"""Fixed 32-case development run using the engineering-validated native matcher."""
import argparse
import json
import os
from pathlib import Path
import shutil
import traceback
from importlib.metadata import version

import torch
import numpy as np

from grm.config import project_root
from grm.experiment_v2 import model_identity
from grm.partition_controls_v2 import NativeAwareOutputNormMatcher
from grm.partition_experiment import PartitionExperiment,GateFailure,summarize_science,mean_ci
from grm.run_store import RunStore,atomic_json,file_hash,source_hashes


UNCHANGED_KEYS=("dtype","attention_implementation","tf32","minimum_free_GPU_GiB",
    "repeatability_max_abs_logit_error","native_recipient_activation_repeatability",
    "matching_relative_output_norm_tolerance","matching_max_norm_only_updates",
    "matching_scale_range","matching_counts","random_sampling","engineering_seed_scored",
    "engineering_all_random_seeds_must_be_matchable","engineering_calibration")


def validate_development_gates(engineering,new):
    for key,value in engineering.items():
        if key in {"execution_id","allowed_stage","do_not_advance_after_engineering"}:continue
        if new.get(key)!=value:raise GateFailure(f"development changed frozen setting: {key}")
    if new.get("allowed_stage")!="development_only" or new.get("do_not_run_confirmation") is not True or new.get("development_cases")!=32:
        raise GateFailure("only the frozen 32-case development stage is authorized")


def development_report(records,protocol):
    if len(records)!=32 or len({r["cluster_id"] for r in records})!=32:
        raise GateFailure("development requires 32 distinct entity clusters")
    report=summarize_science(records,protocol)
    m=report["metrics"]
    gates={"context_contrast":m["baseline_C_minus_K"]["mean"]>0,
        "whole_MLP":m["whole_bidirectional"]["mean"]>0,
        "target_rescue":m["rescue"]["mean"]>0,"target_damage":m["damage"]["mean"]>0,
        "matching":report["unmatchable_fraction"]<=.1,
        "specificity":m["specificity"]["mean"] is not None and m["specificity"]["mean"]>=.1,
        "power_budget":report["development_required_n_approx"] is not None and report["development_required_n_approx"]<=128}
    # Entity-level variability and all controls are reported without selecting a new candidate.
    columns={"baseline_C_minus_K":[r["conditions"]["target"]["effects"]["baseline_C_minus_K"] for r in records],
        "whole_bidirectional":[r["conditions"]["whole_L20"]["effects"]["bidirectional_effect"] for r in records],
        "rescue":[r["conditions"]["target"]["effects"]["rescue"] for r in records],
        "damage":[r["conditions"]["target"]["effects"]["damage"] for r in records],
        "specificity":[r["specificity"] for r in records if r["specificity"] is not None]}
    for key,values in columns.items():m[key]["std_ddof1"]=float(np.std(values,ddof=1)) if len(values)>1 else None
    controls={}
    for key in sorted(set().union(*(r["conditions"].keys() for r in records))):
        values=[r["conditions"][key]["effects"]["bidirectional_effect"] for r in records if key in r["conditions"]]
        controls[key]=mean_ci(values,protocol["primary"]["bootstrap_rounds"],protocol["primary"]["bootstrap_seed"])
        controls[key]["std_ddof1"]=float(np.std(values,ddof=1)) if len(values)>1 else None
    report.update(advance_gates=gates,advance_passed=all(gates.values()),controls=controls,
        confirmation_forward_calls=0,unrelated_forward_calls=0,thresholds_unchanged=True,
        analysis_unit="one independent entity cluster per case; 10000-round percentile bootstrap",
        execution_id="partition_development_v1",allowed_stage="development_only")
    return report


class DevelopmentExperimentV1(PartitionExperiment):
    def __init__(self,model,protocol,execution,store):
        super().__init__(model,protocol,execution,store)
        self.matcher=NativeAwareOutputNormMatcher(model,20,execution["matching_relative_output_norm_tolerance"],
            tuple(execution["matching_scale_range"]),execution["matching_max_norm_only_updates"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-id",default="2")
    p.add_argument("--output",default="experiments/partition_development_v1/results")
    args=p.parse_args();os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu_id
    root=project_root();base=root/"protocols/partition_causal_v1.json"
    old_path=root/"protocols/partition_execution_v2.json";new_path=root/"protocols/partition_development_v1.json"
    protocol=json.loads(base.read_text());old=json.loads(old_path.read_text());execution=json.loads(new_path.read_text())
    validate_development_gates(old,execution)
    checked=root/"experiments/partition_validation_v2/results"
    prior=json.loads((checked/"manifest.json").read_text())["identity"]
    prior_report=json.loads((checked/"engineering/report.json").read_text())
    if prior_report.get("passed") is not True or prior_report.get("n_cases")!=8 or prior_report.get("total_forward_calls")!=96:
        raise GateFailure("v2 engineering prerequisite incomplete")
    if json.loads((checked.parent/"exit.json").read_text())["exit_code"]!=0 or not (checked/"DONE.json").exists():
        raise GateFailure("v2 engineering did not exit successfully")
    if prior["execution_sha256"]!=file_hash(old_path):raise GateFailure("engineering execution changed")
    for name,digest in prior["sources"].items():
        if file_hash(root/name)!=digest:raise GateFailure(f"engineering-validated source changed: {name}")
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
    if prior["model"]!=current_model_identity or prior["protocol_sha256"]!=file_hash(base) or prior["data_manifest_sha256"]!=file_hash(data/"manifest.json"):
        raise GateFailure("engineering prerequisite model/protocol/data differs")
    store=RunStore(root/args.output,{"protocol_sha256":file_hash(base),"old_execution_sha256":file_hash(old_path),
        "execution_sha256":file_hash(new_path),"data_manifest_sha256":file_hash(data/"manifest.json"),
        "model":current_model_identity,"sources":source_hashes(root),"gpu_id":args.gpu_id,
        "allowed_stage":"development_only","engineering_report_sha256":file_hash(checked/"engineering/report.json"),"versions":{"torch":torch.__version__,"transformers":version("transformers")}})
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
        engine=DevelopmentExperimentV1(model,protocol,execution,store)
        rows=[json.loads(line) for line in (data/"development.jsonl").read_text().splitlines()]
        if len(rows)!=32 or len({r["cluster_id"] for r in rows})!=32:raise GateFailure("development cohort must remain 32 distinct entities")
        records=[engine.scientific_case(row,"development") for row in rows]
        report=development_report(records,protocol)
        report.update(real_model_forward_calls=engine.calls,gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            forward_seconds_median=float(np.median(engine.timings)) if engine.timings else None)
        atomic_json(store.root/"development/records.json",records)
        atomic_json(store.root/"development/report.json",report)
        if not report["advance_passed"]:raise GateFailure("development advance gate failed; confirmation remains unopened")
        store.status("complete",through="development",real_model_forward_calls=engine.calls,confirmation_forward_calls=0)
        atomic_json(store.root/"DONE.json",{"status":"complete","through":"development","forward_calls":engine.calls,"confirmation_forward_calls":0})
    except Exception as exc:
        store.status("stopped_at_gate",error=f"{type(exc).__name__}: {exc}",confirmation_forward_calls=0)
        atomic_json(store.root/"STOP.json",{"status":"stopped_at_gate","reason":f"{type(exc).__name__}: {exc}",
            "thresholds_relaxed":False,"traceback":traceback.format_exc()})
        print(f"GATE_FAIL {type(exc).__name__}: {exc}",flush=True)
        raise SystemExit(2)


if __name__=="__main__":main()
