"""Frozen 96-forward path calibration; phase A only."""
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
from grm.partition_experiment import GateFailure
from grm.path_pilot import PathPilot,summarize
from grm.run_store import RunStore,atomic_json,file_hash,source_hashes


def validate_phase_a(execution,proposal):
    for key in ["selected_case_ids","dtype","attention_implementation","tf32","readouts","phase_A"]:
        if execution.get(key)!=proposal[key]:raise GateFailure(f"phase A differs from proposal: {key}")
    if execution.get("allowed_stage")!="phase_A_only" or not execution.get("do_not_run_phase_B_or_C") or not execution.get("do_not_run_confirmation"):
        raise GateFailure("only phase A is authorized")
    if execution.get("FP32_CPU_audit_absolute_tolerance")!=.0001 or execution.get("minimum_free_GPU_GiB")!=30 or execution.get("require_original_MLP_scores_exact") is not True:
        raise GateFailure("phase A audit/engineering gate drift")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-id",default="2")
    p.add_argument("--output",default="experiments/partition_path_phase_a_v1/results")
    args=p.parse_args();os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu_id
    root=project_root();base=root/"protocols/partition_causal_v1.json"
    old_path=root/"protocols/partition_development_v1.json";new_path=root/"protocols/partition_path_phase_a_v1.json"
    protocol=json.loads(base.read_text());old=json.loads(old_path.read_text());execution=json.loads(new_path.read_text())
    validate_phase_a(execution,json.loads((root/"protocols/partition_path_pilot_v1.proposed.json").read_text()))
    checked=root/"experiments/partition_development_v1/results"
    prior=json.loads((checked/"manifest.json").read_text())["identity"]
    prior_report=json.loads((checked/"development/report.json").read_text())
    if prior_report["n_cases"]!=32 or prior_report["real_model_forward_calls"]!=1452 or prior_report["advance_passed"] is not False:
        raise GateFailure("expected completed development with failed advance gate")
    if not (checked/"development/COMPLETED.json").exists():raise GateFailure("development incomplete")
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
    if prior["versions"]!={"torch":torch.__version__,"transformers":version("transformers")} :raise GateFailure("runtime packages differ from development")
    store=RunStore(root/args.output,{"protocol_sha256":file_hash(base),"old_execution_sha256":file_hash(old_path),
        "execution_sha256":file_hash(new_path),"data_manifest_sha256":file_hash(data/"manifest.json"),
        "model":current_model_identity,"sources":source_hashes(root),"gpu_id":args.gpu_id,
        "allowed_stage":"phase_A_only","development_report_sha256":file_hash(checked/"development/report.json"),"development_records_sha256":file_hash(checked/"development/records.json"),"proposal_sha256":file_hash(root/"protocols/partition_path_pilot_v1.proposed.json"),"versions":{"torch":torch.__version__,"transformers":version("transformers")}})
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
        if len(model.model.layers)!=36:raise GateFailure("expected 36 decoder blocks")
        engine=PathPilot(model,store)
        all_rows={r["case_id"]:r for r in [json.loads(line) for line in (data/"development.jsonl").read_text().splitlines()]}
        old_records={r["case_id"]:r for r in json.loads((checked/"development/records.json").read_text())}
        selected=[]
        for template in sorted({r["template_id"] for r in all_rows.values()}):
            for position in ["first","last"]:
                selected.append(min((r for r in all_rows.values() if r["template_id"]==template and r["target_fact_position"]==position),key=lambda r:r["case_id"])["case_id"])
        if selected!=execution["selected_case_ids"] or len(selected)!=8:raise GateFailure("metadata-only pilot selection differs")
        atomic_json(store.root/"selection.json",{"case_ids":selected,"development_only":True,"selected_before_pilot_forward":True})
        records=[engine.run_case(all_rows[case],old_records[case]) for case in selected]
        report=summarize(records)
        if len(records)!=8 or engine.calls!=96 or not report["path_controls_passed"]:raise GateFailure("phase-A count or path calibration failed")
        report.update(full_forward_calls=engine.calls,gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            forward_seconds_median=float(np.median(engine.timings)) if engine.timings else None)
        atomic_json(store.root/"records.json",records);atomic_json(store.root/"report.json",report)
        store.status("complete",through="phase_A",full_forward_calls=engine.calls,phase_B_forward_calls=0,phase_C_forward_calls=0,confirmation_forward_calls=0)
        atomic_json(store.root/"DONE.json",{"status":"complete","through":"phase_A","forward_calls":engine.calls,"confirmation_forward_calls":0})
    except Exception as exc:
        store.status("stopped_at_gate",error=f"{type(exc).__name__}: {exc}",confirmation_forward_calls=0)
        atomic_json(store.root/"STOP.json",{"status":"stopped_at_gate","reason":f"{type(exc).__name__}: {exc}",
            "thresholds_relaxed":False,"traceback":traceback.format_exc()})
        print(f"GATE_FAIL {type(exc).__name__}: {exc}",flush=True)
        raise SystemExit(2)


if __name__=="__main__":main()
