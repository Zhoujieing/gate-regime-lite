"""Frozen, gated real-model partition experiment. No implicit threshold search."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
import traceback
from importlib.metadata import version

import numpy as np
import torch

from grm.config import project_root
from grm.experiment_v2 import model_identity
from grm.partition_patch import (PatchSite,PartitionCapture,FrozenPartition,PartitionPatch,
    decompose_snapshot,candidate_score,bidirectional_effects,_digest)
from grm.partition_controls import FrozenCoordinates,NativeProductPatch,OutputNormMatcher
from grm.run_store import RunStore,atomic_json,file_hash,source_hashes


class GateFailure(RuntimeError):
    pass


def mean_ci(values,rounds=10000,seed=1701):
    values=np.asarray(values,dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return {"n":len(values),"mean":None,"ci_lo":None,"ci_hi":None}
    rng=np.random.default_rng(seed)
    means=values[rng.integers(0,len(values),size=(rounds,len(values)))].mean(axis=1)
    lo,hi=np.percentile(means,[2.5,97.5])
    return {"n":len(values),"mean":float(values.mean()),"ci_lo":float(lo),"ci_hi":float(hi)}


class PartitionExperiment:
    def __init__(self,model,protocol,execution,store):
        self.model,self.protocol,self.execution,self.store=model,protocol,execution,store
        old=store.root/"forward_progress.json"
        self.calls=json.loads(old.read_text())["forward_calls"] if old.exists() else 0
        self.stage="engineering";self.case="";self.condition=""
        self.timings=[]
        self.matcher=OutputNormMatcher(model,20,execution["matching_relative_output_norm_tolerance"],
            tuple(execution["matching_scale_range"]),execution["matching_max_norm_only_updates"])

    def forward(self,ids,operation):
        ids=ids.to(next(self.model.parameters()).device)
        if ids.device.type=="cuda":torch.cuda.synchronize()
        start=time.monotonic()
        with torch.inference_mode():
            out=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
        if ids.device.type=="cuda":torch.cuda.synchronize()
        seconds=time.monotonic()-start
        self.calls+=1;self.timings.append(seconds)
        progress={"stage":self.stage,"case_id":self.case,"operation":operation,
                  "forward_calls":self.calls,"last_forward_seconds":seconds}
        atomic_json(self.store.root/"forward_progress.json",progress)
        self.store.status("running",**progress)
        print(f"FORWARD {self.calls} {self.stage} {self.case} {operation} {seconds:.3f}s",flush=True)
        logits=out.logits[:,-1:,:].detach().float().cpu()
        if not torch.isfinite(logits).all():raise GateFailure("nonfinite logits")
        return logits

    def baseline(self,row,exploratory=False,require_np=True):
        self.case=row["case_id"]
        snapshots={};logits={}
        layers=[20,16,24,28] if exploratory else [20]
        for label in ["C","K"]:
            data=row["conditions"][label]
            ids=torch.tensor([data["input_ids"]],dtype=torch.long)
            sites=[PatchSite(l,data["patch_position"]) for l in layers]
            if exploratory:sites.append(PatchSite(20,data["other_position"]))
            with PartitionCapture(self.model,ids,sites,row["case_id"],label,self.store.identity["protocol_sha256"]) as cap:
                logits[label]=self.forward(ids,"baseline_"+label)
            snapshots[label]=cap.snapshots
        site=PatchSite(20,row["conditions"]["K"]["patch_position"])
        partition=FrozenPartition(snapshots["K"][site],"np")
        if require_np and partition.count==0:raise GateFailure("empty primary np partition")
        return snapshots,logits,partition

    def patch(self,row,snapshots,selection,recipient,donor,name,mode="product",alpha=1.,replacement=None):
        rec=snapshots[recipient][selection.reference.site]
        don=snapshots[donor][selection.reference.site]
        patch=NativeProductPatch(self.model,rec,don,selection,replacement) if replacement is not None else PartitionPatch(self.model,rec,don,selection,mode,alpha)
        with PartitionCapture(self.model,rec.input_ids,[rec.site],rec.case_id,recipient,rec.protocol_key) as cap,patch:
            logits=self.forward(rec.input_ids,name+"_"+donor+"_to_"+recipient)
        return logits,cap.snapshots[rec.site],patch.diagnostics()

    def matched_plans(self,snapshots,target):
        plans={};site=target.reference.site
        for seed in self.protocol["future_intervention_specification"]["random_control_seeds"]:
            plans[seed]={}
            for rec,don in [("K","C"),("C","K")]:
                plans[seed][rec]=self.matcher.match(snapshots[rec][site],snapshots[don][site],target,seed)
        return plans

    @staticmethod
    def score(row,logits):
        return candidate_score(logits,row["gold_token_id"],row["foil_token_id"])

    def pair(self,row,snapshots,base,selection,name,mode="product",alpha=1.,replacements=None):
        scores={label:self.score(row,base[label]) for label in ["C","K"]}
        captures={};diagnostics=[]
        for rec,don,direction in [("K","C","C_to_K"),("C","K","K_to_C")]:
            replacement=replacements[rec] if replacements is not None else None
            logits,snap,diag=self.patch(row,snapshots,selection,rec,don,name,mode,alpha,replacement)
            scores[direction]=self.score(row,logits)
            captures[direction]=snap
            diagnostics.append(diag)
        return {"scores":scores,"effects":bidirectional_effects(scores),"diagnostics":diagnostics},captures

    def engineering(self,rows):
        self.stage="engineering";cached=[];pending=[]
        # No intervention candidate score is computed until EVERY pending
        # engineering case has passed baseline/alpha-zero repeatability.
        for row in rows:
            previous=self.store.load("engineering:"+row["case_id"])
            if previous is not None:cached.append(previous);continue
            snapshots,base,target=self.baseline(row)
            checks={}
            for rec,don in [("K","C"),("C","K")]:
                logits,_,diag=self.patch(row,snapshots,target,rec,don,"zero",alpha=0)
                error=float((logits-base[rec]).abs().max())
                if error>self.execution["repeatability_max_abs_logit_error"] or not all(diag["input_object_preserved"].values()):
                    raise GateFailure("engineering alpha-zero repeatability gate failed")
                checks[rec]={"logit_max_abs_error":error,"activation_object_preserved":True}
            decomp={}
            for label in ["C","K"]:
                d=decompose_snapshot(snapshots[label][target.reference.site],self.model)
                decomp[label]={k:v for k,v in d.items() if isinstance(v,(float,int,str))}
            plans=self.matched_plans(snapshots,target)
            metadata={str(seed):{rec:triple[0] for rec,triple in pair.items()} for seed,pair in plans.items()}
            atomic_json(self.store.root/"engineering"/(row["case_id"]+"_calibration.json"),
                {"case_id":row["case_id"],"repeatability":checks,"decomposition":decomp,"matching":metadata})
            if any(not triple[0]["matched"] for pair in plans.values() for triple in pair.values()):
                raise GateFailure("engineering matched control gate failed; inspect calibration record")
            pending.append((row,snapshots,base,target,plans,checks,decomp))
        atomic_json(self.store.root/"engineering/calibration_gate.json",{"passed":True,"cases":len(rows),
            "tolerance_frozen_before_scores":self.execution["repeatability_max_abs_logit_error"]})
        for row,snapshots,base,target,plans,checks,decomp in pending:
            self.case=row["case_id"]
            whole=FrozenCoordinates(target.reference,torch.ones_like(target.mask),"whole_mlp")
            whole_result,_=self.pair(row,snapshots,base,whole,"whole")
            target_result,products=self.pair(row,snapshots,base,target,"target")
            seed_plan=plans[self.execution["engineering_seed_scored"]]
            random_selection=seed_plan["K"][1]
            random_result,_=self.pair(row,snapshots,base,random_selection,"random_seed_0",
                replacements={rec:triple[2] for rec,triple in seed_plan.items()})
            joint,joint_captures=self.pair(row,snapshots,base,target,"joint",mode="gate_and_up_joint")
            for direction in ["C_to_K","K_to_C"]:
                if not torch.equal(products[direction].product,joint_captures[direction].product):
                    raise GateFailure("joint factor/product native equivalence gate failed")
            if joint["scores"]!=target_result["scores"]:
                raise GateFailure("joint/product candidate score equality gate failed")
            result={"case_id":row["case_id"],"passed":True,"repeatability":checks,"decomposition":decomp,
                "whole":whole_result,"target":target_result,"random_seed_0":random_result,"joint":joint,
                "all_seed_matching":{str(seed):{rec:t[0] for rec,t in pair.items()} for seed,pair in plans.items()}}
            self.store.save("engineering:"+row["case_id"],result);cached.append(result)
        report={"passed":len(cached)==len(rows),"n_cases":len(cached),"scope":"engineering_not_scientific_confirmation",
            "total_forward_calls":self.calls,"gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "forward_seconds_median":float(np.median(self.timings)),"forward_seconds_p95":float(np.percentile(self.timings,95))}
        atomic_json(self.store.root/"engineering/report.json",report)
        return report

    def scientific_case(self,row,stage):
        self.stage=stage;self.case=row["case_id"]
        previous=self.store.load(stage+":"+row["case_id"])
        if previous is not None:return previous
        snapshots,base,target=self.baseline(row,exploratory=True)
        conditions={}
        conditions["zero"],_=self.pair(row,snapshots,base,target,"zero",alpha=0)
        for label in ["C","K"]:
            if conditions["zero"]["scores"]["C_to_K" if label=="K" else "K_to_C"]!=self.score(row,base[label]):
                raise GateFailure("scientific no-op gate failed")
        layers=[20,16,24,28] if stage=="development" else [20]
        for layer in layers:
            ref=snapshots["K"][PatchSite(layer,target.reference.site.position)]
            whole=FrozenCoordinates(ref,torch.ones_like(target.mask),"whole_mlp")
            conditions[f"whole_L{layer}"],_=self.pair(row,snapshots,base,whole,f"whole_L{layer}")
        conditions["target"],_=self.pair(row,snapshots,base,target,"target")
        for r in ["pp","pn","nn"]:
            conditions[r],_=self.pair(row,snapshots,base,FrozenPartition(target.reference,r),r)
        plans=self.matched_plans(snapshots,target);matching={};matched_effects=[]
        for seed,pair in plans.items():
            matching[str(seed)]={rec:triple[0] for rec,triple in pair.items()}
            if all(triple[0]["matched"] for triple in pair.values()):
                conditions[f"random_{seed}"],_=self.pair(row,snapshots,base,pair["K"][1],f"random_{seed}",
                    replacements={rec:triple[2] for rec,triple in pair.items()})
                matched_effects.append(conditions[f"random_{seed}"]["effects"]["bidirectional_effect"])
        for mode in ["gate_only","up_only"]:
            conditions[mode],_=self.pair(row,snapshots,base,target,mode,mode=mode)
        other_site=PatchSite(20,row["conditions"]["K"]["other_position"])
        conditions["other_position"],_=self.pair(row,snapshots,base,FrozenPartition(snapshots["K"][other_site]),"other_position")
        if stage=="development":
            conditions["half"],_=self.pair(row,snapshots,base,target,"half",alpha=.5)
            replacements={rec:snapshots[rec][target.reference.site].product.masked_fill(target.mask,0) for rec in ["C","K"]}
            conditions["ablation"],_=self.pair(row,snapshots,base,target,"ablation",replacements=replacements)
        fully_matched=len(matched_effects)==len(plans)
        result={"case_id":row["case_id"],"cluster_id":row["cluster_id"],"conditions":conditions,"matching":matching,
            "fully_matched":fully_matched,"specificity":conditions["target"]["effects"]["bidirectional_effect"]-float(np.mean(matched_effects)) if fully_matched else None,
            "parent_mask_indices":torch.nonzero(target.mask,as_tuple=True)[0].tolist(),"parent_mask_checksum":_digest(target.mask.tolist()),
            "mask_reference_checksum":target.reference.checksum}
        self.store.save(stage+":"+row["case_id"],result)
        return result

    def unrelated_case(self,row,parent):
        self.stage="unrelated";self.case=row["case_id"]
        cached=self.store.load("unrelated:"+row["case_id"])
        if cached is not None:return cached
        snapshots,base,own_partition=self.baseline(row,require_np=False)
        if row["parent_case_id"]!=parent["case_id"] or row["cluster_id"]!=parent["cluster_id"]:
            raise GateFailure("unrelated parent identity mismatch")
        mask=torch.zeros_like(own_partition.mask)
        indices=torch.tensor(parent["parent_mask_indices"],dtype=torch.long)
        if len(indices)==0 or int(indices.min())<0 or int(indices.max())>=len(mask):
            raise GateFailure("invalid stored parent mask coordinates")
        mask[indices]=True
        if _digest(mask.tolist())!=parent["parent_mask_checksum"]:
            raise GateFailure("stored parent mask checksum differs")
        target=FrozenCoordinates(own_partition.reference,mask,"parent_main_np_coordinates")
        target_result,_=self.pair(row,snapshots,base,target,"parent_target")
        plans=self.matched_plans(snapshots,target)[0]
        matching={rec:t[0] for rec,t in plans.items()}
        if not all(t[0]["matched"] for t in plans.values()):
            raise GateFailure("unrelated matched-control gate failed")
        random_result,_=self.pair(row,snapshots,base,plans["K"][1],"unrelated_random_0",
            replacements={rec:t[2] for rec,t in plans.items()})
        s=target_result["scores"]
        result={"case_id":row["case_id"],"parent_case_id":parent["case_id"],"cluster_id":row["cluster_id"],
            "target":target_result,"random_seed_0":random_result,"matching":matching,
            "baseline_two_candidate_accuracy":((s["C"]>0)+(s["K"]>0))/2,
            "patched_two_candidate_accuracy":((s["C_to_K"]>0)+(s["K_to_C"]>0))/2,
            "scope":"parent-linked_coordinate_transfer_not_independent_noninferiority"}
        self.store.save("unrelated:"+row["case_id"],result)
        return result


def summarize_science(records,protocol):
    columns={"baseline_C_minus_K":[],"whole_bidirectional":[],"rescue":[],"damage":[],"specificity":[]}
    for r in records:
        conditions=r["conditions"];target=conditions["target"]["effects"]
        columns["baseline_C_minus_K"].append(target["baseline_C_minus_K"])
        columns["whole_bidirectional"].append(conditions["whole_L20"]["effects"]["bidirectional_effect"])
        columns["rescue"].append(target["rescue"]);columns["damage"].append(target["damage"])
        if r["specificity"] is not None:columns["specificity"].append(r["specificity"])
    metrics={k:mean_ci(v,protocol["primary"]["bootstrap_rounds"],protocol["primary"]["bootstrap_seed"]) for k,v in columns.items()}
    sd=float(np.std(columns["specificity"],ddof=1)) if len(columns["specificity"])>=2 else None
    required=math.ceil(((1.959964+.841621)*sd/.1)**2) if sd is not None else None
    return {"n_cases":len(records),"metrics":metrics,"unmatchable_fraction":1-len(columns["specificity"])/len(records),
            "unmatchable_ids":[r["case_id"] for r in records if not r["fully_matched"]],
            "development_required_n_approx":required,"scope":"synthetic_contextual_fact_selection_not_natural_hallucination"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-id",default="2")
    p.add_argument("--output",default="experiments/partition_validation_v1/results")
    p.add_argument("--through",choices=["engineering","development","confirmation"],default="development")
    args=p.parse_args();os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu_id
    root=project_root();protocol_path=root/"protocols/partition_causal_v1.json";execution_path=root/"protocols/partition_execution_v1.json"
    protocol=json.loads(protocol_path.read_text());execution=json.loads(execution_path.read_text())
    data=root/"data/partition_causal_v1";manifest=json.loads((data/"manifest.json").read_text())
    if file_hash(protocol_path)!=manifest["identity"]["protocol_sha256"]:raise GateFailure("frozen protocol hash differs")
    for name,digest in manifest["identity"]["file_sha256"].items():
        if file_hash(data/name)!=digest:raise GateFailure("frozen dataset hash differs")
    model_path=Path(protocol["model_path"])
    for name,digest in manifest["identity"]["tokenizer_sha256"].items():
        if file_hash(model_path/name)!=digest:raise GateFailure("tokenizer identity differs from frozen token IDs")
    if file_hash(model_path/"config.json")!=manifest["identity"]["model_config_sha256"] or file_hash(model_path/"merges.txt")!=manifest["identity"]["merges_sha256"]:
        raise GateFailure("frozen model config/tokenizer merges differ")
    cfg={"model_name":protocol["model_path"],"device":"cuda","dtype":execution["dtype"],"attn_implementation":execution["attention_implementation"]}
    store=RunStore(root/args.output,{"protocol_sha256":file_hash(protocol_path),"execution_sha256":file_hash(execution_path),
        "data_manifest_sha256":file_hash(data/"manifest.json"),"model":model_identity(cfg),"sources":source_hashes(root),"gpu_id":args.gpu_id,
        "versions":{"torch":torch.__version__,"transformers":version("transformers"),"numpy":np.__version__}})
    try:
        if not torch.cuda.is_available():raise GateFailure("CUDA unavailable; no CPU fallback for real-model experiment")
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        free,total=torch.cuda.mem_get_info()
        hardware={"gpu_id":args.gpu_id,"name":torch.cuda.get_device_name(),"free_bytes":free,"total_bytes":total}
        atomic_json(store.root/"hardware.json",hardware)
        if free<execution["minimum_free_GPU_GiB"]*1024**3:raise GateFailure("insufficient free GPU memory; no eviction of other jobs")
        weight_hash_path=store.root/"model_weight_sha256.json"
        if not weight_hash_path.exists():
            weight_hashes={}
            for weight in sorted(model_path.glob("*.safetensors")):
                store.status("running",stage="hashing_model_weights",current=weight.name)
                print(f"HASHING {weight.name}",flush=True)
                weight_hashes[weight.name]=file_hash(weight)
                atomic_json(store.root/"weight_hash_progress.json",weight_hashes)
            atomic_json(weight_hash_path,weight_hashes)
        store.status("loading_model",gpu_id=args.gpu_id)
        from grm.model_io import load_model
        model,_=load_model(cfg)
        engine=PartitionExperiment(model,protocol,execution,store)
        def rows(split):return [json.loads(line) for line in (data/(split+".jsonl")).read_text().splitlines()]
        engine.engineering(rows("engineering"))
        if args.through!="engineering":
            development=[engine.scientific_case(row,"development") for row in rows("development")]
            report=summarize_science(development,protocol)
            m=report["metrics"]
            gates={"context_contrast":m["baseline_C_minus_K"]["mean"]>0,"whole_MLP":m["whole_bidirectional"]["mean"]>0,
                "target_rescue":m["rescue"]["mean"]>0,"target_damage":m["damage"]["mean"]>0,
                "matching":report["unmatchable_fraction"]<=.1,
                "specificity":m["specificity"]["mean"] is not None and m["specificity"]["mean"]>=.1,
                "power_budget":report["development_required_n_approx"] is not None and report["development_required_n_approx"]<=128}
            report["advance_gates"]=gates;report["advance_passed"]=all(gates.values())
            atomic_json(store.root/"development/report.json",report)
            if not report["advance_passed"]:raise GateFailure("development advance gate failed; confirmation remains unopened")
            if args.through=="confirmation":
                parent_index={r["case_id"]:r for r in development}
                probes=[engine.unrelated_case(row,parent_index[row["parent_case_id"]]) for row in rows("unrelated")]
                accuracy_drop=float(np.mean([r["baseline_two_candidate_accuracy"]-r["patched_two_candidate_accuracy"] for r in probes]))
                unrelated_report={"n_parent_linked_probes":len(probes),"two_candidate_accuracy_drop":accuracy_drop,
                    "passed":accuracy_drop<=execution["unrelated_probe_advance_gate"]["maximum_two_candidate_accuracy_drop"]}
                atomic_json(store.root/"unrelated/report.json",unrelated_report)
                if not unrelated_report["passed"]:raise GateFailure("unrelated destructive-effect gate failed")
                n=64 if report["development_required_n_approx"]<=64 else 128
                decision={"N":n,"required_n_development_only":report["development_required_n_approx"],
                          "decided_before_confirmation_forward":True,"no_optional_stopping":True}
                selection=store.root/"confirmation/selection.json"
                if selection.exists() and json.loads(selection.read_text())!=decision:raise GateFailure("confirmation size decision drift")
                atomic_json(selection,decision)
                cohort=rows("confirmation")+(rows("confirmation_reserve") if n==128 else [])
                confirmed=[engine.scientific_case(row,"confirmation") for row in cohort]
                final=summarize_science(confirmed,protocol);cm=final["metrics"]
                checks={"rescue_CI":cm["rescue"]["ci_lo"]>0,"damage_CI":cm["damage"]["ci_lo"]>0,
                    "specificity_CI":cm["specificity"]["ci_lo"] is not None and cm["specificity"]["ci_lo"]>0,
                    "specificity_size":cm["specificity"]["mean"] is not None and cm["specificity"]["mean"]>=.1,
                    "matching":final["unmatchable_fraction"]<=.1,
                    "context_contrast":cm["baseline_C_minus_K"]["mean"]>0,"whole_MLP":cm["whole_bidirectional"]["mean"]>0}
                final.update(primary_checks=checks,primary_supported=all(checks.values()))
                atomic_json(store.root/"confirmation/report.json",final)
        store.status("complete",through=args.through,real_model_forward_calls=engine.calls)
        atomic_json(store.root/"DONE.json",{"status":"complete","through":args.through,"forward_calls":engine.calls})
    except Exception as exc:
        store.status("stopped_at_gate",error=f"{type(exc).__name__}: {exc}",confirmation_forward_calls=0)
        atomic_json(store.root/"STOP.json",{"status":"stopped_at_gate","reason":f"{type(exc).__name__}: {exc}","thresholds_relaxed":False,
            "traceback":traceback.format_exc()})
        print(f"GATE_FAIL {type(exc).__name__}: {exc}",flush=True)
        raise SystemExit(2)


if __name__=="__main__":main()
