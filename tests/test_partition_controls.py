"""Outcome-independent matching and real native replacement tests on CPU."""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from grm.partition_cpu import make_cpu_fixture
from grm.partition_patch import FrozenPartition,PartitionCapture
from grm.partition_controls import FrozenCoordinates,NativeProductPatch,OutputNormMatcher
from grm.partition_experiment import mean_ci,summarize_science,PartitionExperiment
from grm.run_store import RunStore


class PartitionControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def controlled(self,dtype=torch.float32):
        model,snapshots,_=make_cpu_fixture(dtype)
        # A known linear projection makes matching independently checkable.
        # These manually constructed vectors test the matcher, not model effects.
        k=snapshots["K"];n=k.product.numel()
        k=replace(k,gate=torch.cat([-torch.ones(2),torch.ones(n-2)]).to(dtype),
                  up=torch.ones(n,dtype=dtype),product=torch.zeros(n,dtype=dtype))
        c=replace(snapshots["C"],product=torch.ones(n,dtype=dtype))
        matcher=OutputNormMatcher(model,0)
        matcher.weight=torch.cat([torch.eye(16),torch.eye(16)],dim=1)
        return model,c,k,FrozenPartition(k),matcher

    def test_native_count_norm_and_disjoint_coordinates(self):
        for dtype in [torch.float32,torch.bfloat16]:
            _,c,k,target,matcher=self.controlled(dtype)
            info,selection,replacement=matcher.match(k,c,target,0)
            self.assertTrue(info["matched"],info)
            self.assertEqual(selection.count,target.count)
            self.assertFalse((selection.mask&target.mask).any())
            self.assertEqual(info["actual_changed_count"],info["target_changed_count"])
            self.assertLessEqual(info["relative_norm_error"],.02)
            self.assertEqual(replacement.dtype,dtype)

    def test_fixed_seed_is_reproducible_and_bidirectional_masks_agree(self):
        _,c,k,target,matcher=self.controlled()
        a,sel_a,repl_a=matcher.match(k,c,target,3)
        b,sel_b,repl_b=matcher.match(k,c,target,3)
        reverse,sel_reverse,_=matcher.match(c,k,target,3)
        self.assertEqual(a,b)
        self.assertTrue(torch.equal(repl_a,repl_b))
        self.assertTrue(torch.equal(sel_a.mask,sel_b.mask))
        self.assertTrue(reverse["matched"])
        self.assertTrue(torch.equal(sel_a.mask,sel_reverse.mask))

    def test_matching_refuses_zero_target_or_insufficient_complement(self):
        _,c,k,target,matcher=self.controlled()
        info,selection,_=matcher.match(k,k,target,0)
        self.assertFalse(info["matched"]);self.assertIsNone(selection)
        full=FrozenCoordinates(k,torch.ones_like(target.mask),"whole")
        info,_,_=matcher.match(k,c,full,0)
        self.assertEqual(info["reason"],"insufficient_disjoint_active_or_inactive_coordinates")

    def test_scale_bounds_are_not_relaxed(self):
        _,c,k,target,matcher=self.controlled()
        values=torch.ones_like(c.product);values[:2]=100
        c=replace(c,product=values)
        info,_,_=matcher.match(k,c,target,0)
        self.assertFalse(info["matched"])
        self.assertEqual(info["reason"],"required_scale_outside_frozen_range")

    def test_native_replacement_reaches_down_projection(self):
        model,snapshots,_=make_cpu_fixture(torch.bfloat16)
        c,k=snapshots["C"],snapshots["K"];target=FrozenPartition(k)
        replacement=k.product.clone();replacement[target.mask]=0
        patch=NativeProductPatch(model,k,c,target,replacement)
        with torch.inference_mode(),PartitionCapture(model,k.input_ids,[k.site],k.case_id,"K",k.protocol_key) as cap,patch:
            model(input_ids=k.input_ids,attention_mask=torch.ones_like(k.input_ids),use_cache=False)
        self.assertTrue(torch.equal(cap.snapshots[k.site].product,replacement))

    def test_replacement_outside_selection_or_mutated_is_rejected(self):
        model,snapshots,_=make_cpu_fixture();c,k=snapshots["C"],snapshots["K"];target=FrozenPartition(k)
        bad=k.product.clone();bad[~target.mask]+=1
        with self.assertRaises(ValueError):NativeProductPatch(model,k,c,target,bad)
        patch=NativeProductPatch(model,k,c,target,k.product)
        patch.replacement[0]+=1
        with self.assertRaises(ValueError),patch:
            model(input_ids=k.input_ids,attention_mask=torch.ones_like(k.input_ids),use_cache=False)
        self.assertFalse(hasattr(model,"_grm_partition_patch_active"))

    def test_summary_preserves_case_unit_and_matching_coverage(self):
        record={"case_id":"a","fully_matched":True,"specificity":.2,"conditions":{
            "target":{"effects":{"baseline_C_minus_K":1.,"rescue":.3,"damage":.1,"bidirectional_effect":.2}},
            "whole_L20":{"effects":{"bidirectional_effect":.4}}}}
        missing={**record,"case_id":"b","fully_matched":False,"specificity":None}
        summary=summarize_science([record,missing],{"primary":{"bootstrap_rounds":10,"bootstrap_seed":0}})
        self.assertEqual(summary["metrics"]["rescue"]["n"],2)
        self.assertEqual(summary["metrics"]["specificity"]["n"],1)
        self.assertEqual(summary["unmatchable_fraction"],.5)
        self.assertEqual(summary["unmatchable_ids"],["b"])
        self.assertAlmostEqual(mean_ci([.1,.1],10,0)["mean"],.1)

    def test_full_development_case_and_completed_case_reuse_on_random_cpu_model(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        with torch.random.fork_rng(devices=[]),torch.device("cpu"):
            torch.manual_seed(51)
            cfg=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=29,
                num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=64,
                sliding_window=None,use_sliding_window=False)
            cfg._attn_implementation="eager"
            model=Qwen3ForCausalLM(cfg).eval();model.requires_grad_(False)
        row={"case_id":"cpu-case","cluster_id":"cpu-case","gold_token_id":7,"foil_token_id":8,
             "conditions":{label:{"input_ids":ids,"patch_position":5,"other_position":4}
                for label,ids in [("C",[1,2,3,4,5,6]),("K",[1,9,3,4,5,6])]}}
        protocol={"future_intervention_specification":{"random_control_seeds":list(range(8))}}
        execution={"matching_relative_output_norm_tolerance":.02,"matching_scale_range":[.25,4.],"matching_max_norm_only_updates":4}
        with tempfile.TemporaryDirectory() as directory:
            store=RunStore(directory,{"protocol_sha256":"cpu-test"})
            engine=PartitionExperiment(model,protocol,execution,store)
            result=engine.scientific_case(row,"development")
            matched=sum(1 for v in result["matching"].values() if all(p["matched"] for p in v.values()))
            self.assertEqual(engine.calls,30+2*matched)
            self.assertIn("whole_L28",result["conditions"])
            self.assertIn("other_position",result["conditions"])
            before=engine.calls
            self.assertEqual(engine.scientific_case(row,"development"),result)
            self.assertEqual(engine.calls,before)


if __name__=="__main__":unittest.main(verbosity=2)
