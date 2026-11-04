"""Actual-computation tests for partition interfaces, on CPU only."""
import copy
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from grm.hooks import RegimeCapture
from grm.partition_cpu import make_cpu_fixture,run_patch,run_cpu_preflight
from grm.partition_patch import (PatchSite,SiteSnapshot,PartitionCapture,FrozenPartition,
    PartitionPatch,decompose_snapshot,candidate_score,bidirectional_effects)


class PartitionPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model,cls.snapshots,cls.logits=make_cpu_fixture()
        cls.partition=FrozenPartition(cls.snapshots["K"],"np")

    def forward(self,model,ids,**kwargs):
        with torch.inference_mode():
            return model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,**kwargs)

    def test_float32_decomposition_reconstructs_real_mlp_output(self):
        for snapshot in self.snapshots.values():
            d=decompose_snapshot(snapshot,self.model)
            torch.testing.assert_close(sum(d["components"].values())+d["bias_once"],d["reference_float32"],rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(d["reference_float32"],snapshot.mlp_output,rtol=1e-5,atol=1e-6)

    def test_down_bias_counted_once(self):
        model,snapshots,_=make_cpu_fixture(down_bias=True)
        d=decompose_snapshot(snapshots["K"],model)
        torch.testing.assert_close(d["reconstructed_float32"],snapshots["K"].mlp_output,rtol=1e-5,atol=1e-6)
        self.assertGreater(float((sum(d["components"].values())+4*d["bias_once"]-d["reference_float32"]).abs().max()),.1)

    def test_four_masks_cover_every_coordinate_including_zero(self):
        k=self.snapshots["K"]
        gate=torch.tensor([1.,1.,-1.,-1.,0.]+[1.]*(k.gate.numel()-5))
        up=torch.tensor([1.,-1.,1.,-1.,0.]+[1.]*(k.up.numel()-5))
        synthetic=replace(k,gate=gate,up=up,product=F.silu(gate)*up)
        masks=[FrozenPartition(synthetic,r).mask for r in ["pp","pn","np","nn"]]
        self.assertTrue(torch.equal(sum(m.int() for m in masks),torch.ones_like(gate,dtype=torch.int)))
        self.assertTrue(masks[3][4])

    def test_mask_is_from_k_and_identical_for_both_directions(self):
        k=self.snapshots["K"]
        self.assertTrue(torch.equal(self.partition.mask,(k.gate<=0)&(k.up>0)))
        references=[]
        for recipient,donor in [("K","C"),("C","K")]:
            _,_,patch=run_patch(self.model,self.snapshots[recipient],self.snapshots[donor],self.partition)
            references.append(patch.diagnostics()["mask_reference_checksum"])
        self.assertEqual(references,[k.checksum,k.checksum])
        with self.assertRaises(ValueError):FrozenPartition(self.snapshots["C"])

    def test_returned_mask_is_copy_and_internal_mutation_is_detected(self):
        frozen=FrozenPartition(self.snapshots["K"])
        expected=frozen.mask
        exposed=frozen.mask;exposed.logical_not_()
        self.assertTrue(torch.equal(frozen.mask,expected))
        frozen._mask.logical_not_()
        with self.assertRaises(ValueError):frozen.validate_integrity()

    def test_complete_swap_copies_native_coordinates_only(self):
        c,k=self.snapshots["C"],self.snapshots["K"]
        changed,_,patch=run_patch(self.model,k,c,self.partition)
        mask=self.partition.mask
        self.assertTrue(torch.equal(changed.product[mask],c.product[mask]))
        self.assertTrue(torch.equal(changed.product[~mask],k.product[~mask]))
        self.assertTrue(torch.equal(changed.gate,k.gate))
        self.assertTrue(torch.equal(changed.up,k.up))
        self.assertEqual(changed.origin,"intervened")
        self.assertGreater(patch.changed_coordinate_counts["product"],0)

    def test_other_sequence_positions_are_unchanged(self):
        k,c=self.snapshots["K"],self.snapshots["C"]
        sites=[k.site,PatchSite(0,4)]
        with torch.inference_mode(),PartitionCapture(self.model,k.input_ids,sites,k.case_id,"K",k.protocol_key) as baseline:
            self.forward(self.model,k.input_ids)
        patch=PartitionPatch(self.model,k,c,self.partition)
        with torch.inference_mode(),PartitionCapture(self.model,k.input_ids,sites,k.case_id,"K",k.protocol_key) as changed,patch:
            self.forward(self.model,k.input_ids)
        for name in ["gate","up","product","mlp_output"]:
            self.assertTrue(torch.equal(getattr(baseline.snapshots[PatchSite(0,4)],name),getattr(changed.snapshots[PatchSite(0,4)],name)))

    def test_zero_alpha_is_exact_for_all_interfaces(self):
        k,c=self.snapshots["K"],self.snapshots["C"]
        for mode in PartitionPatch.MODES:
            changed,logits,patch=run_patch(self.model,k,c,self.partition,mode,0)
            self.assertTrue(torch.equal(logits,self.logits["K"]))
            self.assertTrue(torch.equal(changed.product,k.product))
            self.assertTrue(all(patch.input_object_preserved.values()))

    def test_self_swap_is_exact(self):
        for label,snapshot in self.snapshots.items():
            for mode in PartitionPatch.MODES:
                _,logits,_=run_patch(self.model,snapshot,snapshot,self.partition,mode)
                self.assertTrue(torch.equal(logits,self.logits[label]))

    def test_half_dose_blends_only_selected_product_in_float32(self):
        c,k=self.snapshots["C"],self.snapshots["K"]
        changed,_,_=run_patch(self.model,k,c,self.partition,alpha=.5)
        expected=k.product.clone();m=self.partition.mask
        expected[m]=(k.product[m].float()+.5*(c.product[m].float()-k.product[m].float())).to(k.product.dtype)
        self.assertTrue(torch.equal(expected,changed.product))

    def test_gate_up_and_joint_paths_have_declared_semantics(self):
        c,k=self.snapshots["C"],self.snapshots["K"];mask=self.partition.mask
        gate,_,_=run_patch(self.model,k,c,self.partition,"gate_only")
        up,_,_=run_patch(self.model,k,c,self.partition,"up_only")
        joint,joint_logits,_=run_patch(self.model,k,c,self.partition,"gate_and_up_joint")
        product,product_logits,_=run_patch(self.model,k,c,self.partition,"product")
        self.assertTrue(torch.equal(gate.gate[mask],c.gate[mask]))
        self.assertTrue(torch.equal(gate.up,k.up))
        self.assertTrue(torch.equal(up.up[mask],c.up[mask]))
        self.assertTrue(torch.equal(up.gate,k.gate))
        self.assertTrue(torch.equal(joint.product,product.product))
        self.assertTrue(torch.equal(joint_logits,product_logits))
        self.assertTrue(torch.equal(gate.product,F.silu(gate.gate)*gate.up))
        self.assertTrue(torch.equal(up.product,F.silu(up.gate)*up.up))

    def test_native_bfloat16_copy_and_joint_equivalence(self):
        model,snapshots,_=make_cpu_fixture(torch.bfloat16)
        partition=FrozenPartition(snapshots["K"])
        product,logits,_=run_patch(model,snapshots["K"],snapshots["C"],partition)
        joint,joint_logits,_=run_patch(model,snapshots["K"],snapshots["C"],partition,"gate_and_up_joint")
        self.assertEqual(product.product.dtype,torch.bfloat16)
        self.assertTrue(torch.equal(product.product[partition.mask],snapshots["C"].product[partition.mask]))
        self.assertTrue(torch.equal(product.product,joint.product))
        self.assertTrue(torch.equal(logits,joint_logits))
        self.assertLessEqual(decompose_snapshot(snapshots["K"],model)["max_abs_reconstruction_error"],1e-6)

    def test_capture_multiple_sites_without_recomputing_projections(self):
        k=self.snapshots["K"]
        calls=[];handle=self.model.model.layers[0].mlp.gate_proj.register_forward_hook(lambda *args:calls.append(1))
        try:
            with torch.inference_mode(),PartitionCapture(self.model,k.input_ids,[k.site,PatchSite(0,4),PatchSite(1,5)],k.case_id,"K",k.protocol_key) as cap:
                self.forward(self.model,k.input_ids)
            self.assertEqual(len(cap.snapshots),3)
            self.assertEqual(len(calls),1)
        finally:handle.remove()

    def test_capture_installation_order_and_existing_observer(self):
        k,c=self.snapshots["K"],self.snapshots["C"]
        patch=PartitionPatch(self.model,k,c,self.partition)
        with torch.inference_mode(),patch,PartitionCapture(self.model,k.input_ids,[k.site],k.case_id,"K",k.protocol_key) as cap,RegimeCapture(self.model,[0],sl=k.site.position,save_topk=False,save_tensors=True) as old:
            self.forward(self.model,k.input_ids)
        self.assertTrue(torch.equal(cap.snapshots[k.site].product,old.out[0]["actual_product"][0]))
        self.assertEqual(cap.snapshots[k.site].origin,"intervened")
        with self.assertRaises(ValueError):decompose_snapshot(cap.snapshots[k.site],self.model)

    def test_mutated_snapshot_is_rejected(self):
        k=replace(self.snapshots["K"])
        frozen=FrozenPartition(k)
        k.product[0]+=1
        with self.assertRaises(ValueError):PartitionPatch(self.model,k,self.snapshots["C"],frozen)

    def test_case_site_protocol_and_runtime_mismatches_are_rejected(self):
        c,k=self.snapshots["C"],self.snapshots["K"]
        for invalid in [replace(c,case_id="other"),replace(c,protocol_key="other"),replace(c,site=PatchSite(0,4)),replace(c,runtime_key="other")]:
            with self.assertRaises(ValueError):PartitionPatch(self.model,k,invalid,self.partition)
        with self.assertRaises(ValueError):PartitionPatch(copy.deepcopy(self.model),k,c,self.partition)

    def test_model_parameter_changes_invalidate_snapshots(self):
        model,snapshots,_=make_cpu_fixture();frozen=FrozenPartition(snapshots["K"])
        with torch.no_grad():next(model.parameters()).add_(.01)
        with self.assertRaises(ValueError):PartitionPatch(model,snapshots["K"],snapshots["C"],frozen)

    def test_wrong_input_fails_closed_and_removes_hooks(self):
        k,c=self.snapshots["K"],self.snapshots["C"]
        bad=k.input_ids.clone();bad[0,0]=10
        with self.assertRaises(ValueError),PartitionPatch(self.model,k,c,self.partition):
            self.forward(self.model,bad)
        self.assertFalse(hasattr(self.model,"_grm_partition_patch_active"))
        self.assertTrue(torch.equal(self.forward(self.model,k.input_ids).logits,self.logits["K"]))

    def test_missing_cache_flag_and_padding_are_rejected(self):
        k,c=self.snapshots["K"],self.snapshots["C"]
        with self.assertRaises(ValueError),PartitionPatch(self.model,k,c,self.partition):
            self.model(input_ids=k.input_ids,attention_mask=torch.ones_like(k.input_ids))
        with self.assertRaises(ValueError),PartitionPatch(self.model,k,c,self.partition):
            self.model(input_ids=k.input_ids,attention_mask=torch.zeros_like(k.input_ids),use_cache=False)

    def test_empty_mask_and_invalid_dose_rejected(self):
        k,c=self.snapshots["K"],self.snapshots["C"]
        empty=replace(k,gate=torch.ones_like(k.gate),up=torch.ones_like(k.up))
        with self.assertRaises(ValueError):PartitionPatch(self.model,empty,c,FrozenPartition(empty))
        for dose in [-1,2,float("nan"),float("inf"),True]:
            with self.assertRaises(ValueError):PartitionPatch(self.model,k,c,self.partition,alpha=dose)

    def test_no_forward_double_forward_and_nested_contexts_rejected(self):
        k,c=self.snapshots["K"],self.snapshots["C"]
        with self.assertRaises(ValueError),PartitionPatch(self.model,k,c,self.partition):pass
        with self.assertRaises(ValueError),PartitionPatch(self.model,k,c,self.partition):
            self.forward(self.model,k.input_ids);self.forward(self.model,k.input_ids)
        with self.assertRaises(ValueError),PartitionPatch(self.model,k,c,self.partition):
            with PartitionPatch(self.model,k,c,self.partition):pass
        self.assertFalse(hasattr(self.model,"_grm_partition_patch_active"))

    def test_intervened_snapshot_cannot_define_primary_mask(self):
        changed,_,_=run_patch(self.model,self.snapshots["K"],self.snapshots["C"],self.partition)
        with self.assertRaises(ValueError):FrozenPartition(changed)

    def test_candidate_scores_and_direction_conventions(self):
        logits=torch.tensor([[[1.,3.,2.]]])
        self.assertEqual(candidate_score(logits,1,2),1)
        self.assertAlmostEqual(candidate_score(logits,1,2),float(logits.log_softmax(-1)[0,0,1]-logits.log_softmax(-1)[0,0,2]),places=6)
        effects=bidirectional_effects({"C":1.,"K":.1,"C_to_K":.8,"K_to_C":.2})
        self.assertAlmostEqual(effects["rescue"],.7)
        self.assertAlmostEqual(effects["damage"],.8)
        self.assertAlmostEqual(effects["bidirectional_effect"],.75)
        with self.assertRaises(ValueError):candidate_score(logits,1,1)

    def test_complete_preflight_is_synthetic_cpu_only(self):
        report=run_cpu_preflight()
        self.assertEqual(report["synthetic_cpu_forward_calls"],28)
        self.assertEqual(report["frozen_dataset_forward_calls"],0)
        self.assertEqual(report["gpu_forward_calls"],0)
        self.assertFalse(report["pretrained_weights_loaded"])
        self.assertEqual(report["real_primary_layer_remains"],20)
        self.assertTrue(all(r["joint_equals_product_exact"] for r in report["records"]))


if __name__=="__main__":unittest.main(verbosity=2)
