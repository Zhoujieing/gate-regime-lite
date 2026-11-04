"""Native precision boundary regressions, without real data/model inference."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from grm.partition_cpu import make_cpu_fixture
from grm.partition_patch import FrozenPartition
from grm.partition_controls import OutputNormMatcher
from grm.partition_controls_v2 import NativeAwareOutputNormMatcher,native_nonzero_projection
from grm.partition_engineering_v2 import validate_v2_gates


class NativeMatchingV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def boundary_fixture(self,target_weight=.489):
        model,snapshots,_=make_cpu_fixture(torch.bfloat16)
        k=snapshots["K"];n=k.product.numel()
        recipient=torch.ones(n,dtype=torch.bfloat16)
        donor=recipient.clone();donor[[0,2]]=1.0078125;donor[[1,3]]=1.390625
        gate=torch.ones(n,dtype=torch.bfloat16);gate[:2]=-1
        k=replace(k,gate=gate,up=torch.ones_like(gate),product=recipient)
        c=replace(snapshots["C"],product=donor)
        target=FrozenPartition(k)
        weight=torch.zeros(16,n)
        weight[0,0]=target_weight;weight[1,1]=target_weight;weight[0,2]=1;weight[1,3]=1
        v1=OutputNormMatcher(model,0);v1.weight=weight
        v2=NativeAwareOutputNormMatcher(model,0);v2.weight=weight
        return c,k,target,v1,v2

    def test_v1_rounding_failure_is_repaired_without_changing_gates_or_draw(self):
        c,k,target,v1,v2=self.boundary_fixture()
        old,_,_=v1.match(k,c,target,2)
        new,selection,replacement=v2.match(k,c,target,2)
        self.assertFalse(old["matched"],old)
        self.assertTrue(new["matched"],new)
        self.assertEqual(old["selected_indices"],new["selected_indices"])
        self.assertEqual(new["selected_count"],2)
        self.assertEqual(new["target_changed_count"],2)
        self.assertEqual(new["actual_changed_count"],2)
        self.assertGreater(new["floored_coordinate_count"],0)
        self.assertLessEqual(new["relative_norm_error"],.02)
        self.assertTrue(.25<=new["scale"]<=4)
        self.assertLessEqual(new["updates"],4)
        self.assertFalse((selection.mask&target.mask).any())
        self.assertTrue(torch.equal(replacement[~selection.mask],k.product[~selection.mask]))

    def test_projection_preserves_sign_and_exact_support(self):
        for dtype in [torch.float32,torch.bfloat16]:
            a=torch.tensor([1.,-1.,0.,-0.,2.],dtype=dtype)
            delta=torch.tensor([.000001,-.000001,.000001,-.000001,0.])
            mask=torch.tensor([True,True,True,False,True])
            value,_=native_nonzero_projection(a,delta,mask,.25)
            active=mask&delta.ne(0)
            self.assertTrue(torch.equal(value.ne(a),active))
            self.assertTrue(((value.float()-a.float())[active]*delta[active]>0).all())
            self.assertTrue(torch.equal(value[~mask],a[~mask]))
            self.assertEqual(value[4],a[4])

    def test_one_ulp_floor_is_minimal_not_donor_copy(self):
        a=torch.tensor([1.],dtype=torch.bfloat16)
        delta=torch.tensor([.0078125])
        out,count=native_nonzero_projection(a,delta,torch.tensor([True]),.49)
        self.assertEqual(count,1)
        self.assertTrue(torch.equal(out,torch.nextafter(a,torch.tensor([float('inf')],dtype=a.dtype))))

    def test_no_resampling_and_bidirectional_coordinate_identity(self):
        c,k,target,v1,v2=self.boundary_fixture()
        for seed in range(8):
            old,_,_=v1.match(k,c,target,seed)
            a,selection,_=v2.match(k,c,target,seed)
            b,reverse,_=v2.match(c,k,target,seed)
            self.assertEqual(old["selected_indices"],a["selected_indices"])
            self.assertEqual(a["selected_indices"],b["selected_indices"])
            self.assertTrue(torch.equal(selection.mask,reverse.mask))
            again,_,_=v2.match(k,c,target,seed)
            self.assertEqual(a,again)

    def test_infeasible_norm_is_not_forced_to_pass(self):
        c,k,target,_,v2=self.boundary_fixture(target_weight=.01)
        result,selection,replacement=v2.match(k,c,target,0)
        self.assertFalse(result["matched"])
        self.assertIsNone(selection);self.assertIsNone(replacement)
        self.assertEqual(result["reason"],"required_scale_outside_frozen_range")

    def test_nonfinite_projection_fails_instead_of_clipping(self):
        with self.assertRaises(ValueError):
            native_nonzero_projection(torch.tensor([1.],dtype=torch.bfloat16),torch.tensor([float('inf')]),torch.tensor([True]),1)

    def test_protocol_gate_equivalence_and_no_stage_escalation(self):
        old=json.loads((ROOT/"protocols/partition_execution_v1.json").read_text())
        new=json.loads((ROOT/"protocols/partition_execution_v2.json").read_text())
        validate_v2_gates(old,new)
        for key,value in [("matching_relative_output_norm_tolerance",.03),("matching_max_norm_only_updates",5),
                          ("matching_counts","selected count only"),("allowed_stage","development")]:
            invalid=copy.deepcopy(new);invalid[key]=value
            with self.assertRaises(RuntimeError):validate_v2_gates(old,invalid)

    def test_support_floor_cannot_override_an_infeasible_norm_gate(self):
        c,k,target,_,v2=self.boundary_fixture(target_weight=.3)
        donor=k.product.clone();donor[:4]=1.0078125
        c=replace(c,product=donor)
        result,selection,_=v2.match(k,c,target,0)
        self.assertFalse(result["matched"])
        self.assertIsNone(selection)
        self.assertGreaterEqual(len(result["iterations"]),1)
        self.assertGreater(result["iterations"][0]["relative_norm_error"],.02)


if __name__=="__main__":unittest.main(verbosity=2)
