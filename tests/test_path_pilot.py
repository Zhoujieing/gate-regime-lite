"""Path-control integration, readout audit, and failure cleanup on tiny models."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from grm.partition_cpu import make_cpu_fixture
from grm.partition_patch import PartitionPatch,candidate_score
from grm.partition_controls import FrozenCoordinates
from grm.path_pilot import PathPilot,ResidualPatch,capture_residuals
from grm.path_pilot_run import validate_phase_a
from grm.run_store import RunStore

class PathPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_full_case_both_dtypes_readout_and_checkpoint_reuse(self):
        for dtype in [torch.float32,torch.bfloat16]:
            model,snapshots,logits=make_cpu_fixture(dtype)
            old={'conditions':{'target':{'scores':{label:candidate_score(v,7,8) for label,v in logits.items()}},'whole_L20':{'scores':{}}}}
            selection=FrozenCoordinates(snapshots['K'],torch.ones_like(snapshots['K'].product,dtype=torch.bool),'whole_mlp')
            for rec,don,key in [('K','C','C_to_K'),('C','K','K_to_C')]:
                with torch.inference_mode(),PartitionPatch(model,snapshots[rec],snapshots[don],selection):
                    out=model(input_ids=snapshots[rec].input_ids,attention_mask=torch.ones_like(snapshots[rec].input_ids),use_cache=False)
                old['conditions']['whole_L20']['scores'][key]=candidate_score(out.logits,7,8)
            row={'case_id':'synthetic-fixture','cluster_id':'synthetic-fixture','gold_token_id':7,'foil_token_id':8,'changed_token_positions':[1],
                'conditions':{label:{'input_ids':s.input_ids[0].tolist(),'patch_position':5} for label,s in snapshots.items()}}
            with tempfile.TemporaryDirectory() as d:
                store=RunStore(d,{'protocol_sha256':'cpu_interface_test_v1'})
                pilot=PathPilot(model,store,primary_layer=0)
                result=pilot.run_case(row,old)
                self.assertEqual(pilot.calls,12);self.assertTrue(all(result['checks'].values()))
                blob=torch.load(store.root/result['tensor_artifact'],map_location='cpu',weights_only=True)
                for values in blob['forwards'].values():
                    expected=F.linear(values['final_norm_hidden'].float(),blob['candidate_weight_rows_native'].float())
                    self.assertTrue(torch.equal(expected,values['fp32_candidate_logits']))
                self.assertEqual(pilot.run_case(row,old),result);self.assertEqual(pilot.calls,12)
                path=store.root/result['tensor_artifact']
                with path.open('ab') as f:f.write(b'corrupt')
                with self.assertRaises(RuntimeError):pilot.run_case(row,old)

    def test_snapshot_mutation_foreign_input_and_cleanup(self):
        model,snapshots,_=make_cpu_fixture()
        captured={}
        for label,snap in snapshots.items():
            with capture_residuals(model,snap.input_ids,snap.case_id,label,[1]) as values,torch.inference_mode():
                model(input_ids=snap.input_ids,attention_mask=torch.ones_like(snap.input_ids),use_cache=False)
            captured[label]=values[1]
        patch=ResidualPatch(model,captured['K'],captured['C'],[5])
        with self.assertRaises(ValueError),patch,torch.inference_mode():
            model(input_ids=snapshots['C'].input_ids,attention_mask=torch.ones_like(snapshots['C'].input_ids),use_cache=False)
        self.assertFalse(hasattr(model,'_grm_residual_patch_active'))
        self.assertEqual(len(patch.handles),0)
        with self.assertRaises(RuntimeError):
            with patch:pass
        for positions in [[],[-1],[6],[1,1]]:
            with self.assertRaises(ValueError):ResidualPatch(model,captured['K'],captured['C'],positions)
        captured['C'].case_id='different'
        with self.assertRaises(RuntimeError):ResidualPatch(model,captured['K'],captured['C'],[5])

    def test_phase_boundary_and_exact_controls_cannot_drift(self):
        proposal=json.loads((ROOT/'protocols/partition_path_pilot_v1.proposed.json').read_text())
        e=json.loads((ROOT/'protocols/partition_path_phase_a_v1.json').read_text())
        validate_phase_a(e,proposal)
        for key,value in [('allowed_stage','phase_B'),('do_not_run_confirmation',False),('do_not_run_phase_B_or_C',False),
                          ('selected_case_ids',list(reversed(e['selected_case_ids']))),('FP32_CPU_audit_absolute_tolerance',.1),('phase_A',{})]:
            changed=copy.deepcopy(e);changed[key]=value
            with self.assertRaises(RuntimeError):validate_phase_a(changed,proposal)

if __name__=='__main__':unittest.main(verbosity=2)
