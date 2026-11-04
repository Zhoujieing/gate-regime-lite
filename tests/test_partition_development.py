"""Development boundary and frozen advancement policy regression tests."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from grm.partition_development import validate_development_gates,development_report
from grm.partition_experiment import GateFailure


class DevelopmentTests(unittest.TestCase):
    def test_no_confirmation_or_gate_drift(self):
        prior=json.loads((ROOT/'protocols/partition_execution_v2.json').read_text())
        new=json.loads((ROOT/'protocols/partition_development_v1.json').read_text())
        validate_development_gates(prior,new)
        for key,value in [('allowed_stage','confirmation'),('development_cases',64),
                          ('do_not_run_confirmation',False),('matching_relative_output_norm_tolerance',.03),
                          ('development_advance_gate',{})]:
            changed=copy.deepcopy(new);changed[key]=value
            with self.assertRaises(GateFailure):validate_development_gates(prior,changed)

    def records(self):
        return [{'case_id':str(i),'cluster_id':str(i),'fully_matched':True,'specificity':.2,
                 'conditions':{'target':{'effects':{'baseline_C_minus_K':1.,'rescue':.3,'damage':.1,'bidirectional_effect':.2}},
                               'whole_L20':{'effects':{'bidirectional_effect':.4}}}} for i in range(32)]

    def test_negative_direction_fails_even_with_positive_specificity(self):
        rows=self.records()
        protocol={'primary':{'bootstrap_rounds':100,'bootstrap_seed':1701}}
        self.assertTrue(development_report(rows,protocol)['advance_passed'])
        for row in rows:row['conditions']['target']['effects']['damage']=-.1
        result=development_report(rows,protocol)
        self.assertFalse(result['advance_passed']);self.assertFalse(result['advance_gates']['target_damage'])
        self.assertEqual(result['metrics']['damage']['n'],32)

    def test_matching_exclusions_and_independent_clusters(self):
        rows=self.records();protocol={'primary':{'bootstrap_rounds':100,'bootstrap_seed':1701}}
        for row in rows[:4]:row.update(fully_matched=False,specificity=None)
        result=development_report(rows,protocol)
        self.assertFalse(result['advance_gates']['matching'])
        self.assertEqual(result['metrics']['rescue']['n'],32)
        self.assertEqual(result['metrics']['specificity']['n'],28)
        self.assertEqual(result['unmatchable_ids'],['0','1','2','3'])
        rows[-1]['cluster_id']=rows[0]['cluster_id']
        with self.assertRaises(GateFailure):development_report(rows,protocol)


if __name__=='__main__':unittest.main(verbosity=2)
