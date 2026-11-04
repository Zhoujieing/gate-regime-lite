"""CPU/tokenizer-only validation of the frozen contextual probe dataset."""
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from grm.partition_data import (build_dataset,candidate_ids,encode_condition,
    validate_case,validate_dataset,write_dataset)
from grm.run_store import file_hash


class PartitionDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol_path=ROOT/"protocols/partition_causal_v1.json"
        cls.protocol=json.loads(cls.protocol_path.read_text())
        cls.tokenizer=AutoTokenizer.from_pretrained(cls.protocol["model_path"],local_files_only=True,trust_remote_code=False)
        cls.data=build_dataset(cls.tokenizer,cls.protocol)

    def test_exact_counts_and_role_balance(self):
        validate_dataset(self.data,self.protocol)
        self.assertEqual({s:len(r) for s,r in self.data.items()},
                         {"engineering":8,"development":32,"confirmation":64,"confirmation_reserve":64,"unrelated":16})
        for rows in self.data.values():
            for role in ["gold_city","foil_city"]:
                self.assertEqual(len(set(Counter(r[role] for r in rows).values())),1)

    def test_single_tokens_round_trip_and_continuation_alignment(self):
        ids=candidate_ids(self.tokenizer,self.protocol["data"]["cities"])
        self.assertEqual(len(ids),8)
        for rows in self.data.values():
            for row in rows:validate_case(row,self.protocol,self.tokenizer)

    def test_structured_truth_matches_actual_encoded_prompts(self):
        for rows in self.data.values():
            for row in rows:
                for state in ["C","K"]:
                    expected=encode_condition(self.tokenizer,self.protocol,row["template_id"],
                        row[f"records_{state}"],row["record_order"],row["question_subject"])
                    self.assertEqual(expected,row["conditions"][state])
                self.assertEqual(row["records_C"][row["question_subject"]],row["gold_city"])
                self.assertEqual(row["records_K"][row["question_subject"]],row["gold_city"])
                self.assertFalse(row["model_outputs_used"])

    def test_only_three_distractor_city_tokens_change(self):
        for rows in self.data.values():
            for row in rows:
                c,k=[row["conditions"][s]["input_ids"] for s in ["C","K"]]
                self.assertEqual(len(c),len(k))
                self.assertLessEqual(len(c),256)
                self.assertEqual(len(row["changed_token_positions"]),3)
                neutral=self.tokenizer(" "+row["neutral_city"],add_special_tokens=False)["input_ids"][0]
                for pos in row["changed_token_positions"]:
                    self.assertEqual(c[pos],neutral)
                    self.assertEqual(k[pos],row["foil_token_id"])

    def test_confirmation_entities_and_templates_are_disjoint(self):
        train_names={s for split in ["engineering","development"] for r in self.data[split] for s in r["records_C"]}
        heldout_names={s for split in ["confirmation","confirmation_reserve"] for r in self.data[split] for s in r["records_C"]}
        train_templates={r["template_id"] for split in ["engineering","development"] for r in self.data[split]}
        heldout_templates={r["template_id"] for split in ["confirmation","confirmation_reserve"] for r in self.data[split]}
        self.assertFalse(train_names&heldout_names)
        self.assertFalse(train_templates&heldout_templates)

    def test_unrelated_probes_keep_parent_cluster(self):
        index={r["case_id"]:r for r in self.data["development"]}
        for row in self.data["unrelated"]:
            parent=index[row["parent_case_id"]]
            self.assertEqual(row["cluster_id"],parent["cluster_id"])
            self.assertNotEqual(row["question_subject"],parent["question_subject"])
            self.assertEqual(row["records_C"],parent["records_C"])
            self.assertEqual(row["records_K"],parent["records_K"])
            self.assertNotEqual(row["target_fact_position"],parent["target_fact_position"])

    def test_bad_truth_and_wrong_alignment_are_rejected(self):
        base=self.data["engineering"][0]
        row=copy.deepcopy(base);row["records_K"][row["question_subject"]]=row["foil_city"]
        with self.assertRaises(ValueError):validate_case(row,self.protocol)
        row=copy.deepcopy(base);row["conditions"]["K"]["patch_position"]-=1
        with self.assertRaises(ValueError):validate_case(row,self.protocol)
        row=copy.deepcopy(base);row["conditions"]["C"]["input_ids"][0]+=1
        with self.assertRaises(ValueError):validate_case(row,self.protocol)

    def test_entity_overlap_is_rejected(self):
        bad=copy.deepcopy(self.data)
        bad["confirmation"][0]=copy.deepcopy(bad["development"][0])
        with self.assertRaises(ValueError):validate_dataset(bad,self.protocol)

    def test_frozen_write_is_reproducible_and_refuses_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            args=(self.data,self.protocol,self.protocol_path,self.protocol["model_path"],directory)
            first=write_dataset(*args)
            self.assertEqual(first,write_dataset(*args))
            p=Path(directory)/"engineering.jsonl";p.write_text("corrupt\n")
            with self.assertRaises(ValueError):write_dataset(*args)
            self.assertEqual(p.read_text(),"corrupt\n")

    def test_persisted_dataset_matches_current_frozen_inputs(self):
        directory=ROOT/"data/partition_causal_v1"
        manifest=json.loads((directory/"manifest.json").read_text())
        self.assertEqual(manifest["identity"]["protocol_sha256"],file_hash(self.protocol_path))
        for name,digest in manifest["identity"]["file_sha256"].items():
            self.assertEqual(digest,file_hash(directory/name))
        for split,rows in self.data.items():
            persisted=[json.loads(line) for line in (directory/(split+".jsonl")).read_text().splitlines()]
            self.assertEqual(rows,persisted)


if __name__=="__main__":unittest.main(verbosity=2)
