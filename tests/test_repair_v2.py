"""CPU regressions for the audited scientific/engineering failure modes."""
from pathlib import Path
import sys
import tempfile
import unittest
import json
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from grm.hooks import RegimeCapture
from grm.interventions import ProjectionIntervention
from grm.measurements import state_positions, trajectory_metrics, attention_entropy, measure_sequence
from grm.transitions import (transition_counts, transition_matrix, self_loop, sliding_self_loop,
                             monitor_summary, first_divergence, joint_transition_kl)
from grm.temporal import granger_test
from grm.evaluate import group_cv_predict
from grm.analysis_v2 import evaluate_frame, feature_groups
from grm.generation import generate_with_monitor, RegimeMonitor, _get_regime_from_capture
from grm.run_store import RunStore
from grm.streaming_v2 import collect_tokens, span_token_labels, evaluate_characters


class Tokenizer:
    eos_token_id = 31
    is_fast = True
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs.get("enable_thinking") is False
        return [1, 2, 3, 4]
    def __call__(self, text, **kwargs):
        out = {"input_ids": [5+ord(c)%20 for c in text]}
        if kwargs.get("return_offsets_mapping"):
            out["offset_mapping"] = [(i, i+1) for i in range(len(text))]
        return out
    def decode(self, ids, **kwargs):
        return "".join(chr(65+int(x)%26) for x in ids)


def tiny_model():
    torch.manual_seed(123)
    cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=24,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=8, max_position_embeddings=128, eos_token_id=31,
                      attention_dropout=0.0)
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).eval()
    model.requires_grad_(False)
    return model


CFG = {"layer_ids": [0, 1], "monitor_layer": 0, "system_prompt": "test", "window": 2}


class TransitionTests(unittest.TestCase):
    def test_isolated_np_is_not_loop(self):
        self.assertEqual(self_loop([0, 2, 0, 0])[0], 0)
        self.assertEqual(self_loop([2, 2, 0])[0], .5)

    def test_missing_departure_not_zero(self):
        self.assertTrue(np.isnan(self_loop([0, 0, 2])[0]))
        self.assertTrue(np.isnan(transition_matrix([0, 0])[2]).all())
        self.assertEqual(transition_counts([2, -1, 2]).sum(), 0)

    def test_no_future_backfill(self):
        a, _ = sliding_self_loop([2,2,2,2,2], window=3)
        b, _ = sliding_self_loop([2,2,2,0,0], window=3)
        np.testing.assert_equal(a[:3], b[:3])
        self.assertTrue(np.isnan(a[:2]).all())
        short, _ = sliding_self_loop([2, 2], window=3)
        self.assertTrue(np.isnan(short).all())

    def test_zero_difference_has_no_onset(self):
        self.assertIsNone(first_divergence([0,0,0], [0,0,0]))
        self.assertIsNone(first_divergence([np.nan], [0]))
        self.assertEqual(first_divergence([0,.2], [0,.3]), 1)

    def test_monitor_and_offline_identical(self):
        seq = [0,2,0,2,2,2,2,0,2]
        monitor = RegimeMonitor(window=3)
        for s in seq:
            monitor.add_token(s)
        self.assertEqual(monitor.warning_positions, monitor_summary(seq, window=3)["warning_positions"])

    def test_joint_kl_valid(self):
        a, b = np.eye(4), np.ones((4,4))
        self.assertEqual(joint_transition_kl(a,a), 0)
        self.assertGreater(joint_transition_kl(a,b), 0)
        self.assertTrue(np.isnan(joint_transition_kl(a,np.zeros((4,4)))))


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = tiny_model()

    def test_alignment_and_boundary_effect(self):
        self.assertEqual(state_positions(4,3), [4,5,6])
        self.assertEqual(state_positions(4,3,"pre"), [3,4,5])
        self.assertEqual(state_positions(4,3,"pre_no_boundary"), [4,5])
        self.assertEqual(state_positions(4,2,head_k=3), [])
        h = torch.tensor([[200.,0.], [150.,0.], [150.,0.]])
        self.assertLess(trajectory_metrics(h)["norm_trend"], -20)
        self.assertAlmostEqual(trajectory_metrics(h[1:])["norm_trend"], 0)

    def test_actual_attention_matches_forward(self):
        tok = Tokenizer()
        features, trace = measure_sequence(self.model,tok,CFG,"q","abcd",attention=True,window=2)
        ids = torch.tensor([[1,2,3,4]+tok("abcd")["input_ids"]])
        with torch.no_grad():
            out = self.model(ids,output_attentions=True,use_cache=False)
        ent, normalized = attention_entropy(out.attentions[0], [4,5,6,7])
        self.assertAlmostEqual(features["attn_entropy_L0"], ent)
        self.assertAlmostEqual(features["attn_entropy_normalized_L0"], normalized)
        self.assertEqual(float(torch.triu(out.attentions[0][0,0],diagonal=1).abs().max()), 0)
        self.assertEqual(len(trace["semantic"]["post"]["positions"]), 4)
        self.assertTrue(np.isfinite(features["L0_semantic_drift"]))

    def test_shared_prefix_causality(self):
        with torch.no_grad():
            a=self.model(torch.tensor([[1,2,3,4,5,6]]),use_cache=False).logits
            b=self.model(torch.tensor([[1,2,3,4,7,8]]),use_cache=False).logits
        torch.testing.assert_close(a[:,:4], b[:,:4])

    def test_native_bfloat16_capture(self):
        model=tiny_model().to(torch.bfloat16)
        features,trace=measure_sequence(model,Tokenizer(),CFG,"q","abcd",attention=True,window=2)
        self.assertTrue(np.isfinite(features["attn_entropy_L0"]))
        rho=np.array([trace["layers"]["0"][k] for k in ["rho_pp","rho_pn","rho_np","rho_nn"]])
        np.testing.assert_allclose(rho.sum(axis=0),1,atol=1e-5)

    def test_capture_uses_actual_projection_once(self):
        mlp = self.model.model.layers[0].mlp
        x = torch.randn(1,4,16)
        calls=[]
        handle=mlp.gate_proj.register_forward_hook(lambda *args: calls.append(1))
        try:
            with RegimeCapture(self.model,[0],save_topk=False,save_tensors=True) as cap:
                out=mlp(x)
            self.assertEqual(len(calls),1)
            record=cap.out[0]
            torch.testing.assert_close(mlp.down_proj(record["actual_product"]),out[0])
        finally:
            handle.remove()

    def test_gate_bias_scale_and_input_noise_reach_real_computation(self):
        mlp=self.model.model.layers[0].mlp
        x=torch.randn(1,4,16)
        with RegimeCapture(self.model,[0],save_topk=False,save_tensors=True) as baseline:
            control=mlp(x)
        g0=baseline.out[0]["actual_gate"]
        for kind,strength in [("gate_bias",2.),("gate_scale",2.),("input_noise",.5)]:
            # Observer can be installed before the intervention; prepend still
            # guarantees that it sees the real transformed projection.
            with RegimeCapture(self.model,[0],save_topk=False,save_tensors=True) as cap, ProjectionIntervention(self.model,0,kind,strength):
                changed=mlp(x)
            self.assertGreater(float((changed-control).abs().max()),0)
            self.assertGreater(float((cap.out[0]["actual_gate"]-g0).abs().max()),0)
            if kind == "gate_bias":
                torch.testing.assert_close(cap.out[0]["actual_gate"],g0+2)
            if kind == "gate_scale":
                torch.testing.assert_close(cap.out[0]["actual_gate"],g0*2)
        with ProjectionIntervention(self.model,0,"input_noise",0):
            torch.testing.assert_close(mlp(x),control,rtol=0,atol=0)
        with ProjectionIntervention(self.model,0,"gate_scale",1):
            torch.testing.assert_close(mlp(x),control,rtol=0,atol=0)

    def test_batch_is_never_silently_dropped(self):
        with self.assertRaises(ValueError), RegimeCapture(self.model,[0]):
            self.model.model.layers[0].mlp(torch.randn(2,3,16))

    def test_capture_selects_latest_token(self):
        fake=SimpleNamespace(out={0:{name:torch.tensor([float(i==0),float(i==2)]) for i,name in enumerate(["rho_pp","rho_pn","rho_np","rho_nn"])}})
        self.assertEqual(_get_regime_from_capture(fake,0),2)

    def test_generation_observes_each_emitted_token_and_has_real_control(self):
        # Prevent EOS to exercise the cap and final-token observation.
        old=self.model.generation_config.eos_token_id
        self.model.generation_config.eos_token_id=None
        try:
            baseline=generate_with_monitor(self.model,Tokenizer(),CFG,"q",max_new=8,temperature=0,intervene_halt=False)
            self.assertEqual(baseline["n_tokens"],8)
            self.assertEqual(len(baseline["dom_regime_seq"]),8)
            self.assertFalse(baseline["halt_seen"])
            repeated=generate_with_monitor(self.model,Tokenizer(),CFG,"q",max_new=8,temperature=0,intervene_halt=False)
            self.assertEqual(baseline["token_ids"],repeated["token_ids"])
        finally:
            self.model.generation_config.eos_token_id=old

    def test_unicode_offsets_and_token_features(self):
        text="a中🙂b"
        rows, offsets=collect_tokens(self.model,Tokenizer(),CFG,"q",text,window=2)
        self.assertEqual(span_token_labels(offsets,[(1,3)],len(text)),[0,1,1,0])
        self.assertEqual(rows[2]["char_start"],2)
        self.assertTrue(np.isnan(rows[0]["L0_rho_np"]))
        self.assertTrue(np.isfinite(rows[1]["L0_rho_np"]))


class EvaluationTests(unittest.TestCase):
    def test_explicit_leakage_rejected(self):
        with self.assertRaises(ValueError):
            group_cv_predict(np.arange(8).reshape(-1,1),[0,1]*4,[0,0,1,1,2,2,3,3],splits=[(np.array([0,2,4,6]),np.array([1,3,5,7]))])

    def test_fixed_cohort_grouped_folds_and_unions(self):
        rows=[]
        for i in range(15):
            for side,y in [("correct",0),("halluc",1)]:
                rows.append({"pair_id":str(i),"answer_type":side,"n_tokens":2+i%4,
                    "norm_trend":np.nan if i==0 else y+i*.01,"cosine_sim_mean":y+i*.02,
                    "rho_np":.2+y*.1,"abs_mass":20+i})
        frame=pd.DataFrame(rows)
        families=feature_groups(frame)
        self.assertEqual(set(families["regime+semantic"]),set(families["regime"])|set(families["semantic"]))
        with tempfile.TemporaryDirectory() as tmp:
            metrics=evaluate_frame(frame,tmp,rounds=8)
            self.assertEqual(metrics.n_sequences.nunique(),1)
            oof=pd.read_csv(Path(tmp)/"oof_predictions.csv")
            self.assertTrue(oof.groupby("pair_id").fold.nunique().eq(1).all())
            self.assertTrue(oof.notna().all().all())

    def test_protocol_resume_rejects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=RunStore(tmp,{"source":"a"});a.save("pair",{"value":float("nan")})
            self.assertIsNone(RunStore(tmp,{"source":"a"}).load("pair")["value"])
            with self.assertRaises(ValueError):RunStore(tmp,{"source":"b"})
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"old.csv").write_text("legacy")
            with self.assertRaises(ValueError):RunStore(tmp,{"source":"a"})

    def test_full_cpu_pipeline_and_resume_without_loading_model(self):
        from grm import experiment_v2
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=root/"qa_data.json"
            data.write_text("\n".join(json.dumps({"question":f"q{i}","knowledge":"facts",
                "right_answer":"abcd", "hallucinated_answer":"efghij"}) for i in range(10)))
            cfg={**CFG,"model_name":"random_test_model","device":"cpu","halueval_path":str(data),"dtype":"float32","max_length":128}
            cfg_path=root/"config.json";cfg_path.write_text(json.dumps(cfg))
            args=["s24_integration.py","--config",str(cfg_path),"--workdir",str(root/"run"),
                  "--n-pairs","10","--rounds","8","--window","2","--device","cpu"]
            with patch.object(sys,"argv",args), patch.object(experiment_v2,"model_identity",return_value={"random_test":True}), \
                 patch.object(experiment_v2,"package_versions",return_value={"test":True}), \
                 patch.object(experiment_v2,"load_model",return_value=(tiny_model(),Tokenizer())):
                experiment_v2.main("integration")
            output=root/"run/results"
            self.assertEqual(json.loads((output/"status.json").read_text())["status"],"complete")
            self.assertEqual(len(list((output/"checkpoints").glob("*.json"))),10)
            with patch.object(sys,"argv",args+["--analyze-only"]), patch.object(experiment_v2,"model_identity",return_value={"random_test":True}), \
                 patch.object(experiment_v2,"package_versions",return_value={"test":True}), \
                 patch.object(experiment_v2,"load_model",side_effect=AssertionError("resume must not load model")):
                experiment_v2.main("integration")
            self.assertEqual(json.loads((output/"status.json").read_text())["status"],"complete")

    def test_granger_lags_predict_without_runtime_error(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=400);y=rng.normal(scale=.1,size=400)
        y[1:]+=2*x[:-1]
        stat,p=granger_test(x,y,2)
        self.assertGreater(stat,1)
        self.assertLess(p,.001)
        self.assertTrue(np.isnan(granger_test(np.ones(30),np.ones(30),2)[0]))

    def test_character_scores_are_actual_characters(self):
        rec=[{"id":"a","model_output_text":"abcd","hard_labels":[[2,4]]}]
        oof=pd.DataFrame([{"pair_id":"a","char_start":0,"char_end":2,"baseline+regime":.1},
                          {"pair_id":"a","char_start":2,"char_end":4,"baseline+regime":.9}])
        with tempfile.TemporaryDirectory() as tmp:
            evaluate_characters(rec,oof,Path(tmp),8,0)
            scores=pd.read_csv(Path(tmp)/"character_oof_scores.csv")
            self.assertEqual(len(scores),4)
            self.assertEqual(scores.label.tolist(),[0,0,1,1])

    def test_streaming_pipeline_saves_oof_without_pair_leakage(self):
        from grm import streaming_v2
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/"qa_data.json"
            data.write_text("\n".join(json.dumps({"question":f"q{i}","right_answer":"abcd",
                "hallucinated_answer":"efghij"}) for i in range(10)))
            cfg={**CFG,"model_name":"random_test","halueval_path":str(data),"device":"cpu","max_length":128}
            path=root/"cfg.json";path.write_text(json.dumps(cfg))
            argv=["s11_streaming_detector.py","--config",str(path),"--workdir",str(root/"run"),"--n-pairs","10","--rounds","8"]
            with patch.object(sys,"argv",argv),patch.object(streaming_v2,"model_identity",return_value={"random":True}), \
                 patch.object(streaming_v2,"package_versions",return_value={"test":True}), \
                 patch.object(streaming_v2,"load_model",return_value=(tiny_model(),Tokenizer())):
                streaming_v2.main("qa")
            oof=pd.read_csv(root/"run/results/oof_predictions.csv")
            self.assertTrue(oof.groupby("pair_id").fold.nunique().eq(1).all())
            self.assertEqual(json.loads((root/"run/results/status.json").read_text())["status"],"complete")

    def test_intervention_pipeline_records_real_changes(self):
        from grm import intervention_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/"qa_data.json"
            data.write_text(json.dumps({"question":"q","right_answer":"abcd","hallucinated_answer":"efghij"}))
            cfg={**CFG,"model_name":"random_test","halueval_path":str(data),"device":"cpu","max_length":128}
            path=root/"cfg.json";path.write_text(json.dumps(cfg))
            argv=["s17_causal_intervention.py","--config",str(path),"--workdir",str(root/"run"),"--n-pairs","1","--layer-id","0","--layers","0,1","--intervention-strength","2"]
            with patch.object(sys,"argv",argv),patch.object(intervention_experiment,"model_identity",return_value={"random":True}), \
                 patch.object(intervention_experiment,"package_versions",return_value={"test":True}), \
                 patch.object(intervention_experiment,"load_model",return_value=(tiny_model(),Tokenizer())):
                intervention_experiment.main("gate_bias")
            results=json.loads((root/"run/results/results.json").read_text())
            self.assertEqual(len(results),2)
            for row in results:
                self.assertGreater(row["diagnostics"]["gate_abs_mean_max_abs_delta"],0)
                self.assertGreater(row["intervention_calls"],0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
