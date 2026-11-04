"""Resumable intervention/generation engineering experiments, protocol v2."""
import argparse
import os

import numpy as np
import pandas as pd

from grm.config import load_cfg, project_root, work_root
from grm.data_v2 import load_pairs
from grm.experiment_v2 import model_identity
from grm.generation import generate_with_monitor
from grm.interventions import ProjectionIntervention
from grm.measurements import PROTOCOL, measure_sequence
from grm.model_io import load_model
from grm.run_store import RunStore, atomic_json, file_hash, source_hashes
from grm.utils import package_versions, set_seed


def main(kind="gate_bias"):
    p = argparse.ArgumentParser(description=f"Protocol v2 {kind}: actual computational effects, not factuality validation")
    p.add_argument("--config")
    p.add_argument("--workdir", default=f"experiments/intervention_{kind}_v2")
    p.add_argument("--subtask", choices=["qa", "dialogue", "summarization"], default="qa")
    p.add_argument("--n-pairs", type=int, default=20)
    p.add_argument("--max-new", "--max-new-tokens", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-id", default="2")
    p.add_argument("--device", choices=["cpu", "cuda"])
    if kind != "generation":
        p.add_argument("--layers", help="comma-separated capture layer ids; intervention layer is always included")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--np-loop-thresh", type=float, default=.20)
    p.add_argument("--analyze-only", action="store_true")
    if kind == "gate_bias":
        p.add_argument("--intervention-strength", type=float, default=.1)
    if kind == "scale":
        p.add_argument("--scale", type=float, default=1.5)
        p.add_argument("--target", choices=["gate", "up"], default="gate")
    if kind == "input_noise":
        p.add_argument("--noise-scale", type=float, default=.1)
    p.add_argument("--layer-id", type=int, default=20)
    if kind == "generation":
        p.add_argument("--base-temp", type=float, default=0.)
        p.add_argument("--intervene-temp", type=float, default=2.)
    args = p.parse_args()
    if args.max_new < 1 or args.window < 2 or not 0 <= args.np_loop_thresh <= 1 or args.layer_id < 0:
        raise ValueError("invalid sequence/window/threshold/layer parameters")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    cfg = load_cfg(args.config)
    if args.device:
        cfg["device"] = args.device
    if getattr(args, "layers", None):
        cfg["layer_ids"] = [int(x) for x in args.layers.split(",")]
    cfg.update(monitor_layer=args.layer_id, window=args.window, np_loop_thresh=args.np_loop_thresh)
    cfg["layer_ids"] = list(dict.fromkeys([*cfg["layer_ids"], args.layer_id]))
    pairs, path = load_pairs(cfg, args.subtask, args.n_pairs)
    store = RunStore(work_root(cfg, args.workdir)/"results", {"protocol": PROTOCOL,
        "kind": kind, "cfg": cfg, "arguments": {k:v for k,v in vars(args).items() if k != "analyze_only"},
        "data_sha256": file_hash(path), "sources": source_hashes(project_root()),
        "model": model_identity(cfg), "packages": package_versions()})
    todo = [r for r in pairs if store.load(r["pair_id"]) is None]
    model = tok = None
    if todo and not args.analyze_only:
        store.status("loading_model", pending=len(todo))
        model, tok = load_model(cfg)
    results, failures = [], []
    for i, pair in enumerate(pairs):
        key = pair["pair_id"]
        store.status("running", current=key, completed=i, total=len(pairs))
        cached = store.load(key)
        if cached is None:
            try:
                if args.analyze_only:
                    raise ValueError("missing checkpoint")
                rows = []
                if kind == "generation":
                    ctrl = generate_with_monitor(model, tok, cfg, pair["prompt"], args.max_new,
                        args.base_temp, intervene_halt=False, seed=args.seed+i)
                    edit = generate_with_monitor(model, tok, cfg, pair["prompt"], args.max_new,
                        args.base_temp, intervene_temp=args.intervene_temp, intervene_halt=True, seed=args.seed+i)
                    rows.append({"pair_id": key, "control": ctrl, "intervention": edit,
                                 "token_count_delta": edit["n_tokens"]-ctrl["n_tokens"],
                                 "factuality_evaluated": False})
                else:
                    actual_kind = f"{args.target}_scale" if kind == "scale" else kind
                    strength = args.scale if kind == "scale" else args.noise_scale if kind == "input_noise" else args.intervention_strength
                    for side in ["correct", "hallucinated"]:
                        set_seed(args.seed+i)
                        control, trace_c = measure_sequence(model, tok, cfg, pair["prompt"], pair[side], args.max_new,
                            semantic=False, window=args.window, threshold=args.np_loop_thresh)
                        set_seed(args.seed+i)
                        intervention = ProjectionIntervention(model, args.layer_id, actual_kind, strength)
                        changed, trace_i = measure_sequence(model, tok, cfg, pair["prompt"], pair[side], args.max_new,
                            semantic=False, intervention=intervention, window=args.window, threshold=args.np_loop_thresh)
                        deltas = {}
                        for name in ["gate_abs_mean", "up_abs_mean", "abs_mass", "mlp_output_abs_mean", *["rho_pp", "rho_pn", "rho_np", "rho_nn"]]:
                            a = np.array(trace_c["layers"][str(args.layer_id)][name])
                            b = np.array(trace_i["layers"][str(args.layer_id)][name])
                            deltas[name+"_max_abs_delta"] = float(np.max(np.abs(a-b)))
                        deltas["target_logprob_max_abs_delta"] = float(np.max(np.abs(np.array(trace_c["token_logprob"])-trace_i["token_logprob"])))
                        rows.append({"pair_id": key, "answer_type": side, "kind": actual_kind,
                            "strength": strength, "intervention_calls": intervention.intervention_count,
                            "control": control, "intervention": changed, "diagnostics": deltas,
                            "control_trace": trace_c, "intervention_trace": trace_i,
                            "scope": "teacher_forced_computational_effect_not_generated_factuality"})
                cached = {"rows": rows}
                store.save(key, cached)
            except Exception as exc:
                failures.append({"pair_id": key, "error": f"{type(exc).__name__}: {exc}"})
                atomic_json(store.root/"failures.json", failures)
                print(f"ERROR {key}: {exc}", flush=True)
                continue
        results.extend(cached["rows"])
        print(f"[{i+1}/{len(pairs)}] {key} saved/reused", flush=True)
    atomic_json(store.root/"results.json", results)
    if results:
        pd.json_normalize(results, sep=".").to_csv(store.root/"intervention_results.csv", index=False)
    atomic_json(store.root/"failures.json", failures)
    store.status("complete_with_errors" if failures else "complete", completed=len(pairs)-len(failures), failed=len(failures))
    if failures:
        raise RuntimeError("incomplete intervention run; see failures.json")
