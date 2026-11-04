#!/usr/bin/env python
"""Smoke test: model, MLP recomputation, gate sign, teacher-forcing alignment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, resolve_path
from grm.data import ensure_halueval, load_halueval_records
from grm.hooks import RegimeCapture, capture_shapes
from grm.model_io import load_model, model_device
from grm.pairs import (
    answer_logit_slice,
    build_chat_prefix,
    build_pair_sequences,
    check_prefix_identical,
    post_answer_slice,
)
from grm.utils import gpu_info, package_versions, save_json, set_seed, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    set_seed(cfg["seed"])
    logger = setup_logging("s00_smoke", str(PROJECT_ROOT / "results" / "logs" / "s00_smoke.log"))

    model, tok = load_model(cfg)
    device = model_device(model)
    d_ff = int(model.config.intermediate_size)
    n_layers = int(model.config.num_hidden_layers)
    lid = int(cfg["layer_ids"][0])

    report = {
        "model_name": cfg["model_name"],
        "n_layers": n_layers,
        "d_ff": d_ff,
        "layer_ids": cfg["layer_ids"],
        "device": str(device),
        "versions": package_versions(),
        "gpu": gpu_info(),
    }

    # --- 1. MLP recomputation and gate sign ---------------------------------
    text = "请用一句话介绍长江。"
    ids = tok(text, return_tensors="pt").to(device)
    mlp = model.model.layers[lid].mlp
    captured = {}

    def hook(module, inputs, output):
        x = inputs[0]
        g = module.gate_proj(x)
        v = module.up_proj(x)
        rec = module.down_proj(module.act_fn(g) * v)
        captured["diff"] = float((rec - output).abs().max().item())
        captured["g_min"] = float(g.min().item())
        captured["g_neg_frac"] = float((g < 0).float().mean().item())

    h = mlp.register_forward_hook(hook)
    with torch.no_grad():
        model(input_ids=ids.input_ids, attention_mask=ids.attention_mask, use_cache=False)
    h.remove()

    # --- 2. Regime statistics and completeness ------------------------------
    with torch.no_grad(), RegimeCapture(
        model, [lid], sl=None, topk=16, check=True, save_topk=True, topk_positions=8
    ) as cap:
        model(input_ids=ids.input_ids, attention_mask=ids.attention_mask, use_cache=False)
    stats = cap.out[lid]
    rho_err = float((stats["rho_sum"] - 1.0).abs().max().item())

    report["mlp_recompute_maxdiff"] = captured["diff"]
    report["gate_min"] = captured["g_min"]
    report["gate_neg_frac"] = captured["g_neg_frac"]
    report["rho_sum_max_err"] = rho_err
    report["capture_shapes"] = capture_shapes(cap)

    # --- 3. HaluEval pair construction and prompt consistency --------------
    path, prov = ensure_halueval(cfg, cfg.get("subtask", "qa"))
    records = load_halueval_records(path, cfg.get("subtask", "qa"))
    rec = records[0]
    pair = build_pair_sequences(
        tok,
        rec["prompt_text"],
        rec["correct"],
        rec["hallucinated"],
        cfg["system_prompt"],
    )
    prefix_diffs = check_prefix_identical(
        model,
        cfg["layer_ids"],
        pair["ids_correct"],
        pair["ids_hallucinated"],
        pair["ans_start"],
        tol=1e-2,
    )
    report["prompt_prefix_maxdiff"] = max(prefix_diffs.values())
    report["pair"] = {
        "pair_id": rec["pair_id"],
        "correct": rec["correct"],
        "hallucinated": rec["hallucinated"],
        "ans_start": pair["ans_start"],
        "len_correct": pair["len_correct"],
        "len_hallucinated": pair["len_hallucinated"],
        "common_len": pair["common_len"],
    }
    report["provenance"] = prov

    # --- 4. Greedy generation -> teacher-forcing alignment ------------------
    prompt_text = rec["prompt_text"]
    prefix = build_chat_prefix(tok, prompt_text, cfg["system_prompt"])
    prompt_ids = torch.tensor([prefix], dtype=torch.long, device=device)
    with torch.no_grad():
        gen = model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=8,
            min_new_tokens=4,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )
    answer_ids = gen[0, len(prefix):].tolist()
    if not answer_ids:
        raise AssertionError("greedy generation produced no answer tokens")
    full = torch.tensor([prefix + answer_ids], dtype=torch.long, device=device)
    sl = post_answer_slice(len(prefix), len(answer_ids))
    logit_sl = answer_logit_slice(len(prefix), len(answer_ids))
    with torch.no_grad(), RegimeCapture(
        model, cfg["layer_ids"], sl=sl, topk=16, check=True,
        save_topk=False,
    ) as cap2:
        outs = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False)
    pred = outs.logits[0, logit_sl, :].argmax(-1).tolist()
    matches = sum(int(a == b) for a, b in zip(pred, answer_ids))
    match_rate = matches / len(answer_ids)
    report["generation"] = {
        "answer_text": tok.decode(answer_ids),
        "n_tokens": len(answer_ids),
        "pred": pred,
        "answer_ids": answer_ids,
        "match_rate": match_rate,
        "capture_len": int(cap2.out[cfg["layer_ids"][0]]["rho_nn"].numel()),
    }

    # --- 5. Assertions ------------------------------------------------------
    assert d_ff == int(model.config.intermediate_size), "d_ff mismatch"
    assert n_layers == int(model.config.num_hidden_layers), "layer count mismatch"
    assert captured["diff"] < 5e-2, f"MLP recompute diff too large: {captured['diff']:.3e}"
    assert captured["g_neg_frac"] > 0.05, "gate_proj negative fraction <= 5%; wrong capture point?"
    assert rho_err < 1e-5, f"rho completeness error too large: {rho_err:.3e}"
    assert report["prompt_prefix_maxdiff"] < 1e-2, "prompt activations differ across pair"
    assert match_rate >= 0.99, f"teacher-forcing alignment failed: match_rate={match_rate:.3f}"

    save_json(report, PROJECT_ROOT / "results" / "engineering_v2" / "smoke.json")
    logger.info("smoke report: %s", json.dumps(report, ensure_ascii=False, indent=2))
    print("\nSMOKE PASSED")


if __name__ == "__main__":
    main()
