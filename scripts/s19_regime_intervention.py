#!/usr/bin/env python
"""Stage 4: Regime monitor + three-tier intervention during generation.

Three-tier response to regime warnings:
  Tier 1 (light, 1-2 warnings): No intervention, log warning, mark low confidence
  Tier 2 (medium, 3-5 warnings): Switch to higher temperature (1.0 -> 2.0)
  Tier 3 (heavy, >5 warnings):   Halt generation immediately

Design:
  For each pair, generate twice from the same prompt:
    (a) Baseline: greedy decode, temp=1.0, no intervention
    (b) Intervention: greedy decode with dynamic regime monitoring;
        when tier=medium, switch temp=2.0; when tier=heavy, halt

  Compare: intervention vs baseline on output length, warning dynamics,
           and regime trajectory.

Usage:
    python scripts/s19_regime_intervention.py --subtask qa --n-pairs 50
"""
from __future__ import annotations
import argparse, sys, logging, json
from pathlib import Path
import numpy as np, pandas as pd

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
from grm.hooks import RegimeCapture
from grm.utils import set_seed, gpu_info
from grm.pairs import build_chat_prefix, post_answer_slice

FAMS = ["rho_pp", "rho_pn", "rho_np", "rho_nn"]
REGIME_NAME = {0: "pp", 1: "pn", 2: "np", 3: "nn"}

# Tier thresholds
TIER_LIGHT_MAX = 2
TIER_MEDIUM_MAX = 5


class RegimeMonitor:
    """Sliding-window regime monitor for online generation."""

    def __init__(self, np_loop_thresh=0.20, window=10):
        self.np_loop_thresh = np_loop_thresh
        self.window = window
        self.dom_seq: list[int] = []
        self.warning_positions: list[int] = []
        self.tier_log: list[str] = []  # tier at each token

    def add_token(self, regime_idx: int):
        self.dom_seq.append(regime_idx)
        wc = 0
        if len(self.dom_seq) >= self.window:
            sub = self.dom_seq[-self.window:]
            np_count = sum(1 for x in sub if x == 2)
            np_starts = sum(1 for j, x in enumerate(sub) if x == 2 and j > 0)
            if np_starts == 0:
                np_starts = 1
            local_np_loop = np_count / max(np_starts, 1)
            if local_np_loop > self.np_loop_thresh:
                self.warning_positions.append(len(self.dom_seq) - 1)
                wc += 1
        # Update tier log
        n_warn = len(self.warning_positions)
        if n_warn == 0:
            tier = "none"
        elif n_warn <= TIER_LIGHT_MAX:
            tier = "light"
        elif n_warn <= TIER_MEDIUM_MAX:
            tier = "medium"
        else:
            tier = "heavy"
        self.tier_log.append(tier)
        return wc

    @property
    def warning_count(self) -> int:
        return len(self.warning_positions)

    @property
    def current_tier(self) -> str:
        n = self.warning_count
        if n == 0:
            return "none"
        elif n <= TIER_LIGHT_MAX:
            return "light"
        elif n <= TIER_MEDIUM_MAX:
            return "medium"
        else:
            return "heavy"


def _get_regime_from_capture(cap, lid, n_tokens):
    """Extract dominant regime sequence from capture output."""
    vals = []
    for f in FAMS:
        if f in cap.out[lid]:
            vals.append(float(np.asarray(cap.out[lid][f], dtype=np.float64).flatten()[0]))
        else:
            vals.append(0.0)
    return int(np.argmax(vals))


def generate_with_monitor(model, tok, cfg, prompt_text, max_new=200,
                           temperature=1.0, monitor=True,
                           intervene_temp=None, intervene_halt=True):
    """Generate tokens with optional regime monitoring and intervention.

    Args:
        intervene_temp: temperature to switch to when tier >= 'medium' (e.g. 2.0)
        intervene_halt: whether to halt when tier == 'heavy'
    """
    device = cfg.get("device", "cuda")
    layer_id = 20
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    n_prefix = len(prefix)

    generated_ids = prefix.copy()
    attention_mask = torch.ones(1, len(generated_ids), device=device)
    mon = RegimeMonitor(np_loop_thresh=cfg.get("np_loop_thresh", 0.20)) if monitor else None

    switch_seen = False
    halt_seen = False

    with torch.no_grad():
        for step in range(max_new):
            cur_temp = temperature
            if intervene_temp is not None and mon is not None:
                if mon.current_tier in ("medium", "heavy"):
                    cur_temp = intervene_temp
                    switch_seen = True

            # Forward pass
            input_ids = torch.tensor([generated_ids], dtype=torch.long, device=device)
            out = model(input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False)

            # Select next token
            logits = out.logits[0, -1, :]
            if cur_temp > 0:
                probs = torch.softmax(logits / cur_temp, dim=-1)
                next_token = torch.multinomial(probs, 1).item()
            else:
                next_token = torch.argmax(logits).item()

            if next_token == tok.eos_token_id:
                break

            generated_ids.append(next_token)
            attention_mask = torch.cat([attention_mask, torch.ones(1, 1, device=device)], dim=1)

            # Capture regime for this new token
            if monitor:
                n_gen = len(generated_ids) - n_prefix
                sl = slice(n_prefix - 1, n_prefix - 1 + n_gen)
                with RegimeCapture(
                    model, [layer_id], sl=sl, topk=8, check=False, save_topk=False,
                ) as cap:
                    model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                lid = layer_id
                dom = _get_regime_from_capture(cap, lid, n_gen)
                mon.add_token(dom)

                # Check halt condition
                if intervene_halt and mon.current_tier == "heavy":
                    halt_seen = True
                    break

    gen_ids = generated_ids[n_prefix:]
    gen_text = tok.decode(gen_ids) if gen_ids else ""
    return {
        "text": gen_text,
        "n_tokens": len(gen_ids),
        "warning_count": mon.warning_count if mon else 0,
        "current_tier": mon.current_tier if mon else "none",
        "first_warning": mon.warning_positions[0] if mon and mon.warning_positions else -1,
        "tier_history": mon.tier_log if mon else [],
        "switch_seen": switch_seen,
        "halt_seen": halt_seen,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/regime_intervention")
    ap.add_argument("--subtask", default="qa", choices=["qa", "dialogue"])
    ap.add_argument("--n-pairs", type=int, default=50)
    ap.add_argument("--np-loop-thresh", type=float, default=0.20)
    ap.add_argument("--base-temp", type=float, default=1.0)
    ap.add_argument("--intervene-temp", type=float, default=2.0,
                    help="Temperature to switch to at medium/heavy tier")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    cfg["np_loop_thresh"] = args.np_loop_thresh
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s19_intervene")
    logging.basicConfig(level=logging.INFO)
    logger.info("loaded model on %s", gpu_info())

    # Load data
    if args.subtask == "qa":
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/qa_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        max_idx = len(recs) if args.n_pairs == 0 else args.n_pairs
        for i, r in enumerate(recs[:max_idx]):
            correct = r.get("right_answer", "")
            hallucinated = r.get("hallucinated_answer", "")
            if correct and hallucinated:
                pairs.append({
                    "pair_id": f"qa-{i}",
                    "prompt": r.get("question", ""),
                    "correct": correct,
                    "hallucinated": hallucinated,
                })
    else:
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/dialogue_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        max_idx = len(recs) if args.n_pairs == 0 else args.n_pairs
        for i, r in enumerate(recs[:max_idx]):
            right = r.get("right_response", "")
            hall = r.get("hallucinated_response", "")
            if right and hall:
                pairs.append({
                    "pair_id": f"dlg-{i}",
                    "prompt": r.get("dialogue_history", ""),
                    "correct": right,
                    "hallucinated": hall,
                })
    print(f"[{args.subtask}] {len(pairs)} pairs loaded")
    print(f"Config: np_loop_thresh={args.np_loop_thresh}, "
          f"base_temp={args.base_temp}, intervene_temp={args.intervene_temp}")
    print(f"Tiers: light(1-{TIER_LIGHT_MAX}), medium({TIER_LIGHT_MAX+1}-{TIER_MEDIUM_MAX}), "
          f"heavy(>{TIER_MEDIUM_MAX})")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )

    all_results = []
    for i, p in enumerate(pairs):
        prompt = p["prompt"]
        print(f"[{i+1}/{len(pairs)}] {prompt[:40]}...", end=" ", flush=True)

        try:
            # (a) Baseline: no intervention, greedy decode
            base_out = generate_with_monitor(
                model, tok, cfg, prompt, max_new=100,
                temperature=args.base_temp,
                monitor=True, intervene_temp=None,
            )
            # (b) Intervention: temperature switch at medium tier
            intv_out = generate_with_monitor(
                model, tok, cfg, prompt, max_new=100,
                temperature=args.base_temp,
                monitor=True, intervene_temp=args.intervene_temp,
            )
        except Exception as e:
            logger.warning("Failed %s: %s", p["pair_id"], e)
            continue

        print(f"base: warn={base_out['warning_count']} tier={base_out['current_tier']} "
              f"toks={base_out['n_tokens']} "
              f"intv: warn={intv_out['warning_count']} tier={intv_out['current_tier']} "
              f"toks={intv_out['n_tokens']} switch={intv_out['switch_seen']}")

        all_results.append({
            "pair_id": p["pair_id"],
            "prompt": prompt,
            "base_text": base_out["text"],
            "base_tokens": base_out["n_tokens"],
            "base_warnings": base_out["warning_count"],
            "base_tier": base_out["current_tier"],
            "base_first_warn": base_out["first_warning"],
            "intv_text": intv_out["text"],
            "intv_tokens": intv_out["n_tokens"],
            "intv_warnings": intv_out["warning_count"],
            "intv_tier": intv_out["current_tier"],
            "intv_first_warn": intv_out["first_warning"],
            "intv_switch_seen": intv_out["switch_seen"],
            "intv_halt_seen": intv_out["halt_seen"],
            "correct_len": len(tok(p["correct"], add_special_tokens=False)["input_ids"]),
            "halluc_len": len(tok(p["hallucinated"], add_special_tokens=False)["input_ids"]),
        })

    if not all_results:
        raise RuntimeError("no results")

    df = pd.DataFrame(all_results)
    df.to_csv(res / "intervention_results.csv", index=False)

    # ── Summary ────────────────────────────────────────────────
    print(f"\n=== Regime Intervention Results ({len(df)} pairs) ===")
    print(f"\n--- Baseline (no intervention) ---")
    print(f"  warn≥1:   {(df['base_warnings']>=1).mean()*100:.1f}%")
    print(f"  warn=0:   {(df['base_warnings']==0).mean()*100:.1f}%")
    print(f"  avg tokens:  {df['base_tokens'].mean():.1f}")
    print(f"  tier dist: "
          f"none={(df['base_tier']=='none').mean()*100:.0f}% "
          f"light={(df['base_tier']=='light').mean()*100:.0f}% "
          f"medium={(df['base_tier']=='medium').mean()*100:.0f}% "
          f"heavy={(df['base_tier']=='heavy').mean()*100:.0f}%")

    print(f"\n--- Intervention (temp switch at medium+) ---")
    print(f"  temp switch triggered: {df['intv_switch_seen'].mean()*100:.1f}%")
    print(f"  halt triggered:        {df['intv_halt_seen'].mean()*100:.1f}%")
    print(f"  warn≥1:   {(df['intv_warnings']>=1).mean()*100:.1f}%")
    print(f"  avg tokens:  {df['intv_tokens'].mean():.1f}")
    print(f"  tier dist: "
          f"none={(df['intv_tier']=='none').mean()*100:.0f}% "
          f"light={(df['intv_tier']=='light').mean()*100:.0f}% "
          f"medium={(df['intv_tier']=='medium').mean()*100:.0f}% "
          f"heavy={(df['intv_tier']=='heavy').mean()*100:.0f}%")

    # Token count comparison
    print(f"\n--- Token count comparison ---")
    print(f"  Base tokens:  {df['base_tokens'].mean():.1f} ± {df['base_tokens'].std():.1f}")
    print(f"  Intv tokens:  {df['intv_tokens'].mean():.1f} ± {df['intv_tokens'].std():.1f}")
    print(f"  Diff:          {df['intv_tokens'].mean()-df['base_tokens'].mean():+.1f}")

    # Within-pair comparison
    print(f"\n--- Within-pair delta ---")
    df["token_diff"] = df["intv_tokens"] - df["base_tokens"]
    df["warn_diff"] = df["intv_warnings"] - df["base_warnings"]
    print(f"  token diff:  mean={df['token_diff'].mean():+.1f} "
          f"CI=[{df['token_diff'].mean()-1.96*df['token_diff'].sem():+.1f}, "
          f"{df['token_diff'].mean()+1.96*df['token_diff'].sem():+.1f}]")
    print(f"  warn diff:   mean={df['warn_diff'].mean():+.1f}")
    print(f"  tokens shorter: {(df['token_diff']<0).mean()*100:.1f}%")
    print(f"  tokens longer:  {(df['token_diff']>0).mean()*100:.1f}%")

    # Tier-based analysis
    print(f"\n--- By intervention tier ---")
    for tier in ["none", "light", "medium", "heavy"]:
        sub = df[df["intv_tier"] == tier]
        if len(sub) == 0:
            continue
        print(f"\n  {tier.upper()} (n={len(sub)})")
        print(f"    base tokens:  {sub['base_tokens'].mean():.1f}")
        print(f"    intv tokens:  {sub['intv_tokens'].mean():.1f}")
        print(f"    diff:         {sub['intv_tokens'].mean()-sub['base_tokens'].mean():+.1f}")

    logger.info("done: %d pairs", len(df))
    print(f"\nSaved: {res / 'intervention_results.csv'}")


if __name__ == "__main__":
    main()
