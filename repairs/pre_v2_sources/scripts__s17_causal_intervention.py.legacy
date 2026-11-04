#!/usr/bin/env python
"""Stage 2: Causal intervention on regime transitions.

Based on Stage 1 findings: hallucinated answers "get stuck" in np regime
(gate-closed, positive content) at Layer 20. This script tests whether
intervening on this pattern can reduce np self-loop probability.

Intervention design:
- Trigger condition: P(np→np) > threshold (default 0.25, based on Stage 1)
- Intervention: perturb gate_proj output to force gate open (add positive bias)
- Compare: intervention vs no-intervention on np self-loop probability

Usage:
    python scripts/s17_causal_intervention.py --subtask qa --n-pairs 20
"""
from __future__ import annotations
import argparse, sys, logging, json
from pathlib import Path
import numpy as np, pandas as pd

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
from grm.hooks import RegimeCapture
from grm.utils import set_seed, gpu_info
from grm.pairs import build_chat_prefix, post_answer_slice

FAMS = ["rho_pp", "rho_pn", "rho_np", "rho_nn"]


class RegimeInterventionHook:
    """Hook to intervene on MLP by adding bias to gate output."""

    def __init__(self, model, layer_id=20, intervention_strength=0.1):
        self.model = model
        self.layer_id = layer_id
        self.intervention_strength = intervention_strength
        self.handle = None
        self.intervention_count = 0

    def _hook_fn(self, module, input, output):
        """Intervene on MLP output by adding bias to gate component."""
        # output is the full MLP output
        # We want to increase gate_open_rate by adding bias
        if output.dim() == 3:
            # Add positive bias to encourage gate-open regime
            bias = torch.full_like(output, self.intervention_strength)
            output = output + bias
            self.intervention_count += 1
        return output

    def __enter__(self):
        mlp = self.model.model.layers[self.layer_id].mlp
        self.handle = mlp.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, *args):
        if self.handle:
            self.handle.remove()
            self.handle = None
        return False


def _collect_streaming(model, tok, cfg, prompt_text, answer_text, max_new=200,
                       intervention=None):
    """Run teacher-forcing with optional intervention."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    ans_ids = tok(answer_text, add_special_tokens=False)["input_ids"][:max_new]
    if not ans_ids:
        return None
    full_ids = prefix + ans_ids
    n_prefix = len(prefix)
    n_ans = len(ans_ids)
    full = torch.tensor([full_ids], dtype=torch.long, device=device)
    sl = post_answer_slice(n_prefix, n_ans)

    with torch.no_grad():
        if intervention:
            with intervention:
                out = model(input_ids=full, attention_mask=torch.ones_like(full),
                            use_cache=False)
        else:
            out = model(input_ids=full, attention_mask=torch.ones_like(full),
                        use_cache=False)

    # Capture regime states in SAME forward pass (with intervention if active)
    with torch.no_grad():
        if intervention:
            with intervention:
                with RegimeCapture(
                    model, cfg["layer_ids"], sl=sl, topk=8, check=False, save_topk=False,
                ) as cap:
                    out2 = model(input_ids=full, attention_mask=torch.ones_like(full),
                                 use_cache=False)
        else:
            with RegimeCapture(
                model, cfg["layer_ids"], sl=sl, topk=8, check=False, save_topk=False,
            ) as cap:
                out2 = model(input_ids=full, attention_mask=torch.ones_like(full),
                             use_cache=False)

    # Extract rho values for each layer
    lids = [int(x) for x in cfg["layer_ids"]]
    nfeat = len(lids) * len(FAMS)
    feat_per_step = np.zeros((n_ans, nfeat), dtype=np.float64)

    for li, lid in enumerate(lids):
        arr = cap.out[lid]
        for fi, fam in enumerate(FAMS):
            if fam in arr:
                feat_per_step[:, li * len(FAMS) + fi] = np.asarray(arr[fam], dtype=np.float64)

    # Compute dominant regime per token for layer 20
    layer_idx = lids.index(20) if 20 in lids else 0
    rho_layer = feat_per_step[:, layer_idx * len(FAMS) : (layer_idx + 1) * len(FAMS)]
    dom_regime = np.argmax(rho_layer, axis=1)  # (n_ans,)

    # Compute transition matrix
    n = len(dom_regime)
    if n < 2:
        return {"np_self_loop": 0.0, "regime_stuck_ratio": 0.0, "n_tokens": n}

    trans = np.zeros((4, 4))
    for i in range(n - 1):
        src, dst = dom_regime[i], dom_regime[i + 1]
        if 0 <= src < 4 and 0 <= dst < 4:
            trans[src, dst] += 1
    row_sums = trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans = trans / row_sums

    return {
        "n_tokens": n,
        "np_self_loop": float(trans[2, 2]),  # P(np→np)
        "regime_stuck_ratio": float((dom_regime == 2).mean()),  # Fraction in np
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/causal_intervention")
    ap.add_argument("--subtask", default="qa", choices=["qa", "dialogue"])
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--intervention-strength", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os; os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s17_intervene")
    logging.basicConfig(level=logging.INFO)
    logger.info("loaded model on %s", gpu_info())

    # Load data
    if args.subtask == "qa":
        path = "/home/wyj/test/surface_bias_study/repos/HaluEval/data/qa_data.json"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        for i, r in enumerate(recs[:args.n_pairs]):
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
        for i, r in enumerate(recs[:args.n_pairs]):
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

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.bfloat16,
        device_map=cfg.get("device", "cuda"),
    )

    # Run both modes: control vs intervention
    all_results = []
    for i, p in enumerate(pairs):
        prompt = p["prompt"]
        print(f"[{i+1}/{len(pairs)}] {prompt[:40]}...", end=" ", flush=True)

        # Test on hallucinated answer
        try:
            # Control
            ctrl_out = _collect_streaming(model, tok, cfg, prompt, p["hallucinated"])
            # Intervention
            intervention = RegimeInterventionHook(
                model,
                layer_id=20,
                intervention_strength=args.intervention_strength,
            )
            intv_out = _collect_streaming(model, tok, cfg, prompt, p["hallucinated"],
                                          intervention=intervention)
        except Exception as e:
            logger.warning("Failed %s: %s", p["pair_id"], e)
            continue

        diff = intv_out["np_self_loop"] - ctrl_out["np_self_loop"]
        print(f"ctrl_np={ctrl_out['np_self_loop']:.3f} "
              f"intv_np={intv_out['np_self_loop']:.3f} "
              f"diff={diff:+.3f}")

        all_results.append({
            "pair_id": p["pair_id"],
            "ctrl_np_self_loop": ctrl_out["np_self_loop"],
            "ctrl_regime_stuck": ctrl_out["regime_stuck_ratio"],
            "intv_np_self_loop": intv_out["np_self_loop"],
            "intv_regime_stuck": intv_out["regime_stuck_ratio"],
            "diff_np_loop": diff,
            "diff_stuck": intv_out["regime_stuck_ratio"] - ctrl_out["regime_stuck_ratio"],
            "intervention_count": intervention.intervention_count if intervention else 0,
        })

    if not all_results:
        raise RuntimeError("no results")

    df = pd.DataFrame(all_results)
    df.to_csv(res / "intervention_results.csv", index=False)

    # Summary stats
    print(f"\n=== Intervention Results ({len(df)} pairs) ===")
    print(f"np→np self-loop probability:")
    print(f"  Control: {df['ctrl_np_self_loop'].mean():.3f} ± {df['ctrl_np_self_loop'].std():.3f}")
    print(f"  Intervention: {df['intv_np_self_loop'].mean():.3f} ± {df['intv_np_self_loop'].std():.3f}")
    print(f"  Difference: {df['diff_np_loop'].mean():+.3f} "
          f"(t={df['diff_np_loop'].mean()/max(df['diff_np_loop'].std()/np.sqrt(len(df)), 1e-9):.2f})")

    print(f"\nRegime stuck ratio (np dominance):")
    print(f"  Control: {df['ctrl_regime_stuck'].mean()*100:.1f}%")
    print(f"  Intervention: {df['intv_regime_stuck'].mean()*100:.1f}%")
    print(f"  Difference: {df['diff_stuck'].mean()*100:+.1f}%")

    logger.info("done: %d pairs, mean np_loop diff=%+.3f",
                len(df), df['diff_np_loop'].mean())


if __name__ == "__main__":
    main()
