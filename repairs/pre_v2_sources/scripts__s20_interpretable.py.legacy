#!/usr/bin/env python
""" interpretable_hallucination.py — 幻觉可解释性分析框架

四个分析层级：
  L1 Attention: 注意力头活动模式、熵、流向
  L2 Embedding: 隐藏状态轨迹、语义漂移、token 相似度
  L3 MLP/Knowledge: gate/nn regime 激活模式、知识检索异常
  L4 Causal:  Granger 因果、中介效应、do-calculus 干预

Usage:
    python scripts/s20_interpretable.py --subtask qa --n-pairs 20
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


# ================================================================
# L1: Attention Analysis
# ================================================================

def analyze_attention(model, tok, cfg, prompt_text, answer_text, max_new=50):
    """Analyze attention patterns during teacher-forcing."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    ans_ids = tok(answer_text, add_special_tokens=False)["input_ids"][:max_new]
    if not ans_ids:
        return None
    full_ids = prefix + ans_ids
    n_prefix = len(prefix)
    n_ans = len(ans_ids)
    full = torch.tensor([full_ids], dtype=torch.long, device=device)
    cfg_attn = model.config

    results = {
        "attention_entropy": {},     # layer -> avg entropy per answer token
        "attention_focus": {},       # layer -> % of attention mass on prompt vs answer
        "head_activity": {},         # layer -> which heads are most/least active
        "attention_flow": {},        # layer -> attention from answer to prompt ratio
    }

    with torch.no_grad():
        out = model(input_ids=full, output_hidden_states=True)

    hidden_states = out.hidden_states  # (37, 1, seq_len, hidden)

    for layer_idx in range(cfg_attn.num_hidden_layers):
        layer = model.model.layers[layer_idx]
        h = hidden_states[layer_idx]  # (1, seq_len, hidden)

        # Compute attention manually for analysis
        q = layer.self_attn.q_proj(h)
        k = layer.self_attn.k_proj(h)
        v = layer.self_attn.v_proj(h)

        q = q.view(1, n_prefix + n_ans, cfg_attn.num_attention_heads,
                   cfg_attn.head_dim).transpose(1, 2)
        k = k.view(1, n_prefix + n_ans, cfg_attn.num_key_value_heads,
                   cfg_attn.head_dim).transpose(1, 2)
        v = v.view(1, n_prefix + n_ans, cfg_attn.num_key_value_heads,
                   cfg_attn.head_dim).transpose(1, 2)

        n_rep = cfg_attn.num_attention_heads // cfg_attn.num_key_value_heads
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(cfg_attn.head_dim)
        attn_weights = torch.softmax(scores, dim=-1)  # (1, heads, seq, seq)

        # 1. Attention entropy per head per answer position
        ans_pos = torch.arange(n_prefix - 1, n_prefix - 1 + n_ans, device=device)
        entropy_per_head = []
        for h_idx in range(cfg_attn.num_attention_heads):
            att = attn_weights[0, h_idx, :, :]  # (seq_len, seq_len) for this head
            # entropy of each row (each token's attention distribution)
            ent = -(att * torch.log(att + 1e-10)).sum(dim=-1)  # (seq_len,)
            # Only average over answer positions
            ans_ent = ent[ans_pos - (n_prefix - 1)]  # (n_ans,)
            entropy_per_head.append(ans_ent.mean().item())

        results["attention_entropy"][layer_idx] = {
            "mean": np.mean(entropy_per_head),
            "std": np.std(entropy_per_head),
            "min": np.min(entropy_per_head),
            "max": np.max(entropy_per_head),
        }

        # 2. Attention focus: how much mass on prompt vs answer
        prompt_end = n_prefix - 1  # last prompt token index
        ans_start_idx = n_prefix - 1  # first answer token index (includes the prompt's last token which predicts first answer)
        focus_on_prompt = attn_weights[0, :, ans_start_idx:, :prompt_end].mean().item()
        focus_on_answer = attn_weights[0, :, ans_start_idx:, ans_start_idx:].mean().item()
        results["attention_focus"][layer_idx] = {
            "prompt_mass": focus_on_prompt,
            "answer_mass": focus_on_answer,
            "prompt_ratio": focus_on_prompt / max(focus_on_prompt + focus_on_answer, 1e-10),
        }

        # 3. Head activity: which heads attend most/least
        avg_activity = np.mean(entropy_per_head)
        results["head_activity"][layer_idx] = {
            "most_focused": int(np.argmin(entropy_per_head)),  # lowest entropy = most focused
            "most_diffuse": int(np.argmax(entropy_per_head)),
            "focused_entropy": float(np.min(entropy_per_head)),
            "diffuse_entropy": float(np.max(entropy_per_head)),
        }

        # 4. Attention flow: answer token i attending to answer token i-1
        if n_ans > 1:
            self_attention = []
            for i in range(1, n_ans):
                pos = ans_start_idx + i
                prev_pos = ans_start_idx + i - 1
                sa = attn_weights[0, :, pos, prev_pos].mean().item()
                self_attention.append(sa)
            results["attention_flow"][layer_idx] = {
                "self_attention_ratio": np.mean(self_attention),
                "self_attention_std": np.std(self_attention),
            }

    return results


# ================================================================
# L2: Embedding Analysis
# ================================================================

def analyze_embeddings(model, tok, cfg, prompt_text, answer_text, max_new=50):
    """Analyze hidden state trajectories and semantic drift."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    ans_ids = tok(answer_text, add_special_tokens=False)["input_ids"][:max_new]
    if not ans_ids:
        return None
    full_ids = prefix + ans_ids
    n_prefix = len(prefix)
    n_ans = len(ans_ids)
    full = torch.tensor([full_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model(input_ids=full, output_hidden_states=True)

    hidden_states = out.hidden_states  # (37, 1, seq_len, hidden)
    results = {
        "token_cosine_similarity": [],  # per-answer-token cosine similarity to previous
        "hidden_norm_trajectory": [],   # per-layer norm of answer tokens
        "semantic_drift": {},           # layer -> total drift from first to last answer token
        "representation_stability": {}, # layer -> variance of norms across answer tokens
    }

    # Token-to-token cosine similarity (last layer)
    last_h = hidden_states[-1][0, n_prefix - 1:]  # (n_prefix + n_ans, hidden)
    ans_h = last_h[n_prefix - 1:]  # answer tokens only
    if len(ans_h) >= 2:
        cos_sims = []
        for i in range(1, len(ans_h)):
            sim = F.cosine_similarity(ans_h[i-1:i], ans_h[i:i+1], dim=-1).item()
            cos_sims.append(sim)
        results["token_cosine_similarity"] = cos_sims

    # Per-layer hidden norm trajectory
    for li in range(len(hidden_states) - 1):
        h = hidden_states[li + 1][0, n_prefix - 1:]  # answer tokens at layer li+1
        norms = h.norm(dim=-1).tolist()
        results["hidden_norm_trajectory"].append({
            "layer": li,
            "norms": norms,
            "mean": np.mean(norms),
            "std": np.std(norms),
        })

        # Semantic drift: distance from first to last answer token
        if len(norms) >= 2:
            first_h = hidden_states[li + 1][0, n_prefix - 1]
            last_h_token = hidden_states[li + 1][0, n_prefix - 1 + len(norms) - 1]
            drift = F.cosine_similarity(first_h.unsqueeze(0), last_h_token.unsqueeze(0), dim=-1).item()
            results["semantic_drift"][li] = drift

        # Representation stability
        results["representation_stability"][li] = {
            "norm_variance": float(np.var(norms)),
            "norm_range": float(np.max(norms) - np.min(norms)),
        }

    return results


# ================================================================
# L3: MLP/Knowledge Analysis
# ================================================================

def analyze_mlp(model, tok, cfg, prompt_text, answer_text, max_new=50):
    """Analyze MLP activation patterns and knowledge retrieval."""
    device = cfg.get("device", "cuda")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    ans_ids = tok(answer_text, add_special_tokens=False)["input_ids"][:max_new]
    if not ans_ids:
        return None
    full_ids = prefix + ans_ids
    n_prefix = len(prefix)
    n_ans = len(ans_ids)
    full = torch.tensor([full_ids], dtype=torch.long, device=device)

    # Collect MLP activations
    activations = {}

    def make_hook(layer_idx, name):
        def hook(module, input, output):
            activations[(layer_idx, name)] = output[0].detach().float()
        return hook

    handles = []
    for li in range(model.config.num_hidden_layers):
        handles.append(model.model.layers[li].mlp.gate_proj.register_forward_hook(make_hook(li, "gate")))
        handles.append(model.model.layers[li].mlp.up_proj.register_forward_hook(make_hook(li, "up")))

    with torch.no_grad():
        model(input_ids=full)

    for h in handles:
        h.remove()

    results = {
        "gate_open_rate": {},       # layer -> fraction of gate > 0
        "np_regime_ratio": {},      # layer -> fraction of (gate<=0 & up>0)
        "abs_mass_trajectory": {},  # layer -> norm trajectory across answer tokens
        "neuron_sparsity": {},      # layer -> fraction of near-zero activations
    }

    for li in range(model.config.num_hidden_layers):
        gate = activations.get((li, "gate"))
        up = activations.get((li, "up"))
        if gate is None:
            continue

        gate_ans = gate[n_prefix - 1:]  # answer tokens
        up_ans = up[n_prefix - 1:]

        # Gate open rate
        gate_open = (gate_ans > 0).float().mean().item()
        results["gate_open_rate"][li] = gate_open

        # np regime ratio
        np_ratio = ((gate_ans <= 0) & (up_ans > 0)).float().mean().item()
        results["np_regime_ratio"][li] = np_ratio

        # abs_mass trajectory
        abs_mass = gate_ans.abs().mean(dim=-1).tolist()
        results["abs_mass_trajectory"][li] = {
            "trajectory": abs_mass,
            "mean": np.mean(abs_mass),
            "trend": np.polyfit(range(len(abs_mass)), abs_mass, 1)[0] if len(abs_mass) > 1 else 0,
        }

        # Neuron sparsity (fraction of activations close to zero)
        sparsity = (gate_ans.abs() < 0.01).float().mean().item()
        results["neuron_sparsity"][li] = sparsity

    return results


# ================================================================
# Main analysis pipeline
# ================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workdir", default="experiments/interpretable")
    ap.add_argument("--subtask", default="qa", choices=["qa", "dialogue"])
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-id", default="2")
    args = ap.parse_args()
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    logger = logging.getLogger("s20_interp")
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
            # L1: Attention
            att_c = analyze_attention(model, tok, cfg, prompt, p["correct"])
            att_h = analyze_attention(model, tok, cfg, prompt, p["hallucinated"])
            # L2: Embeddings
            emb_c = analyze_embeddings(model, tok, cfg, prompt, p["correct"])
            emb_h = analyze_embeddings(model, tok, cfg, prompt, p["hallucinated"])
            # L3: MLP
            mlp_c = analyze_mlp(model, tok, cfg, prompt, p["correct"])
            mlp_h = analyze_mlp(model, tok, cfg, prompt, p["hallucinated"])
        except Exception as e:
            logger.warning("Failed %s: %s", p["pair_id"], e)
            continue

        print(f"done")
        all_results.append({
            "pair_id": p["pair_id"],
            "prompt": prompt,
            "attention_entropy_diff": compute_entropy_diff(att_c, att_h),
            "cosine_sim_diff": compute_cosine_diff(emb_c, emb_h),
            "gate_open_diff": compute_gate_diff(mlp_c, mlp_h),
            "np_regime_diff": compute_np_diff(mlp_c, mlp_h),
        })

    if not all_results:
        raise RuntimeError("no results")

    df = pd.DataFrame(all_results)
    df.to_csv(res / "interpretable_results.csv", index=False)
    print(f"\nSaved: {res / 'interpretable_results.csv'}")

    # Summary
    print(f"\n=== Interpretable Analysis Results ({len(df)} pairs) ===")
    print(f"  attention_entropy_diff (hall-corr): {df['attention_entropy_diff'].mean():+.4f}")
    print(f"  cosine_sim_diff (hall-corr):        {df['cosine_sim_diff'].mean():+.4f}")
    print(f"  gate_open_diff (hall-corr):         {df['gate_open_diff'].mean():+.4f}")
    print(f"  np_regime_diff (hall-corr):         {df['np_regime_diff'].mean():+.4f}")


def compute_entropy_diff(att_c, att_h):
    """Average difference in attention entropy (halluc - correct)."""
    if not att_c or not att_h:
        return 0.0
    diffs = []
    for li in att_c.get("attention_entropy", {}):
        if li in att_h.get("attention_entropy", {}):
            diffs.append(att_h["attention_entropy"][li]["mean"] - att_c["attention_entropy"][li]["mean"])
    return np.mean(diffs) if diffs else 0.0


def compute_cosine_diff(emb_c, emb_h):
    """Difference in average token-to-token cosine similarity."""
    c_sims = emb_c.get("token_cosine_similarity", []) if emb_c else []
    h_sims = emb_h.get("token_cosine_similarity", []) if emb_h else []
    return np.mean(h_sims) - np.mean(c_sims) if h_sims and c_sims else 0.0


def compute_gate_diff(mlp_c, mlp_h):
    """Average gate_open_rate difference (halluc - correct)."""
    if not mlp_c or not mlp_h:
        return 0.0
    diffs = []
    for li in mlp_c.get("gate_open_rate", {}):
        if li in mlp_h.get("gate_open_rate", {}):
            diffs.append(mlp_h["gate_open_rate"][li] - mlp_c["gate_open_rate"][li])
    return np.mean(diffs) if diffs else 0.0


def compute_np_diff(mlp_c, mlp_h):
    """Average np_regime_ratio difference (halluc - correct)."""
    if not mlp_c or not mlp_h:
        return 0.0
    diffs = []
    for li in mlp_c.get("np_regime_ratio", {}):
        if li in mlp_h.get("np_regime_ratio", {}):
            diffs.append(mlp_h["np_regime_ratio"][li] - mlp_c["np_regime_ratio"][li])
    return np.mean(diffs) if diffs else 0.0


if __name__ == "__main__":
    main()
