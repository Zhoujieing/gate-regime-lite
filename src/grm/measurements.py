"""Aligned measurements from a single real forward pass (protocol v2)."""
from __future__ import annotations

from contextlib import nullcontext
import numpy as np
import torch
import torch.nn.functional as F

from grm.hooks import RegimeCapture
from grm.model_io import model_device
from grm.pairs import build_chat_prefix
from grm.transitions import RHO_NAMES, dominant_regimes, monitor_summary, regime_dynamics_features

PROTOCOL = "measurement_v2"


def state_positions(prefix_len, answer_len, mode="post", head_k=None):
    if prefix_len < 1 or answer_len < 1:
        raise ValueError("nonempty prefix and answer required")
    if mode == "post":
        pos = np.arange(prefix_len, prefix_len+answer_len)
    elif mode == "pre":
        pos = np.arange(prefix_len-1, prefix_len+answer_len-1)
    elif mode == "pre_no_boundary":
        pos = np.arange(prefix_len, prefix_len+answer_len-1)
    else:
        raise ValueError(f"unknown alignment {mode}")
    if head_k is not None:
        if head_k < 1:
            raise ValueError("head_k must be positive")
        # Never silently compare different amounts of prefix evidence.
        pos = pos[:head_k] if len(pos) >= head_k else pos[:0]
    return pos.tolist()


def trajectory_metrics(hidden):
    h = hidden.detach().float()
    n = len(h)
    missing = {k: float("nan") for k in ("cosine_sim_mean", "cosine_sim_std", "semantic_drift", "norm_mean", "norm_std", "norm_trend", "norm_trend_relative")}
    if n == 0:
        return missing
    norms = h.norm(dim=-1).cpu().numpy()
    missing.update(norm_mean=float(norms.mean()), norm_std=float(norms.std()))
    if n >= 2:
        cos = F.cosine_similarity(h[:-1], h[1:], dim=-1).cpu().numpy()
        slope = float(np.polyfit(np.arange(n), norms, 1)[0])
        missing.update(cosine_sim_mean=float(cos.mean()), cosine_sim_std=float(cos.std()),
                       semantic_drift=float(1-F.cosine_similarity(h[:1], h[-1:], dim=-1).item()),
                       norm_trend=slope,
                       norm_trend_relative=slope/max(float(norms.mean()), 1e-8))
    return missing


def attention_entropy(weights, positions):
    """Actual attention probabilities, not unmasked reconstructed QK scores."""
    if weights is None or weights.ndim != 4 or weights.shape[0] != 1:
        raise ValueError("actual eager attention [1,heads,queries,keys] required")
    if not positions:
        return float("nan"), float("nan")
    p = weights[0, :, positions, :].float()
    # Use xlogy for exact 0*log(0)=0. Normalization controls support size.
    entropy = -torch.special.xlogy(p, p).sum(-1)
    support = torch.tensor([min(t+1, weights.shape[-1]) for t in positions], device=p.device).float()
    normalized = entropy / support.log().clamp_min(1e-8)
    return float(entropy.mean()), float(normalized.mean())


def measure_sequence(model, tok, cfg, prompt_text, answer_text, max_new=50,
                     attention=False, semantic=True, regimes=True, head_k=3,
                     intervention=None, window=10, threshold=0.20):
    if max_new < 1 or window < 2 or head_k < 1 or not 0 <= threshold <= 1:
        raise ValueError("invalid measurement limits/window/threshold")
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    original_ids = tok(answer_text, add_special_tokens=False)["input_ids"]
    ans = original_ids[:max_new]
    if not ans:
        raise ValueError("empty tokenized answer")
    ids = torch.tensor([prefix+ans], device=model_device(model), dtype=torch.long)
    n_prefix, n_ans = len(prefix), len(ans)
    if len(prefix)+len(ans) > min(int(cfg.get("max_length", model.config.max_position_embeddings)), model.config.max_position_embeddings):
        raise ValueError("sequence exceeds configured context limit; no silent prompt truncation")
    layers = [int(x) for x in cfg["layer_ids"]]
    if attention and getattr(model.config, "_attn_implementation", "eager") != "eager":
        raise ValueError("load model with attn_implementation='eager' for actual attention")
    cap_ctx = RegimeCapture(model, layers, sl=None, save_topk=False, check=True) if regimes else nullcontext(None)
    # Intervention hooks run first; capture observes the transformed real values.
    with torch.inference_mode(), (intervention or nullcontext()), cap_ctx as cap:
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                    output_hidden_states=semantic, output_attentions=attention)
    features = {"n_tokens": n_ans, "original_n_tokens": len(original_ids),
                "truncated": len(original_ids) > n_ans}
    traces = {"protocol": PROTOCOL, "alignment": "post", "prefix_len": n_prefix,
              "answer_ids": ans, "answer_text": answer_text, "layers": {}, "semantic": {}}
    post = state_positions(n_prefix, n_ans)
    # Strong logit baselines, all aligned to prediction of answer token t.
    pred = out.logits[0, n_prefix-1:n_prefix+n_ans-1].float()
    lp = pred.log_softmax(-1)
    target = torch.tensor(ans, device=lp.device)
    token_lp = lp.gather(-1, target[:, None]).squeeze(-1)
    probs = lp.exp()
    features.update(logprob_mean=float(token_lp.mean()), logprob_sum=float(token_lp.sum()),
                    entropy_mean=float(-(probs*lp).sum(-1).mean()),
                    top1_prob_mean=float(probs.max(-1).values.mean()),
                    logit_gap_mean=float((lp.topk(2, dim=-1).values[:, 0]-lp.topk(2, dim=-1).values[:, 1]).mean()))
    traces["token_logprob"] = token_lp.cpu().tolist()
    if semantic:
        variants = [("post", "post", None), ("pre", "pre", None),
                    ("pre_no_boundary", "pre_no_boundary", None), (f"head{head_k}", "post", head_k)]
        for label, mode, limit in variants:
            positions = state_positions(n_prefix, n_ans, mode, limit)
            h = out.hidden_states[-1][0, positions, :]
            metrics = trajectory_metrics(h)
            features.update({f"{label}_{k}": v for k, v in metrics.items()})
            if label == "post":
                features.update(metrics)
            traces["semantic"][label] = {"positions": positions,
                "norms": h.float().norm(dim=-1).cpu().tolist(),
                "adjacent_cosines": F.cosine_similarity(h[:-1].float(), h[1:].float(), dim=-1).cpu().tolist() if len(h) >= 2 else []}
        boundary = out.hidden_states[-1][0, n_prefix-1:n_prefix+1].float().norm(dim=-1)
        features["prompt_to_answer_norm_drop"] = float(boundary[0]-boundary[1])
        for lid in layers:
            # hidden_states[lid+1] is the output of block lid (last includes final RMSNorm).
            h = out.hidden_states[lid+1][0, post, :]
            for name, value in trajectory_metrics(h).items():
                features[f"L{lid}_{name}"] = value
    if attention:
        if out.attentions is None:
            raise RuntimeError("model did not return actual attention probabilities")
        for lid in layers:
            ent, normalized = attention_entropy(out.attentions[lid], post)
            features[f"attn_entropy_L{lid}"] = ent
            features[f"attn_entropy_normalized_L{lid}"] = normalized
        features["attn_entropy_avg"] = float(np.mean([features[f"attn_entropy_L{lid}"] for lid in layers]))
    if regimes:
        for lid in layers:
            record = cap.out[lid]
            token = {name: value[post].tolist() for name, value in record.items()
                     if value.ndim == 1 and not name.startswith("topk")}
            traces["layers"][str(lid)] = token
            for name in (*RHO_NAMES, "gate_open_rate", "abs_mass", "mlp_output_abs_mean"):
                features[f"L{lid}_{name}"] = float(np.mean(token[name]))
        monitor_layer = int(cfg.get("monitor_layer", 20))
        if monitor_layer not in layers:
            raise ValueError(f"monitor layer {monitor_layer} not in capture layer_ids")
        token = traces["layers"][str(monitor_layer)]
        rho = np.array([token[name] for name in RHO_NAMES]).T
        summary = monitor_summary(dominant_regimes(rho), window, threshold)
        traces["monitor"] = summary
        for name in ("np_self_loop", "np_departures", "regime_stuck_ratio", "warning_count", "warning_rate", "eligible_windows", "first_warning_token"):
            features[name] = summary[name]
        for name in (*RHO_NAMES, "gate_open_rate", "abs_mass"):
            features[name] = features[f"L{monitor_layer}_{name}"]
        # Dynamic regime features from transition matrix
        dyn = regime_dynamics_features(summary)
        features.update({f"dyn_{k}": v for k, v in dyn.items()})
    return features, traces
