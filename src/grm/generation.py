"""Generation with correctly aligned post-token monitoring and separate controls."""
from __future__ import annotations

import numpy as np
import torch

from grm.hooks import RegimeCapture
from grm.model_io import model_device
from grm.pairs import build_chat_prefix
from grm.transitions import RHO_NAMES, monitor_summary


class RegimeMonitor:
    def __init__(self, np_loop_thresh=.20, window=10):
        self.np_loop_thresh, self.window = np_loop_thresh, window
        self.dom_seq, self.warning_positions, self.tier_log = [], [], []

    def add_token(self, regime_idx):
        self.dom_seq.append(int(regime_idx))
        summary = monitor_summary(self.dom_seq, self.window, self.np_loop_thresh)
        old_count = len(self.warning_positions)
        self.warning_positions = summary["warning_positions"]
        self.tier_log.append(self.current_tier)
        return len(self.warning_positions)-old_count

    @property
    def warning_count(self):
        return len(self.warning_positions)

    @property
    def current_tier(self):
        n = self.warning_count
        return "none" if n == 0 else "light" if n <= 2 else "medium" if n <= 5 else "heavy"


def _get_regime_from_capture(cap, lid, n_tokens=None):
    values = np.array([cap.out[lid][f].numpy().reshape(-1)[-1] for f in RHO_NAMES])
    return int(values.argmax()) if np.isfinite(values).all() and values.sum() > 0 else -1


def generate_with_monitor(model, tok, cfg, prompt_text, max_new=200, temperature=0.,
                          monitor=True, intervene_temp=None, intervene_halt=False,
                          seed=0):
    if max_new < 1 or temperature < 0 or (intervene_temp is not None and intervene_temp < 0):
        raise ValueError("positive max_new and nonnegative temperatures required")
    device = model_device(model)
    lid = int(cfg.get("monitor_layer", 20))
    prefix = build_chat_prefix(tok, prompt_text, cfg.get("system_prompt", ""))
    generated = []
    mon = RegimeMonitor(cfg.get("np_loop_thresh", .20), cfg.get("window", 10)) if monitor else None
    generator = torch.Generator(device=device).manual_seed(seed)
    switched = halted = False
    eos = getattr(model.generation_config, "eos_token_id", tok.eos_token_id)
    eos = set(eos if isinstance(eos, list) else [eos])
    with torch.inference_mode():
        # The extra forward observes the final emitted token at the cap.
        for step in range(max_new+1):
            ids = torch.tensor([prefix+generated], device=device, dtype=torch.long)
            if mon is not None:
                with RegimeCapture(model, [lid], sl=-1, save_topk=False) as cap:
                    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                if step > 0:
                    mon.add_token(_get_regime_from_capture(cap, lid))
            else:
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            if mon is not None and intervene_halt and mon.current_tier == "heavy":
                halted = True
                break
            if step == max_new:
                break
            current_temp = temperature
            if mon is not None and intervene_temp is not None and mon.current_tier in {"medium", "heavy"}:
                current_temp = intervene_temp
                switched = True
            logits = out.logits[0, -1].float()
            token = int(torch.multinomial((logits/current_temp).softmax(-1), 1, generator=generator)) if current_temp > 0 else int(logits.argmax())
            if token in eos:
                break
            generated.append(token)
    return {"text": tok.decode(generated, skip_special_tokens=True), "token_ids": generated,
            "n_tokens": len(generated), "warning_count": mon.warning_count if mon else 0,
            "current_tier": mon.current_tier if mon else "none",
            "first_warning": mon.warning_positions[0] if mon and mon.warning_positions else None,
            "tier_history": mon.tier_log if mon else [], "dom_regime_seq": mon.dom_seq if mon else [],
            "switch_seen": switched, "halt_seen": halted,
            "decode_policy": "greedy" if temperature == 0 else "sampling",
            "scope": "generation_policy_experiment_without_factuality_labels"}
