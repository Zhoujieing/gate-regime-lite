"""Model loading and device helpers."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def _device_map(cfg: Dict[str, Any]):
    device = cfg.get("device", "cuda")
    if device == "cpu":
        return None
    if device == "cuda":
        return {"": 0}
    if isinstance(device, str) and device.startswith("cuda:"):
        return {"": int(device.split(":", 1)[1])}
    if isinstance(device, int):
        return {"": device}
    return None


def load_model(cfg: Dict[str, Any]) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    model_name = cfg["model_name"]
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    dm = _device_map(cfg)
    kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if cfg.get("attn_implementation"):
        kwargs["attn_implementation"] = cfg["attn_implementation"]
    if dm is not None:
        kwargs["device_map"] = dm
    logger.info("loading model %s (dtype=%s, device_map=%s)", model_name, dtype, dm)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if dm is None:
        model.to(cfg.get("device", "cpu"))
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = False
    logger.info("model loaded: %d layers, d_model=%d, d_ff=%d",
                model.config.num_hidden_layers,
                model.config.hidden_size,
                model.config.intermediate_size)
    return model, tok


def model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def get_mlp(model: torch.nn.Module, layer_id: int) -> torch.nn.Module:
    return model.model.layers[layer_id].mlp
