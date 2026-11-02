"""Prompt/answer sequence construction and alignment checks.

The most common silent bug in this project is tokenising ``prompt + answer``
as one string: the answer's first token can merge with the prompt boundary,
shifting every feature by one position.  We therefore tokenise the prompt and
each answer separately and concatenate integer ids.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import torch

from grm.hooks import RegimeCapture
from grm.model_io import model_device

logger = logging.getLogger(__name__)


def build_chat_prefix(
    tokenizer,
    prompt_text: str,
    system_prompt: str,
    enable_thinking: bool = False,
) -> List[int]:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text},
    ]
    kwargs = dict(
        add_generation_prompt=True,
        tokenize=True,
        return_tensors=None,
    )
    try:
        prefix = tokenizer.apply_chat_template(
            msgs, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        # Older tokenizers do not accept enable_thinking; Qwen3 does.
        prefix = tokenizer.apply_chat_template(msgs, **kwargs)
    if isinstance(prefix, dict):
        prefix = prefix["input_ids"]
    if isinstance(prefix, torch.Tensor):
        prefix = prefix.tolist()
    if prefix and isinstance(prefix[0], list):
        prefix = prefix[0]
    return [int(x) for x in prefix]


def build_pair_sequences(
    tokenizer,
    prompt_text: str,
    correct: str,
    hallucinated: str,
    system_prompt: str,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """Build two sequences that share an identical prompt prefix."""
    prefix = build_chat_prefix(tokenizer, prompt_text, system_prompt, enable_thinking)
    ids_c = tokenizer(correct, add_special_tokens=False)["input_ids"]
    ids_h = tokenizer(hallucinated, add_special_tokens=False)["input_ids"]
    if not ids_c or not ids_h:
        raise ValueError("empty answer after tokenisation")

    ids_c = [int(x) for x in ids_c]
    ids_h = [int(x) for x in ids_h]
    ans_start = len(prefix)
    common_len = min(len(ids_c), len(ids_h))
    return {
        "prefix": prefix,
        "ids_correct": torch.tensor([prefix + ids_c], dtype=torch.long),
        "ids_hallucinated": torch.tensor([prefix + ids_h], dtype=torch.long),
        "answer_ids_correct": ids_c,
        "answer_ids_hallucinated": ids_h,
        "ans_start": ans_start,
        "len_correct": len(ids_c),
        "len_hallucinated": len(ids_h),
        "common_len": common_len,
        "length_ratio": max(len(ids_c), len(ids_h)) / max(1, common_len),
        "first_token_correct": ids_c[0],
        "first_token_hallucinated": ids_h[0],
    }


def post_answer_slice(ans_start: int, ans_len: int) -> slice:
    """States after answer tokens 1..ans_len.

    Position ``ans_start - 1 + j`` predicts answer token ``j`` and sees the
    first ``j`` answer tokens.  Starting at ``ans_start`` therefore excludes
    the prompt-only state, which is identical for the correct and hallucinated
    sequences and would contribute a zero paired difference.
    """
    return slice(ans_start, ans_start + ans_len)


def prompt_prediction_slice(ans_start: int) -> slice:
    """The prompt-only position whose logits predict the first answer token."""
    return slice(ans_start - 1, ans_start)


def answer_logit_slice(ans_start: int, ans_len: int) -> slice:
    """Logits at positions that predict answer tokens 0..ans_len-1."""
    return slice(ans_start - 1, ans_start - 1 + ans_len)


@torch.no_grad()
def check_prefix_identical(
    model,
    layer_ids: Sequence[int],
    ids_correct: torch.Tensor,
    ids_hallucinated: torch.Tensor,
    ans_start: int,
    tol: float = 1e-2,
) -> Dict[int, float]:
    """Verify that prompt-position activations are identical across the pair."""
    acts = []
    for ids in (ids_correct, ids_hallucinated):
        with RegimeCapture(
            model, layer_ids, sl=None, topk=4, check=False,
            save_topk=False,
        ) as cap:
            model(
                input_ids=ids.to(model_device(model)),
                attention_mask=torch.ones_like(ids).to(model_device(model)),
                use_cache=False,
            )
        acts.append({lid: cap.out[lid]["input_abs_mean"] for lid in layer_ids})

    diffs = {}
    for lid in layer_ids:
        a = acts[0][lid][:ans_start]
        b = acts[1][lid][:ans_start]
        diff = (a - b).abs().max().item() if a.numel() else 0.0
        diffs[int(lid)] = float(diff)
        if diff > tol:
            raise AssertionError(
                f"prompt activations differ at layer {lid}: max|diff|={diff:.3e} > {tol:g}"
            )
    return diffs


def decode_ids(tokenizer, ids: Sequence[int]) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=False)
