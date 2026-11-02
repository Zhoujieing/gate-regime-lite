"""Token-level feature assembly."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from grm.regimes import REGIME_FEATURES

LOGIT_FEATURES = (
    "first_token_logprob",
    "first_token_prob",
    "answer_logprob",
    "answer_entropy",
    "answer_top1_prob",
    "answer_top1_gap",
)

# Features used by the analysis.  ``rho_sum`` and ``valid`` are diagnostic and
# are not fed to the classifier.
MODEL_REGIME_FEATURES = tuple(
    f for f in REGIME_FEATURES if f not in ("rho_sum",)
)


def token_features(
    per_layer: Dict[int, Dict[str, torch.Tensor]],
    logits: torch.Tensor,
    answer_ids: Sequence[int],
    ans_start: int,
) -> Dict[str, np.ndarray]:
    """Build per-answer-token arrays for one sequence.

    Parameters
    ----------
    per_layer:
        ``RegimeCapture.out`` for post-answer-token positions, i.e. captured
        with ``sl=slice(ans_start, ans_start + len(answer_ids))``.
    logits:
        Full model logits, shape ``[seq_len, vocab]`` (the batch dimension is
        removed by the caller).
    answer_ids:
        Token ids of the teacher-forced answer.
    ans_start:
        Index of the first answer token in the full sequence.
    """
    feats: Dict[str, np.ndarray] = {}
    n = len(answer_ids)
    if n == 0:
        return feats

    for lid, rec in per_layer.items():
        for name, tensor in rec.items():
            if name.startswith("topk_") or name in ("valid",):
                continue
            arr = tensor.detach().float().cpu().numpy().reshape(-1)
            if arr.size != n:
                # Top-k arrays have a different shape and are skipped above.
                continue
            feats[f"L{lid}_{name}"] = arr.astype(np.float32)

    # Logits at position ans_start-1+j predict answer token j.
    pred = logits[ans_start - 1 : ans_start - 1 + n].float()
    lp = F.log_softmax(pred, dim=-1)
    target = torch.tensor(list(answer_ids), dtype=torch.long, device=lp.device)
    token_lp = lp.gather(1, target[:, None]).squeeze(1)
    entropy = -(lp.exp() * lp).sum(-1)
    top1_prob = lp.exp().max(-1).values
    top2 = lp.topk(2, dim=-1).values
    gap = top2[:, 0] - top2[:, 1]

    token_lp_np = token_lp.cpu().numpy().astype(np.float32)
    feats["first_token_logprob"] = np.full(n, float(token_lp_np[0]), dtype=np.float32)
    feats["first_token_prob"] = np.full(n, float(np.exp(token_lp_np[0])), dtype=np.float32)
    feats["answer_logprob"] = token_lp_np
    feats["answer_entropy"] = entropy.cpu().numpy().astype(np.float32)
    feats["answer_top1_prob"] = top1_prob.cpu().numpy().astype(np.float32)
    feats["answer_top1_gap"] = gap.cpu().numpy().astype(np.float32)
    return feats


def feature_names(layer_ids: Iterable[int], regime_features: Iterable[str] = MODEL_REGIME_FEATURES) -> List[str]:
    names = []
    for lid in layer_ids:
        for f in regime_features:
            names.append(f"L{lid}_{f}")
    names.extend(LOGIT_FEATURES)
    return names
