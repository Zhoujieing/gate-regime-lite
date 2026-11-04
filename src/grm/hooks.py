"""Forward hooks that capture regime statistics without keeping full tensors."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import torch

from grm.regimes import check_completeness, regime_stats


class RegimeCapture:
    """Context manager that captures per-layer MLP regime statistics.

    Parameters
    ----------
    model:
        A HuggingFace causal LM whose decoder layers expose ``.mlp`` with
        ``gate_proj`` and ``up_proj``.
    layer_ids:
        Layer indices to capture.
    sl:
        Optional slice/index applied to the sequence dimension.  Use
        ``slice(ans_start, ans_start + ans_len)`` for post-answer-token
        states, or ``None`` for all positions.
    topk:
        Number of top signed outputs to record.
    check:
        If True, assert that the four rho values sum to one at every captured
        position.
    save_topk:
        If True, save top-k positive/negative neuron indices and values for
        the first ``topk_positions`` captured positions.
    topk_positions:
        Maximum number of positions for which top-k arrays are saved.

    After exiting the context, ``self.out`` is a dict::

        {layer_id: {name: tensor on CPU}}
    """

    def __init__(
        self,
        model: torch.nn.Module,
        layer_ids: Sequence[int],
        sl: Optional[Union[slice, int, List[int], torch.Tensor]] = None,
        topk: int = 64,
        check: bool = False,
        save_topk: bool = True,
        topk_positions: int = 32,
        save_tensors: bool = False,
    ):
        self.model = model
        self.layer_ids = list(layer_ids)
        self.sl = sl
        self.topk = int(topk)
        self.check = check
        self.save_topk = save_topk
        self.topk_positions = int(topk_positions)
        self.save_tensors = save_tensors
        self.out: Dict[int, Dict[str, torch.Tensor]] = {}
        self._handles: List[Any] = []
        self._pending = {}

    def _select(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3 or x.shape[0] != 1:
            raise ValueError("RegimeCapture supports batch size 1; never silently drops batch rows")
        if self.sl is None:
            return x
        if isinstance(self.sl, slice):
            return x[:, self.sl, :]
        if isinstance(self.sl, int):
            return x[:, self.sl, :].unsqueeze(1)
        return x[:, self.sl, :]

    def _projection(self, layer_id, name):
        def fn(module, inputs, output):
            self._pending.setdefault(layer_id, {})[name] = self._select(output)[0].detach()
        return fn

    def _down_input(self, layer_id):
        def fn(module, inputs):
            actual = self._select(inputs[0])[0]
            pending = self._pending[layer_id]
            g, v = pending["gate"], pending["up"]
            stats, o = regime_stats(g, v, topk=self.topk, product=actual)
            stats["gate_abs_mean"] = g.float().abs().mean(-1)
            stats["up_abs_mean"] = v.float().abs().mean(-1)
            stats["gate_mean"] = g.float().mean(-1)
            if self.check:
                check_completeness(stats)

            if self.save_topk and o.numel() > 0:
                k = min(self.topk, o.shape[-1])
                pos_idx = o.topk(k, dim=-1).indices
                neg_idx = (-o).topk(k, dim=-1).indices
                n = min(self.topk_positions, o.shape[0])
                stats["topk_pos_idx"] = pos_idx[:n].to(torch.int32).cpu()
                stats["topk_pos_val"] = o.gather(-1, pos_idx)[:n].float().cpu()
                stats["topk_neg_idx"] = neg_idx[:n].to(torch.int32).cpu()
                stats["topk_neg_val"] = o.gather(-1, neg_idx)[:n].float().cpu()
                stats["topk_n_positions"] = torch.tensor(n, dtype=torch.int32)

            self.out[layer_id] = {
                name: value.detach().float().cpu()
                for name, value in stats.items()
            }
            if self.save_tensors:
                self.out[layer_id].update({"actual_gate": g.float().cpu(),
                                          "actual_up": v.float().cpu(),
                                          "actual_product": actual.detach().float().cpu()})
            self._pending.pop(layer_id, None)
        return fn

    def _mlp_output(self, layer_id):
        def fn(module, inputs, output):
            if layer_id not in self.out:
                raise RuntimeError("MLP did not call gate/up/down projections")
            x, y = self._select(inputs[0])[0], self._select(output)[0]
            self.out[layer_id]["input_abs_mean"] = x.detach().float().abs().mean(-1).cpu()
            self.out[layer_id]["mlp_output_abs_mean"] = y.detach().float().abs().mean(-1).cpu()
            if self.save_tensors:
                self.out[layer_id]["actual_mlp_output"] = y.detach().float().cpu()
        return fn

    def __enter__(self):
        for layer_id in self.layer_ids:
            mlp = self.model.model.layers[layer_id].mlp
            self._handles.append(mlp.gate_proj.register_forward_hook(self._projection(layer_id, "gate")))
            self._handles.append(mlp.up_proj.register_forward_hook(self._projection(layer_id, "up")))
            self._handles.append(mlp.down_proj.register_forward_pre_hook(self._down_input(layer_id)))
            self._handles.append(mlp.register_forward_hook(self._mlp_output(layer_id)))
        return self

    def __exit__(self, *args):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._pending.clear()
        return False


def capture_shapes(capture: RegimeCapture) -> Dict[str, Any]:
    """Return a small JSON-serializable description of a capture."""
    out = {}
    for lid, rec in capture.out.items():
        out[str(lid)] = {
            name: list(value.shape)
            for name, value in rec.items()
        }
    return out
