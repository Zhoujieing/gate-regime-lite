"""Runtime-scoped partition decomposition and actual SwiGLU interventions.

Snapshots retain native dtype and come from real projection calls. Masks are
frozen from an unmodified K snapshot and reused in both directions. This
module does not load a model, select a layer, construct random controls or
launch an experiment. Runtime fingerprints are not portable weight hashes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Mapping

import torch
import torch.nn.functional as F

from grm.regimes import REGIME_NAMES, regime_tensors


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _tensor_digest(tensor):
    t = tensor.detach().cpu().contiguous()
    return _digest([str(t.dtype), list(t.shape), hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()])


def runtime_fingerprint(model):
    """Bind snapshots to this eval instance and standard parameter versions."""
    config = model.config.to_dict() if hasattr(model, "config") else {}
    parameters = [(name, id(p), p._version, tuple(p.shape), str(p.dtype), str(p.device))
                  for name, p in model.named_parameters()]
    return _digest([id(model), config, parameters])


def _mlp(model, layer_id):
    if layer_id < 0:
        raise ValueError("layer index must be nonnegative")
    mlp = model.model.layers[layer_id].mlp
    for name in ("gate_proj", "up_proj", "down_proj"):
        if not isinstance(getattr(mlp, name, None), torch.nn.Linear):
            raise TypeError("partition patch requires ordinary gate/up/down Linear modules")
    if not isinstance(getattr(mlp, "act_fn", None), torch.nn.SiLU):
        raise TypeError("partition patch currently supports native SiLU SwiGLU only")
    return mlp


@dataclass(frozen=True, order=True)
class PatchSite:
    layer: int
    position: int

    def __post_init__(self):
        if isinstance(self.layer, bool) or isinstance(self.position, bool) or not isinstance(self.layer, int) or not isinstance(self.position, int):
            raise ValueError("layer and absolute position must be integers")
        if self.layer < 0 or self.position < 0:
            raise ValueError("use nonnegative absolute layer/position indices")


@dataclass(frozen=True)
class SiteSnapshot:
    site: PatchSite
    case_id: str
    condition: str
    protocol_key: str
    runtime_key: str
    input_ids: torch.Tensor = field(repr=False)
    gate: torch.Tensor = field(repr=False)
    up: torch.Tensor = field(repr=False)
    product: torch.Tensor = field(repr=False)
    mlp_output: torch.Tensor = field(repr=False)
    origin: str = "baseline"
    checksum: str = field(init=False)

    def __post_init__(self):
        if not self.case_id or not self.protocol_key or self.condition not in {"C", "K"}:
            raise ValueError("case_id, protocol_key and C/K condition are required")
        if self.origin not in {"baseline", "intervened"}:
            raise ValueError("unknown snapshot origin")
        for name in ("input_ids", "gate", "up", "product", "mlp_output"):
            t = getattr(self, name).detach().cpu().contiguous().clone()
            object.__setattr__(self, name, t)
        if self.input_ids.ndim != 2 or self.input_ids.shape[0] != 1 or self.input_ids.dtype != torch.long:
            raise ValueError("snapshot input_ids must be int64 [1,T]")
        if self.site.position >= self.input_ids.shape[1]:
            raise ValueError("snapshot position is outside its full input")
        if any(t.ndim != 1 or not t.is_floating_point() or not torch.isfinite(t).all()
               for t in (self.gate, self.up, self.product, self.mlp_output)):
            raise ValueError("snapshot activations must be finite vectors")
        if not (self.gate.shape == self.up.shape == self.product.shape):
            raise ValueError("gate/up/product shapes differ")
        if not (self.gate.dtype == self.up.dtype == self.product.dtype):
            raise ValueError("gate/up/product native dtypes differ")
        object.__setattr__(self, "checksum", self._checksum())

    def _checksum(self):
        return _digest([self.site.layer, self.site.position, self.case_id, self.condition,
            self.protocol_key, self.runtime_key, self.origin,
            *[_tensor_digest(getattr(self, n)) for n in ("input_ids", "gate", "up", "product", "mlp_output")]])

    def validate_integrity(self):
        if self._checksum() != self.checksum:
            raise ValueError("snapshot was mutated after capture")


class PartitionCapture:
    """Observe several layers/positions in ONE full, cache-free forward.

    Installation before/after PartitionPatch is supported: patch hooks prepend
    their edits. Unknown third-party mutations are outside this contract.
    """
    def __init__(self, model, input_ids, sites, case_id, condition, protocol_key):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.dtype != torch.long:
            raise ValueError("full int64 [1,T] input required; batch rows are never dropped")
        self.model, self.ids = model, input_ids.detach().cpu().clone()
        self.sites = tuple(sites)
        if not self.sites or len(set(self.sites)) != len(self.sites):
            raise ValueError("nonempty, unique PatchSites required")
        for site in self.sites:
            _mlp(model, site.layer)
            if site.position >= self.ids.shape[1]:
                raise ValueError("site outside full input")
        if condition not in {"C", "K"} or not case_id or not protocol_key:
            raise ValueError("explicit case, condition and protocol required")
        self.case_id, self.condition, self.protocol_key = case_id, condition, protocol_key
        self.snapshots = {}
        self._handles, self._pending, self._counts = [], {}, {}
        self._forward_calls = 0
        self._runtime = None
        self._origin = "baseline"

    def _model_pre(self, module, args, kwargs):
        self._forward_calls += 1
        if self._forward_calls != 1:
            raise ValueError("PartitionCapture is single-forward; create a new context")
        _check_forward_input(self.model, args, kwargs, self.ids)
        if runtime_fingerprint(self.model) != self._runtime:
            raise ValueError("model changed during capture")
        self._origin = "intervened" if getattr(self.model, "_grm_partition_patch_active", None) else "baseline"

    def _observe(self, layer, name):
        sites = [s for s in self.sites if s.layer == layer]
        def hook(module, args, output):
            tensor = args[0] if name == "product" else output
            _check_activation(tensor, len(self.ids[0]))
            key = (layer, name)
            self._counts[key] = self._counts.get(key, 0)+1
            if self._counts[key] != 1:
                raise ValueError("projection was called more than once")
            for site in sites:
                self._pending.setdefault(site, {})[name] = tensor[0, site.position].detach().cpu().clone()
        if name == "product":
            return lambda module, args: hook(module, args, None)
        return hook

    def __enter__(self):
        if self._handles or self._forward_calls:
            raise RuntimeError("capture contexts cannot be reused")
        if self.model.training:
            raise ValueError("eval mode required")
        self._runtime = runtime_fingerprint(self.model)
        try:
            self._handles.append(self.model.register_forward_pre_hook(self._model_pre, with_kwargs=True))
            for layer in sorted({s.layer for s in self.sites}):
                mlp = _mlp(self.model, layer)
                self._handles.append(mlp.gate_proj.register_forward_hook(self._observe(layer, "gate")))
                self._handles.append(mlp.up_proj.register_forward_hook(self._observe(layer, "up")))
                self._handles.append(mlp.down_proj.register_forward_pre_hook(self._observe(layer, "product")))
                self._handles.append(mlp.register_forward_hook(self._observe(layer, "mlp_output")))
        except Exception:
            self._remove()
            raise
        return self

    def _remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __exit__(self, exc_type, exc, traceback):
        self._remove()
        if exc_type is None:
            if self._forward_calls != 1 or runtime_fingerprint(self.model) != self._runtime:
                raise ValueError("missing forward or model changed during capture")
            for site in self.sites:
                values = self._pending.get(site, {})
                if set(values) != {"gate", "up", "product", "mlp_output"}:
                    raise ValueError("incomplete actual computation capture")
                self.snapshots[site] = SiteSnapshot(site, self.case_id, self.condition, self.protocol_key,
                    self._runtime, self.ids, **values, origin=self._origin)
        self._pending.clear()
        return False


def _check_forward_input(model, args, kwargs, expected_ids):
    actual = kwargs.get("input_ids", args[0] if args else None)
    if not isinstance(actual, torch.Tensor) or actual.dtype != torch.long or not torch.equal(actual.detach().cpu(), expected_ids):
        raise ValueError("forward input does not match the captured recipient")
    if kwargs.get("inputs_embeds") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache") is not False:
        raise ValueError("full input_ids forward with explicit use_cache=False required")
    mask = kwargs.get("attention_mask")
    if mask is None or mask.shape != actual.shape or not torch.all(mask == 1):
        raise ValueError("full, unpadded attention_mask matching input_ids required")
    if any(kwargs.get(name) is not None for name in ("position_ids", "cache_position")):
        raise ValueError("custom position/cache indices are outside the frozen alignment contract")
    if model.training:
        raise ValueError("eval mode required")


def _check_activation(tensor, sequence_length):
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tensor.shape[:2] != (1, sequence_length):
        raise ValueError("expected actual full-prefill activation [1,T,D]")


class FrozenPartition:
    """A K-baseline sign partition, protected against accidental mutation."""
    def __init__(self, reference: SiteSnapshot, regime="np"):
        reference.validate_integrity()
        if reference.condition != "K" or reference.origin != "baseline" or regime not in REGIME_NAMES:
            raise ValueError("freeze a named regime from an unmodified K snapshot")
        self.reference, self.regime = reference, regime
        self._mask = regime_tensors(reference.gate, reference.up)[regime].clone()
        self._checksum = _digest([reference.checksum, regime, _tensor_digest(self._mask)])

    @property
    def mask(self):
        self.validate_integrity()
        return self._mask.clone()

    @property
    def count(self):
        return int(self.mask.sum())

    def validate_integrity(self):
        self.reference.validate_integrity()
        if self._checksum != _digest([self.reference.checksum, self.regime, _tensor_digest(self._mask)]):
            raise ValueError("frozen mask or provenance was mutated")


def decompose_snapshot(snapshot: SiteSnapshot, model):
    """Float32 linear decomposition; a down bias is added exactly ONCE.

    Native bf16 output discrepancy is diagnostic, not an algebra failure.
    Direct product-patched snapshots are not reinterpreted as natural regimes.
    """
    snapshot.validate_integrity()
    if snapshot.origin != "baseline" or snapshot.runtime_key != runtime_fingerprint(model):
        raise ValueError("decompose an unmodified snapshot from this unchanged runtime")
    projection = _mlp(model, snapshot.site.layer).down_proj
    weight = projection.weight.detach().float()
    device = weight.device
    z = snapshot.product.to(device=device, dtype=torch.float32)
    if weight.shape[1] != z.numel():
        raise ValueError("projection width mismatch")
    masks = regime_tensors(snapshot.gate, snapshot.up)
    components = {name: F.linear(z*mask.to(device=device, dtype=z.dtype), weight)
                  for name, mask in masks.items()}
    bias = projection.bias.detach().float() if projection.bias is not None else weight.new_zeros(weight.shape[0])
    reference = F.linear(z, weight, bias)
    reconstructed = sum(components.values())+bias
    error = reconstructed-reference
    if not torch.allclose(reconstructed, reference, rtol=1e-5, atol=1e-6):
        failed=(error.abs()>(1e-6+1e-5*reference.abs())).sum()
        raise ValueError(f"partition output reconstruction failed frozen float32 tolerance: max_abs={float(error.abs().max()):.9g}, failed_coordinates={int(failed)}")
    native_error = reference-snapshot.mlp_output.to(device=device, dtype=torch.float32)
    return {"components": {k:v.detach().cpu() for k,v in components.items()},
            "bias_once": bias.detach().cpu(), "reference_float32": reference.detach().cpu(),
            "reconstructed_float32": reconstructed.detach().cpu(),
            "max_abs_reconstruction_error": float(error.abs().max()),
            "relative_l2_reconstruction_error": float(error.norm()/reference.norm().clamp_min(1e-12)),
            "native_output_max_abs_discrepancy": float(native_error.abs().max()),
            "basis": "baseline_native_product_and_baseline_gate_up_signs"}


def _assert_pair(recipient, donor, partition):
    recipient.validate_integrity()
    donor.validate_integrity()
    partition.validate_integrity()
    ref = partition.reference
    fields = ("site", "case_id", "protocol_key", "runtime_key")
    for snap in (recipient, donor):
        if snap.origin != "baseline" or any(getattr(snap,k) != getattr(ref,k) for k in fields):
            raise ValueError("donor/recipient must be unmodified snapshots of the same case/site/model/protocol")
        if snap.product.shape != ref.product.shape or snap.product.dtype != ref.product.dtype or snap.input_ids.shape != ref.input_ids.shape:
            raise ValueError("snapshot width, native dtype or token length mismatch")
        if snap.condition == "K" and snap.checksum != ref.checksum:
            raise ValueError("K snapshot does not match the frozen mask source")
    if recipient.condition == donor.condition and recipient.checksum != donor.checksum:
        raise ValueError("same-condition sham must use the identical snapshot")


class PartitionPatch:
    """One real full forward at a fixed site, with one fixed K coordinate mask.

    Modes: product, gate_only, up_only, gate_and_up_joint. Product replacement
    changes selected baseline coordinates, not an abstract rho variable.
    """
    MODES = ("product", "gate_only", "up_only", "gate_and_up_joint")

    def __init__(self, model, recipient: SiteSnapshot, donor: SiteSnapshot,
                 partition: FrozenPartition, mode="product", alpha=1.0):
        _assert_pair(recipient, donor, partition)
        if mode not in self.MODES or isinstance(alpha, bool) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("invalid mode/dose; alpha must be finite and in [0,1]")
        if partition.count == 0:
            raise ValueError("empty target mask: no estimable coordinate intervention")
        if recipient.runtime_key != runtime_fingerprint(model) or model.training:
            raise ValueError("patch requires this unchanged eval model runtime")
        self.model, self.recipient, self.donor, self.partition = model, recipient, donor, partition
        self.mode, self.alpha = mode, float(alpha)
        self._handles = []
        self.forward_calls, self.calls = 0, {}
        self.changed_coordinate_counts, self.input_object_preserved = {}, {}
        self._used = False

    def _model_pre(self, module, args, kwargs):
        self.forward_calls += 1
        if self.forward_calls != 1:
            raise ValueError("patch contexts support exactly one forward")
        _assert_pair(self.recipient, self.donor, self.partition)
        _check_forward_input(self.model, args, kwargs, self.recipient.input_ids)
        if runtime_fingerprint(self.model) != self.recipient.runtime_key:
            raise ValueError("model parameters/config changed after snapshot")

    def _edit(self, name, output):
        _check_activation(output, self.recipient.input_ids.shape[1])
        self.calls[name] = self.calls.get(name, 0)+1
        if self.calls[name] != 1:
            raise ValueError("edited projection called more than once")
        if output.dtype != self.recipient.product.dtype:
            raise ValueError("native activation dtype differs from frozen snapshot")
        pos = self.recipient.site.position
        actual = output[0, pos]
        expected = getattr(self.recipient, name).to(device=actual.device)
        if not torch.equal(actual, expected):
            raise ValueError("recipient activation differs from its unmodified snapshot; stop and check repeatability/hooks")
        if self.alpha == 0:
            self.changed_coordinate_counts[name] = 0
            self.input_object_preserved[name] = True
            return output
        mask = self.partition.mask.to(output.device)
        donor = getattr(self.donor, name).to(device=output.device)
        changed = output.clone()
        if self.alpha == 1:
            changed[0, pos, mask] = donor[mask]
        else:
            mixed = actual[mask].float()+self.alpha*(donor[mask].float()-actual[mask].float())
            changed[0, pos, mask] = mixed.to(output.dtype)
        self.changed_coordinate_counts[name] = int((changed[0, pos] != actual).sum())
        self.input_object_preserved[name] = False
        return changed

    def _projection_edit(self, name):
        return lambda module, args, output: self._edit(name, output)

    def _product_edit(self, module, args):
        return (self._edit("product", args[0]), *args[1:])

    def __enter__(self):
        if self._used or self._handles:
            raise RuntimeError("patch contexts cannot be reused")
        if getattr(self.model, "_grm_partition_patch_active", None) is not None:
            raise ValueError("nested partition patches are forbidden")
        _assert_pair(self.recipient, self.donor, self.partition)
        if self.recipient.runtime_key != runtime_fingerprint(self.model):
            raise ValueError("model changed since snapshot")
        mlp = _mlp(self.model, self.recipient.site.layer)
        self._used = True
        self.model._grm_partition_patch_active = self
        try:
            self._handles.append(self.model.register_forward_pre_hook(self._model_pre, with_kwargs=True, prepend=True))
            if self.mode == "product":
                self._handles.append(mlp.down_proj.register_forward_pre_hook(self._product_edit, prepend=True))
            else:
                if self.mode in {"gate_only", "gate_and_up_joint"}:
                    self._handles.append(mlp.gate_proj.register_forward_hook(self._projection_edit("gate"), prepend=True))
                if self.mode in {"up_only", "gate_and_up_joint"}:
                    self._handles.append(mlp.up_proj.register_forward_hook(self._projection_edit("up"), prepend=True))
        except Exception:
            self._remove()
            raise
        return self

    def _remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if getattr(self.model, "_grm_partition_patch_active", None) is self:
            delattr(self.model, "_grm_partition_patch_active")

    def __exit__(self, exc_type, exc, traceback):
        self._remove()
        if exc_type is None:
            expected = {"product"} if self.mode == "product" else {"gate", "up"} if self.mode == "gate_and_up_joint" else {"gate"} if self.mode == "gate_only" else {"up"}
            if self.forward_calls != 1 or set(self.calls) != expected or any(n != 1 for n in self.calls.values()):
                raise ValueError("patch was not exercised exactly once on the declared computation")
            if runtime_fingerprint(self.model) != self.recipient.runtime_key:
                raise ValueError("model changed inside patched forward")
        return False

    def diagnostics(self):
        return {"mode": self.mode, "alpha": self.alpha, "case_id": self.recipient.case_id,
            "recipient_condition": self.recipient.condition, "donor_condition": self.donor.condition,
            "site": {"layer": self.recipient.site.layer, "position": self.recipient.site.position},
            "regime": self.partition.regime, "mask_count": self.partition.count,
            "mask_reference_checksum": self.partition.reference.checksum,
            "forward_calls": self.forward_calls, "edit_calls": dict(self.calls),
            "changed_coordinate_counts": dict(self.changed_coordinate_counts),
            "input_object_preserved": dict(self.input_object_preserved),
            "scope": "fixed_baseline_coordinate_intervention_not_do_rho"}


def candidate_score(logits, gold_token_id, foil_token_id, position=-1):
    """One-token log probability difference at an explicitly selected query."""
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("expected logits [1,T,vocabulary]")
    if gold_token_id == foil_token_id or min(gold_token_id, foil_token_id) < 0 or max(gold_token_id, foil_token_id) >= logits.shape[-1]:
        raise ValueError("distinct in-vocabulary candidates required")
    scores = logits[0, position].detach().float()
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite logits")
    # The common log-softmax normalizer cancels exactly in this contrast.
    return float(scores[gold_token_id]-scores[foil_token_id])


def bidirectional_effects(scores: Mapping[str, float]):
    """Report rescue/damage without giving token labels causal semantics."""
    required = ("C", "K", "C_to_K", "K_to_C")
    if any(k not in scores or not math.isfinite(scores[k]) for k in required):
        raise ValueError("finite baseline and both directional scores required")
    rescue = scores["C_to_K"]-scores["K"]
    damage = scores["C"]-scores["K_to_C"]
    return {"rescue": rescue, "damage": damage, "bidirectional_effect": (rescue+damage)/2,
            "baseline_C_minus_K": scores["C"]-scores["K"]}
