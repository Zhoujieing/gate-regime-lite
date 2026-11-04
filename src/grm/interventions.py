"""Interventions on actual computation; prepend ensures observers see edits."""
from __future__ import annotations

import torch


class ProjectionIntervention:
    def __init__(self, model, layer_id=20, kind="gate_bias", strength=0.0):
        if kind not in {"gate_bias", "gate_scale", "up_scale", "input_noise", "output_bias"}:
            raise ValueError(kind)
        self.model, self.layer_id = model, layer_id
        self.kind, self.strength = kind, float(strength)
        self.intervention_count = 0
        self.handle = None

    def __enter__(self):
        if self.handle is not None:
            raise RuntimeError("intervention already active")
        mlp = self.model.model.layers[self.layer_id].mlp
        if self.kind == "input_noise":
            def pre(module, inputs):
                self.intervention_count += 1
                x = inputs[0]
                changed = x if self.strength == 0 else x + torch.randn_like(x)*self.strength
                return (changed, *inputs[1:])
            self.handle = mlp.register_forward_pre_hook(pre, prepend=True)
        else:
            target = mlp.gate_proj if self.kind.startswith("gate") else mlp.up_proj if self.kind == "up_scale" else mlp
            def edit(module, inputs, output):
                self.intervention_count += 1
                return output*self.strength if self.kind.endswith("scale") else output+self.strength
            self.handle = target.register_forward_hook(edit, prepend=True)
        return self

    def __exit__(self, *args):
        if self.handle is not None:
            self.handle.remove()
        self.handle = None


class RegimeInterventionHook(ProjectionIntervention):
    """Compatibility name: now applies the documented bias to gate_proj."""
    def __init__(self, model, layer_id=20, intervention_strength=0.1):
        super().__init__(model, layer_id, "gate_bias", intervention_strength)


class MultiplicativeInterventionHook(ProjectionIntervention):
    def __init__(self, model, layer_id=20, target="gate", scale=1.5):
        if target not in {"gate", "up"}:
            raise ValueError(target)
        super().__init__(model, layer_id, f"{target}_scale", scale)


class InputInterventionHook(ProjectionIntervention):
    def __init__(self, model, layer_id=20, noise_scale=0.1):
        super().__init__(model, layer_id, "input_noise", noise_scale)
