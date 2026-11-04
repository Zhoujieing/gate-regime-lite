"""CPU-only synthetic fixture and integration preflight; no pretrained loader."""
from __future__ import annotations

import torch

from grm.partition_patch import (PatchSite, PartitionCapture, FrozenPartition,
    PartitionPatch, decompose_snapshot, candidate_score, bidirectional_effects)


def make_cpu_fixture(dtype=torch.float32, down_bias=False):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    if dtype not in {torch.float32, torch.bfloat16}:
        raise ValueError("preflight only supports CPU float32 and bfloat16")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(1701)
        cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, max_position_embeddings=64, attention_dropout=0.,
            sliding_window=None, use_sliding_window=False)
        cfg._attn_implementation = "eager"
        model = Qwen3ForCausalLM(cfg).eval()
        if down_bias:
            old = model.model.layers[0].mlp.down_proj
            projection = torch.nn.Linear(old.in_features, old.out_features, bias=True)
            with torch.no_grad():
                projection.weight.copy_(old.weight)
                projection.bias.copy_(torch.linspace(-.1, .1, old.out_features))
            model.model.layers[0].mlp.down_proj = projection
        model = model.to(dtype=dtype)
        model.requires_grad_(False)
    ids = {"C": torch.tensor([[1,2,3,4,5,6]], dtype=torch.long),
           "K": torch.tensor([[1,9,3,4,5,6]], dtype=torch.long)}
    site = PatchSite(0,5)
    snapshots, logits = {}, {}
    for condition, tokens in ids.items():
        with torch.inference_mode(), PartitionCapture(model,tokens,[site],
                "synthetic-fixture",condition,"cpu_interface_test_v1") as cap:
            out = model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False)
        snapshots[condition] = cap.snapshots[site]
        logits[condition] = out.logits.detach().clone()
    return model, snapshots, logits


def run_patch(model, recipient, donor, partition, mode="product", alpha=1.):
    ids = recipient.input_ids
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("CPU preflight refuses non-CPU models")
    patch = PartitionPatch(model,recipient,donor,partition,mode,alpha)
    with torch.inference_mode(), PartitionCapture(model,ids,[recipient.site],
            recipient.case_id,recipient.condition,recipient.protocol_key) as cap, patch:
        out = model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
    return cap.snapshots[recipient.site], out.logits.detach().clone(), patch


def run_cpu_preflight():
    records = []
    forward_calls = 0
    for dtype in (torch.float32, torch.bfloat16):
        model, snapshots, logits = make_cpu_fixture(dtype)
        forward_calls += 2
        partition = FrozenPartition(snapshots["K"], "np")
        decomposition = {label:decompose_snapshot(s,model) for label,s in snapshots.items()}
        modes = {}
        for mode in PartitionPatch.MODES:
            score = {label:candidate_score(logits[label],7,8) for label in ("C","K")}
            outputs = {}
            diagnostics = []
            for direction, recipient, donor in [("C_to_K","K","C"),("K_to_C","C","K")]:
                snap, changed_logits, patch = run_patch(model,snapshots[recipient],snapshots[donor],partition,mode)
                forward_calls += 1
                score[direction] = candidate_score(changed_logits,7,8)
                outputs[direction] = (snap, changed_logits)
                diagnostics.append(patch.diagnostics())
            modes[mode] = {"effects":bidirectional_effects(score),"diagnostics":diagnostics,"outputs":outputs}
            _, unchanged, noop = run_patch(model,snapshots["K"],snapshots["C"],partition,mode,alpha=0.)
            forward_calls += 1
            if not torch.equal(unchanged,logits["K"]) or not all(noop.input_object_preserved.values()):
                raise AssertionError("alpha-zero path is not exactly identical")
        for direction in ("C_to_K","K_to_C"):
            product, product_logits = modes["product"]["outputs"][direction]
            joint, joint_logits = modes["gate_and_up_joint"]["outputs"][direction]
            if not torch.equal(product.product,joint.product) or not torch.equal(product_logits,joint_logits):
                raise AssertionError("joint gate/up and direct native product swaps disagree")
        records.append({"dtype":str(dtype),"runtime_device":"cpu","fixture_layer":0,
            "mask_count":partition.count,
            "decomposition":{k:{n:v for n,v in d.items() if isinstance(v,(int,float,str))} for k,d in decomposition.items()},
            "modes":{k:{"effects":v["effects"],"diagnostics":v["diagnostics"]} for k,v in modes.items()},
            "zero_dose_exact":True,"joint_equals_product_exact":True})
    return {"scope":"synthetic_random_small_model_engineering_only",
            "pretrained_weights_loaded":False,"gpu_forward_calls":0,
            "synthetic_cpu_forward_calls":forward_calls,
            "frozen_dataset_forward_calls":0,"real_primary_layer_remains":20,
            "positive_scientific_effect_required":False,"records":records}
