"""Native-aware matching v2: same draws/gates, projected nonzero support.

Only a representable-value projection differs from v1. No candidate logits,
model outcome, coordinate reselection, extra scale range or gate relaxation.
"""
from __future__ import annotations

import math
import torch

from grm.partition_controls import OutputNormMatcher,FrozenCoordinates
from grm.partition_patch import _tensor_digest


def native_nonzero_projection(recipient,delta,mask,scale):
    """Quantize a scaled delta, then preserve its original nonzero support.

    A vanished active change is replaced by exactly one representable step
    toward the donor. Zero-delta and unselected coordinates stay untouched.
    This is a constrained native replacement, not uniform scaling afterward.
    """
    if recipient.ndim!=1 or delta.shape!=recipient.shape or mask.shape!=recipient.shape or mask.dtype!=torch.bool:
        raise ValueError("matching 1-D native recipient, delta and bool mask required")
    if not recipient.is_floating_point() or not math.isfinite(scale) or scale<=0:
        raise ValueError("positive finite scale and floating recipient required")
    if not torch.isfinite(recipient).all() or not torch.isfinite(delta).all():
        raise ValueError("nonfinite native projection inputs")
    if recipient.device.type!="cpu" or delta.device.type!="cpu" or mask.device.type!="cpu":
        raise ValueError("native quantization projection is defined on cached CPU vectors")
    changed=recipient.clone()
    changed[mask]=(recipient[mask].float()+float(scale)*delta[mask].float()).to(recipient.dtype)
    active=mask&delta.ne(0)
    stalled=active&changed.eq(recipient)
    if stalled.any():
        toward=torch.where(delta[stalled]>0,torch.full_like(recipient[stalled],float("inf")),
                           torch.full_like(recipient[stalled],-float("inf")))
        changed[stalled]=torch.nextafter(recipient[stalled],toward)
    if not torch.isfinite(changed).all():
        raise ValueError("native projection overflow; do not clip or relax")
    if not torch.equal(changed[~mask],recipient[~mask]) or not torch.equal(changed[mask&~active],recipient[mask&~active]):
        raise AssertionError("native projection changed forbidden coordinates")
    if not torch.equal(changed.ne(recipient),active):
        raise AssertionError("native projection failed exact nonzero support")
    actual_delta=changed.float()-recipient.float()
    if not (actual_delta[active]*delta[active]>0).all():
        raise AssertionError("native projection reversed a coordinate direction")
    return changed,int(stalled.sum())


class NativeAwareOutputNormMatcher(OutputNormMatcher):
    ALGORITHM="native_nonzero_floor_v2"

    def match(self,recipient,donor,target,seed):
        recipient.validate_integrity();donor.validate_integrity();target.validate_integrity()
        m=target.mask
        delta=donor.product.float()-recipient.product.float()
        active=delta.ne(0)
        n=int(m.sum());n_active=int((m&active).sum())
        pools=[torch.nonzero((~m)&active,as_tuple=True)[0],torch.nonzero((~m)&(~active),as_tuple=True)[0]]
        counts=[n_active,n-n_active]
        result={"algorithm":self.ALGORITHM,"seed":int(seed),"matched":False,
                "selected_count":n,"target_changed_count":n_active,"reason":None}
        if not n or not n_active:
            return {**result,"reason":"empty_mask_or_zero_native_target_delta"},None,None
        if any(len(pool)<count for pool,count in zip(pools,counts)):
            return {**result,"reason":"insufficient_disjoint_active_or_inactive_coordinates"},None,None
        generator=torch.Generator(device="cpu").manual_seed(int(seed))
        random_mask=torch.zeros_like(m)
        for pool,count in zip(pools,counts):
            if count:random_mask[pool[torch.randperm(len(pool),generator=generator)[:count]]]=True
        selection=FrozenCoordinates(target.reference,random_mask,f"matched_random_seed_{seed}")
        target_norm=self.norm(delta*m);raw_norm=self.norm(delta*random_mask)
        result.update(target_output_norm=target_norm,raw_output_norm=raw_norm,
            selected_indices=torch.nonzero(random_mask,as_tuple=True)[0].tolist())
        if min(target_norm,raw_norm)<=1e-12 or not math.isfinite(target_norm+raw_norm):
            return {**result,"reason":"zero_or_nonfinite_projected_norm"},None,None
        scale=target_norm/raw_norm
        iterations=[];best=None
        for update in range(self.max_updates):
            if not self.scale_range[0]<=scale<=self.scale_range[1]:
                return {**result,"reason":"required_scale_outside_frozen_range","scale":scale,"iterations":iterations},None,None
            try:
                replacement,floored=native_nonzero_projection(recipient.product,delta,random_mask,scale)
            except ValueError as exc:
                return {**result,"reason":"nonfinite_native_projection","detail":str(exc),"iterations":iterations},None,None
            actual_delta=replacement.float()-recipient.product.float()
            actual_count=int(actual_delta.ne(0).sum())
            actual_norm=self.norm(actual_delta)
            relative_error=abs(actual_norm-target_norm)/target_norm
            trace={"scale":scale,"update":update+1,"floored_coordinate_count":floored,
                   "actual_output_norm":actual_norm,"relative_norm_error":relative_error,
                   "actual_changed_count":actual_count}
            iterations.append(trace)
            best={**result,**{k:v for k,v in trace.items() if k!="update"},"updates":update+1,
                  "iterations":iterations,"replacement_checksum":_tensor_digest(replacement)}
            if relative_error<=self.relative_tolerance and actual_count==n_active:
                return {**best,"matched":True,"reason":None},selection,replacement
            if actual_norm<=1e-12:break
            scale*=target_norm/actual_norm
        return {**best,"reason":"native_count_or_norm_tolerance_not_met"},None,None
