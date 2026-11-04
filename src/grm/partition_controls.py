"""Outcome-blind coordinate/count/native output-norm controls."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from grm.partition_patch import (FrozenPartition,PartitionPatch,_digest,_tensor_digest,
    _check_activation,_mlp,runtime_fingerprint)


class FrozenCoordinates(FrozenPartition):
    """Explicit control coordinates, not a claimed natural sign regime."""
    def __init__(self,reference,mask,label):
        reference.validate_integrity()
        if reference.condition!="K" or reference.origin!="baseline" or not label:
            raise ValueError("control requires an unmodified K reference and explicit label")
        if mask.dtype!=torch.bool or mask.shape!=reference.product.shape:
            raise ValueError("boolean coordinate mask with exact product shape required")
        self.reference,self.regime=reference,label
        self._mask=mask.detach().cpu().clone()
        self._checksum=_digest([reference.checksum,label,_tensor_digest(self._mask)])


class NativeProductPatch(PartitionPatch):
    """Use a frozen native replacement for norm controls or zero ablation."""
    def __init__(self,model,recipient,donor,selection,replacement):
        super().__init__(model,recipient,donor,selection,mode="product",alpha=1)
        replacement=replacement.detach().cpu().clone()
        if replacement.shape!=recipient.product.shape or replacement.dtype!=recipient.product.dtype or not torch.isfinite(replacement).all():
            raise ValueError("finite native replacement with exact shape/dtype required")
        if not torch.equal(replacement[~selection.mask],recipient.product[~selection.mask]):
            raise ValueError("replacement changes unselected coordinates")
        self.replacement=replacement
        self._replacement_checksum=_tensor_digest(replacement)

    def _edit(self,name,output):
        if name!="product" or _tensor_digest(self.replacement)!=self._replacement_checksum:
            raise ValueError("invalid/mutated native replacement")
        _check_activation(output,self.recipient.input_ids.shape[1])
        self.calls[name]=self.calls.get(name,0)+1
        if self.calls[name]!=1 or output.dtype!=self.recipient.product.dtype:
            raise ValueError("projection count/native dtype mismatch")
        actual=output[0,self.recipient.site.position]
        if not torch.equal(actual,self.recipient.product.to(actual.device)):
            raise ValueError("recipient product differs from baseline")
        mask=self.partition.mask.to(output.device)
        changed=output.clone()
        changed[0,self.recipient.site.position,mask]=self.replacement.to(output.device)[mask]
        self.changed_coordinate_counts[name]=int((changed[0,self.recipient.site.position]!=actual).sum())
        self.input_object_preserved[name]=False
        return changed


class OutputNormMatcher:
    def __init__(self,model,layer,relative_tolerance=.02,scale_range=(.25,4.),max_updates=4):
        if not 0<relative_tolerance<1 or not 0<scale_range[0]<=scale_range[1] or max_updates<1:
            raise ValueError("invalid frozen matching specification")
        self.runtime=runtime_fingerprint(model)
        self.model=model
        self.weight=_mlp(model,layer).down_proj.weight.detach().float()
        self.relative_tolerance=relative_tolerance
        self.scale_range=scale_range
        self.max_updates=max_updates

    def norm(self,delta):
        if runtime_fingerprint(self.model)!=self.runtime:
            raise ValueError("model changed during matching")
        return float(F.linear(delta.to(device=self.weight.device,dtype=torch.float32),self.weight).norm())

    def match(self,recipient,donor,target,seed):
        """No logits or candidate scores enter this deterministic procedure.

        Match selected count AND actual native changed count. Sampling strata
        use only baseline nonzero native coordinate differences. Fail closed
        when disjoint matching or native precision makes this infeasible.
        """
        target.validate_integrity()
        m=target.mask
        delta=donor.product.float()-recipient.product.float()
        active=delta.ne(0)
        n=int(m.sum());n_active=int((m&active).sum())
        pools=[torch.nonzero((~m)&active,as_tuple=True)[0],torch.nonzero((~m)&(~active),as_tuple=True)[0]]
        counts=[n_active,n-n_active]
        result={"seed":int(seed),"matched":False,"selected_count":n,
                "target_changed_count":n_active,"reason":None}
        if not n or not n_active:
            return {**result,"reason":"empty_mask_or_zero_native_target_delta"},None,None
        if any(len(pool)<count for pool,count in zip(pools,counts)):
            return {**result,"reason":"insufficient_disjoint_active_or_inactive_coordinates"},None,None
        generator=torch.Generator(device="cpu").manual_seed(int(seed))
        random_mask=torch.zeros_like(m)
        for pool,count in zip(pools,counts):
            if count:
                random_mask[pool[torch.randperm(len(pool),generator=generator)[:count]]]=True
        selection=FrozenCoordinates(target.reference,random_mask,f"matched_random_seed_{seed}")
        target_norm=self.norm(delta*m)
        raw_norm=self.norm(delta*random_mask)
        result.update(target_output_norm=target_norm,raw_output_norm=raw_norm,
                      selected_indices=torch.nonzero(random_mask,as_tuple=True)[0].tolist())
        if min(target_norm,raw_norm)<=1e-12 or not math.isfinite(target_norm+raw_norm):
            return {**result,"reason":"zero_or_nonfinite_projected_norm"},None,None
        scale=target_norm/raw_norm
        best=None
        for update in range(self.max_updates):
            if not self.scale_range[0]<=scale<=self.scale_range[1]:
                return {**result,"reason":"required_scale_outside_frozen_range","scale":scale},None,None
            replacement=recipient.product.clone()
            replacement[random_mask]=(recipient.product[random_mask].float()+scale*delta[random_mask]).to(replacement.dtype)
            actual_delta=replacement.float()-recipient.product.float()
            actual_count=int(actual_delta.ne(0).sum())
            actual_norm=self.norm(actual_delta)
            relative_error=abs(actual_norm-target_norm)/target_norm
            best={**result,"scale":scale,"updates":update+1,"actual_output_norm":actual_norm,
                  "relative_norm_error":relative_error,"actual_changed_count":actual_count,
                  "replacement_checksum":_tensor_digest(replacement)}
            if relative_error<=self.relative_tolerance and actual_count==n_active:
                return {**best,"matched":True,"reason":None},selection,replacement
            if actual_norm<=1e-12:break
            scale*=target_norm/actual_norm
        return {**best,"reason":"native_count_or_norm_tolerance_not_met"},None,None
