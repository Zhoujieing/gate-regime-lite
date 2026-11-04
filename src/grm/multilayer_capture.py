"""Minimal actual gate/up/product capture, one CPU transfer per layer."""
import numpy as np
import torch
from grm.regimes import regime_tensors
from grm.transitions import RHO_NAMES,dominant_regimes,self_loop

class MinimalLayerCapture:
    def __init__(self,model,layers,start,end):
        self.model,self.layers,self.start,self.end=model,list(layers),start,end
        self.pending={};self.out={};self.handles=[]
    def projection(self,layer,name):
        def hook(module,args,output):self.pending.setdefault(layer,{})[name]=output[0,self.start:self.end].detach()
        return hook
    def product(self,layer):
        def hook(module,args):
            if layer in self.out:raise ValueError('layer invoked repeatedly')
            x=self.pending.pop(layer);g=x['g'];v=x['v'];z=args[0][0,self.start:self.end].detach().float()
            masks=regime_tensors(g,v);a=z.abs();mass=a.sum(-1)
            rho=[(a*masks[name].to(a.dtype)).sum(-1)/mass.clamp_min(1e-12) for name in ['pp','pn','np','nn']]
            values=torch.stack([*rho,mass],dim=-1).cpu().numpy()
            if not np.isfinite(values).all() or not (values[:,-1]>0).all() or not np.allclose(values[:,:4].sum(1),1,rtol=0,atol=1e-5):raise ValueError('invalid layer statistics')
            self.out[layer]=values
        return hook
    def __enter__(self):
        if self.start<0 or self.end<=self.start:raise ValueError('empty/invalid answer slice')
        try:
            for layer in self.layers:
                mlp=self.model.model.layers[layer].mlp
                self.handles.extend([mlp.gate_proj.register_forward_hook(self.projection(layer,'g')),mlp.up_proj.register_forward_hook(self.projection(layer,'v')),mlp.down_proj.register_forward_pre_hook(self.product(layer))])
        except Exception:self.remove();raise
        return self
    def remove(self):
        for h in self.handles:h.remove()
        self.handles=[];self.pending={}
    def __exit__(self,kind,value,tb):
        self.remove()
        if kind is None and set(self.out)!=set(self.layers):raise ValueError('missing layer captures')
        return False

def aggregate(values,layer):
    mean=values.astype(np.float64).mean(0);loop,support=self_loop(dominant_regimes(values[:,:4]))
    return {**{f'L{layer}_{name}':float(mean[j]) for j,name in enumerate([*RHO_NAMES,'abs_mass'])},
        f'L{layer}_np_self_loop':loop,f'L{layer}_np_departures':support}
