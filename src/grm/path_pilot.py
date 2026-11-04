"""Phase-A-only residual-path calibration. No localization or confirmation loop."""
from contextlib import contextmanager
from dataclasses import dataclass
import time

import numpy as np
import torch
import torch.nn.functional as F

from grm.partition_patch import (PartitionCapture,PatchSite,PartitionPatch,candidate_score,
    bidirectional_effects,runtime_fingerprint,_check_forward_input,_tensor_digest)
from grm.partition_controls import FrozenCoordinates
from grm.partition_experiment import GateFailure,mean_ci
from grm.run_store import atomic_json,file_hash


@dataclass
class ResidualSnapshot:
    input_ids: torch.Tensor
    hidden: torch.Tensor
    layer: int
    condition: str
    case_id: str
    runtime: str

    def __post_init__(self):
        self.input_ids=self.input_ids.detach().cpu().clone()
        self.hidden=self.hidden.detach().cpu().clone()
        self.digest=self.fingerprint()

    def fingerprint(self):
        return (_tensor_digest(self.input_ids),_tensor_digest(self.hidden),self.layer,self.condition,self.case_id,self.runtime)

    def validate(self):
        if self.digest!=self.fingerprint():
            raise GateFailure('residual snapshot mutated')


class ResidualPatch:
    """Replace complete decoder-block output at predeclared positions, once."""
    def __init__(self,model,recipient,donor,positions,alpha=1):
        recipient.validate();donor.validate()
        if alpha not in (0,1):raise ValueError('only exact zero or full residual replacement')
        if recipient.runtime!=donor.runtime or recipient.runtime!=runtime_fingerprint(model):raise GateFailure('foreign residual runtime')
        if (recipient.case_id,recipient.layer,recipient.hidden.shape,recipient.hidden.dtype)!=(donor.case_id,donor.layer,donor.hidden.shape,donor.hidden.dtype):raise GateFailure('residual pair mismatch')
        if recipient.input_ids.shape!=donor.input_ids.shape:raise GateFailure('residual input alignment differs')
        if not positions or len(set(positions))!=len(positions) or min(positions)<0 or max(positions)>=recipient.hidden.shape[1]:raise ValueError('invalid residual positions')
        self.model,self.rec,self.donor=model,recipient,donor
        self.positions=list(positions);self.alpha=alpha;self.handles=[];self.calls=0;self.forward_calls=0;self.used=False;self.changed=0

    def pre(self,module,args,kwargs):
        self.forward_calls+=1
        if self.forward_calls!=1:raise GateFailure('residual patch supports exactly one full forward')
        self.rec.validate();self.donor.validate()
        _check_forward_input(self.model,args,kwargs,self.rec.input_ids)
        if runtime_fingerprint(self.model)!=self.rec.runtime:raise GateFailure('model changed after residual capture')

    def edit(self,module,args,output):
        self.calls+=1
        if self.calls!=1 or not isinstance(output,tuple):raise GateFailure('unexpected block output/call count')
        h=output[0]
        if h.dtype!=self.rec.hidden.dtype or not torch.equal(h.detach().cpu(),self.rec.hidden):raise GateFailure('recipient residual differs from baseline')
        if self.alpha==0:return output
        changed=h.clone();changed[:,self.positions]=self.donor.hidden[:,self.positions].to(h.device)
        self.changed=int((changed!=h).sum())
        return (changed,*output[1:])

    def __enter__(self):
        if self.used or getattr(self.model,'_grm_residual_patch_active',False) or getattr(self.model,'_grm_partition_patch_active',None) is not None:raise GateFailure('nested/reused residual patch')
        self.used=True;self.model._grm_residual_patch_active=True
        try:
            self.handles.append(self.model.register_forward_pre_hook(self.pre,with_kwargs=True,prepend=True))
            self.handles.append(self.model.model.layers[self.rec.layer].register_forward_hook(self.edit,prepend=True))
        except Exception:self.remove();raise
        return self

    def remove(self):
        for h in self.handles:h.remove()
        self.handles=[]
        if hasattr(self.model,'_grm_residual_patch_active'):delattr(self.model,'_grm_residual_patch_active')

    def __exit__(self,kind,value,tb):
        self.remove()
        if kind is None:
            if self.forward_calls!=1 or self.calls!=1:raise GateFailure('residual edit not executed exactly once')
            self.rec.validate();self.donor.validate()
            if runtime_fingerprint(self.model)!=self.rec.runtime:raise GateFailure('model changed during residual patch')
        return False

    def diagnostics(self):
        return {'layer':self.rec.layer,'positions':self.positions,'alpha':self.alpha,'forward_calls':self.forward_calls,
            'edit_calls':self.calls,'changed_scalar_count':self.changed,'recipient':self.rec.condition,'donor':self.donor.condition}


@contextmanager
def capture_residuals(model,ids,case_id,condition,layers):
    snapshots={};handles=[];runtime=runtime_fingerprint(model)
    def capture(layer):
        def hook(module,args,output):
            if layer in snapshots or not isinstance(output,tuple):raise GateFailure('invalid residual capture output/calls')
            h=output[0]
            if h.ndim!=3 or tuple(h.shape[:2])!=tuple(ids.shape) or not torch.isfinite(h).all():raise GateFailure('invalid residual shape/value')
            snapshots[layer]=ResidualSnapshot(ids,h,layer,condition,case_id,runtime)
        return hook
    try:
        for layer in layers:handles.append(model.model.layers[layer].register_forward_hook(capture(layer)))
        yield snapshots
        if set(snapshots)!=set(layers):raise GateFailure('missing residual captures')
    finally:
        for handle in handles:handle.remove()


class PathPilot:
    CONDITIONS=('zero','final_residual','sequence_residual','whole_mlp','structural_null')
    def __init__(self,model,store,primary_layer=20):
        self.model,self.store,self.primary=model,store,primary_layer
        self.last=len(model.model.layers)-1
        if not 0<=primary_layer<self.last:raise ValueError('primary layer must precede final block')
        progress=store.root/'forward_progress.json'
        import json
        self.calls=json.loads(progress.read_text())['forward_calls'] if progress.exists() else 0
        self.timings=[];self.case='';self.weights=None

    def forward(self,row,condition,operation):
        ids=torch.tensor([row['conditions'][condition]['input_ids']],dtype=torch.long,device=next(self.model.parameters()).device)
        _check_forward_input(self.model,(),{'input_ids':ids,'attention_mask':torch.ones_like(ids),'use_cache':False},ids.detach().cpu())
        if self.weights is None:
            self.weights=self.model.lm_head.weight.detach()[[row['gold_token_id'],row['foil_token_id']]].float().clone()
        readout={}
        def head_pre(module,args):
            if readout:raise GateFailure('lm_head called more than once')
            h=args[0][:,-1].detach()
            if h.dtype!=next(self.model.parameters()).dtype:raise GateFailure('native final hidden dtype differs')
            values=F.linear(h.float(),self.weights)
            readout.update(hidden=h.cpu().clone(),fp32_candidate_logits=values.cpu().clone())
        handle=self.model.lm_head.register_forward_pre_hook(head_pre)
        if ids.device.type=='cuda':torch.cuda.synchronize()
        start=time.monotonic()
        try:
            with torch.inference_mode():out=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
        finally:handle.remove()
        if ids.device.type=='cuda':torch.cuda.synchronize()
        seconds=time.monotonic()-start;self.calls+=1;self.timings.append(seconds)
        self.store.status('running',stage='phase_A',case_id=row['case_id'],operation=operation,forward_calls=self.calls)
        atomic_json(self.store.root/'forward_progress.json',{'stage':'phase_A','case_id':row['case_id'],'operation':operation,'forward_calls':self.calls})
        print(f'FORWARD {self.calls} phase_A {row["case_id"]} {operation} {seconds:.3f}s',flush=True)
        logits=out.logits[:,-1:,:].detach().cpu().clone()
        if not readout or not torch.isfinite(logits).all() or not torch.isfinite(readout['fp32_candidate_logits']).all():raise GateFailure('missing/nonfinite readout')
        fp32=readout['fp32_candidate_logits'][0]
        native_two=logits[0,0,[row['gold_token_id'],row['foil_token_id']]].float()
        scores={'native':candidate_score(logits,row['gold_token_id'],row['foil_token_id']),
            'fp32_head':float(fp32[0]-fp32[1]),'native_candidate_logits':native_two.tolist(),'fp32_candidate_logits':fp32.tolist(),
            'native_logits_dtype':str(logits.dtype)}
        return scores,{'native_logits':logits,'final_norm_hidden':readout['hidden'],'fp32_candidate_logits':readout['fp32_candidate_logits']}

    def run_case(self,row,old):
        previous=self.store.load('phase_A:'+row['case_id'])
        if previous is not None:
            artifact=self.store.root/previous['tensor_artifact']
            if file_hash(artifact)!=previous['tensor_sha256']:raise GateFailure('cached tensor artifact differs')
            return previous
        self.case=row['case_id'];self.weights=None
        ids={label:torch.tensor([row['conditions'][label]['input_ids']],dtype=torch.long) for label in ['C','K']}
        if ids['C'].shape!=ids['K'].shape:raise GateFailure('unaligned inputs')
        p=row['conditions']['K']['patch_position'];changed=row['changed_token_positions']
        if p!=ids['K'].shape[1]-1 or max(changed)>=p:raise GateFailure('invalid structural-null positions')
        residuals={};products={};base={};tensors={};checks={};conditions={};before=self.calls
        site=PatchSite(self.primary,p)
        for label in ['C','K']:
            with capture_residuals(self.model,ids[label],row['case_id'],label,[self.primary,self.last]) as captured, PartitionCapture(self.model,ids[label],[site],row['case_id'],label,self.store.identity['protocol_sha256']) as cap:
                base[label],tensors['baseline_'+label]=self.forward(row,label,'baseline_'+label)
            residuals[label]=captured;products[label]=cap.snapshots[site]
            if base[label]['native']!=old['conditions']['target']['scores'][label]:raise GateFailure('baseline score differs from original development')
        checks['baseline_scores_equal_recorded_development']=True
        for name in self.CONDITIONS:
            results={};diagnostics=[];comparison=[]
            for rec,don,direction in [('K','C','C_to_K'),('C','K','K_to_C')]:
                if name=='whole_mlp':
                    selection=FrozenCoordinates(products['K'],torch.ones_like(products['K'].product,dtype=torch.bool),'whole_mlp')
                    patch=PartitionPatch(self.model,products[rec],products[don],selection)
                else:
                    layer=self.primary if name=='sequence_residual' else self.last
                    positions=list(range(ids[rec].shape[1])) if name=='sequence_residual' else changed if name=='structural_null' else [p]
                    patch=ResidualPatch(self.model,residuals[rec][layer],residuals[don][layer],positions,alpha=0 if name=='zero' else 1)
                with patch:
                    results[direction],tensors[name+'_'+direction]=self.forward(row,rec,name+'_'+direction)
                diagnostics.append(patch.diagnostics())
                key=name+'_'+direction
                if name!='whole_mlp':
                    expected='baseline_'+(don if name in ['final_residual','sequence_residual'] else rec)
                    err=float((tensors[key]['native_logits'].float()-tensors[expected]['native_logits'].float()).abs().max())
                    fp_error=abs(results[direction]['fp32_head']-base[don if name in ['final_residual','sequence_residual'] else rec]['fp32_head'])
                    comparison.append({'direction':direction,'max_abs_native_logit_error':err,'fp32_margin_error':fp_error})
                    if err!=0 or fp_error!=0:raise GateFailure(f'{name} exact path control failed: native={err}, fp32={fp_error}')
                elif results[direction]['native']!=old['conditions']['whole_L20']['scores'][direction]:raise GateFailure('original full-MLP native score did not reproduce')
            effects={readout:bidirectional_effects({**{label:base[label][readout] for label in ['C','K']},**{d:v[readout] for d,v in results.items()}}) for readout in ['native','fp32_head']}
            conditions[name]={'patched':results,'effects':effects,'diagnostics':diagnostics,'exact_checks':comparison}
            checks[name]=True
        if self.calls-before!=12:raise GateFailure('phase-A case budget changed')
        blob={'case_id':row['case_id'],'input_ids':ids,'residual_baselines':{label:{layer:s.hidden for layer,s in values.items()} for label,values in residuals.items()},
            'candidate_weight_rows_native':self.model.lm_head.weight.detach()[[row['gold_token_id'],row['foil_token_id']]].cpu().clone(),'forwards':tensors}
        folder=self.store.root/'tensors';folder.mkdir(exist_ok=True);path=folder/(row['case_id']+'.pt')
        tmp=path.with_suffix('.pt.tmp');torch.save(blob,tmp);tmp.replace(path)
        result={'case_id':row['case_id'],'cluster_id':row['cluster_id'],'baseline':base,'conditions':conditions,'checks':checks,
            'forward_calls':12,'tensor_artifact':str(path.relative_to(self.store.root)),'tensor_sha256':file_hash(path),
            'scope':'exploratory_path_engineering_not_partition_confirmation'}
        self.store.save('phase_A:'+row['case_id'],result)
        return result


def summarize(records):
    summaries={}
    for name in PathPilot.CONDITIONS:
        summaries[name]={}
        for readout in ['native','fp32_head']:
            summaries[name][readout]={}
            for metric in ['rescue','damage','bidirectional_effect']:
                values=[r['conditions'][name]['effects'][readout][metric] for r in records]
                stat=mean_ci(values);stat['std_ddof1']=float(np.std(values,ddof=1)) if len(values)>1 else None
                summaries[name][readout][metric]=stat
        differences={}
        for metric in ['rescue','damage','bidirectional_effect']:
            values=[r['conditions'][name]['effects']['fp32_head'][metric]-r['conditions'][name]['effects']['native'][metric] for r in records]
            differences[metric]=mean_ci(values);differences[metric]['std_ddof1']=float(np.std(values,ddof=1)) if len(values)>1 else None
        summaries[name]['paired_fp32_minus_native']=differences
    return {'n_cases':len(records),'path_controls_passed':all(all(r['checks'].values()) for r in records),
        'conditions':summaries,'phase_B_forward_calls':0,'phase_C_forward_calls':0,'confirmation_forward_calls':0,
        'old_partition_advance_passed':False,'scope':'exploratory_path_calibration_not_evidence_for_np_specificity'}
