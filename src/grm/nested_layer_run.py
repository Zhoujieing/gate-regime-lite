"""Full 28-layer extraction then CPU nested CV, frozen before pilot inference."""
import argparse,json,os,time,traceback
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from grm.config import project_root,load_cfg
from grm.data_v2 import load_pairs
from grm.experiment_v2 import model_identity
from grm.hooks import RegimeCapture
from grm.model_io import load_model
from grm.pairs import build_chat_prefix
from grm.multilayer_capture import MinimalLayerCapture,aggregate
from grm.nested_layers import LOGITS,run_nested
from grm.run_store import RunStore,atomic_json,file_hash,source_hashes


def verify_values(actual,expected,protocol,what):
    if not np.isclose(actual,expected,rtol=protocol['reference_feature_relative_tolerance'],atol=protocol['reference_feature_absolute_tolerance'],equal_nan=True):
        raise ValueError(f'{what} differs: {actual} versus {expected}')


def collect_case(model,tok,cfg,row,parent,store,protocol,reference=False):
    prev=store.load('pair:'+row['pair_id'])
    if prev is not None:
        if file_hash(store.root/prev['tokens_path'])!=prev['tokens_sha256']:raise ValueError('token artifact differs')
        return prev,0
    start=time.monotonic();rows=[];tokens={};calls=0;device=next(model.parameters()).device
    prefix=build_chat_prefix(tok,row['prompt'],cfg['system_prompt'])
    for side,label in [('correct','correct'),('hallucinated','halluc')]:
        ans=tok(row[side],add_special_tokens=False)['input_ids'];n=len(ans);p=len(prefix)
        if not n or n>protocol['max_answer_tokens'] or p+n>protocol['max_input_tokens']:raise ValueError('empty/oversized answer or context; no truncation')
        old=parent.loc[(row['pair_id'],label)]
        if int(old.n_tokens)!=n or old.truncated:raise ValueError('parent tokenization/coverage differs')
        ids=torch.tensor([prefix+ans],device=device,dtype=torch.long)
        general=RegimeCapture(model,protocol['layers'],sl=slice(p,p+n),save_topk=False,check=True) if reference else nullcontext(None)
        with torch.inference_mode(),MinimalLayerCapture(model,protocol['layers'],p,p+n) as cap,general as other:
            out=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False) if reference else model.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
        calls+=1
        feats={'pair_id':row['pair_id'],'answer_type':label,**{name:float(old[name]) for name in LOGITS}}
        tokens[label]=np.stack([cap.out[layer] for layer in protocol['layers']])
        for layer in protocol['layers']:
            values=cap.out[layer];feats.update(aggregate(values,layer))
            if reference:
                expected=np.column_stack([other.out[layer][name].numpy() for name in ['rho_pp','rho_pn','rho_np','rho_nn','abs_mass']])
                if not np.allclose(values,expected,rtol=protocol['reference_feature_relative_tolerance'],atol=protocol['reference_feature_absolute_tolerance']):raise ValueError(f'general capture differs at L{layer}')
        for name in ['rho_pp','rho_pn','rho_np','rho_nn','abs_mass','np_self_loop']:
            verify_values(feats[f'L20_{name}'],float(old[name]),protocol,'cached L20 '+name)
        if reference:
            lp=out.logits[0,p-1:p+n-1].float().log_softmax(-1);prob=lp.exp();target=torch.tensor(ans,device=device)
            target_lp=lp.gather(-1,target[:,None]).squeeze(-1)
            verified={'logprob_mean':float(target_lp.mean()),'logprob_sum':float(target_lp.sum()),'entropy_mean':float(-(prob*lp).sum(-1).mean()),'top1_prob_mean':float(prob.max(-1).values.mean()),'logit_gap_mean':float((lp.topk(2,dim=-1).values[:,0]-lp.topk(2,dim=-1).values[:,1]).mean())}
            for name,value in verified.items():verify_values(value,float(old[name]),protocol,'cached logit '+name)
        rows.append(feats)
        del out
    folder=store.root/'tokens';folder.mkdir(exist_ok=True);path=folder/(row['pair_id']+'.npz');tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**tokens)
    tmp.replace(path)
    result={'pair_id':row['pair_id'],'rows':rows,'tokens_path':str(path.relative_to(store.root)),'tokens_sha256':file_hash(path),'reference_all_layers':reference,'forward_calls':calls,'elapsed_seconds':time.monotonic()-start,'all_L20_parent_checks_passed':True}
    store.save('pair:'+row['pair_id'],result)
    return result,calls


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['collect','analyze'],required=True);p.add_argument('--gpu-id',default='2');args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu_id if args.stage=='collect' else ''
    root=project_root();protocol_path=root/'protocols/qwen25_halueval_nested_layers_v1.json';protocol=json.loads(protocol_path.read_text())
    cfg=load_cfg('configs/qwen25_7b_halueval_detection_v1.json');cfg['attn_implementation']='sdpa'
    parent_path=root/'experiments/qwen25_halueval_detection_v1/full/results';previous=json.loads((parent_path/'manifest.json').read_text())['identity']
    for name,digest in previous['sources'].items():
        if file_hash(root/name)!=digest:raise ValueError('original validated source changed: '+name)
    if model_identity(cfg)!=previous['model']:raise ValueError('model changed from audited parent run')
    if file_hash(cfg['halueval_path'])!=previous['data_sha256']:raise ValueError('data identity changed')
    if previous['packages']!=__import__('grm.utils',fromlist=['package_versions']).package_versions():raise ValueError('runtime packages changed')
    weights_path=root/'experiments/qwen25_halueval_detection_v1/model_weight_sha256.json';weights=json.loads(weights_path.read_text())
    if weights['model_identity']!=model_identity(cfg) or not weights['fresh_full_rehash']:raise ValueError('weight provenance differs')
    identity={'protocol_sha256':file_hash(protocol_path),'parent_manifest_sha256':file_hash(parent_path/'manifest.json'),'parent_features_sha256':file_hash(parent_path/'features.csv'),
        'model':model_identity(cfg),'weight_hash_file_sha256':file_hash(weights_path),'data_sha256':previous['data_sha256'],'sources':source_hashes(root),
        'gpu_id':args.gpu_id,'versions':{'torch':torch.__version__,'transformers':version('transformers'),'sklearn':version('scikit-learn')},'protocol':protocol}
    store=RunStore(root/'experiments/qwen25_halueval_nested_v1/results',identity)
    try:
        if args.stage=='analyze':
            if not (store.root/'COLLECTION_DONE.json').exists():raise ValueError('collection is incomplete')
            torch.set_num_threads(1)
            frame=pd.read_csv(store.root/'features.csv')
            report=run_nested(frame,store,protocol)
            store.status('complete',stage='nested_evaluation',n_pairs=report['n_pairs'],incremental_value_supported=report['incremental_value_supported'])
            atomic_json(store.root/'DONE.json',{'status':'complete','stage':'nested_evaluation','n_pairs':10000})
            return
        if not torch.cuda.is_available():raise ValueError('CUDA unavailable')
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        free,total=torch.cuda.mem_get_info()
        atomic_json(store.root/'hardware.json',{'gpu_id':args.gpu_id,'name':torch.cuda.get_device_name(),'free_bytes':free,'total_bytes':total})
        if free<protocol['minimum_free_GPU_GiB']*1024**3:raise ValueError('insufficient free GPU memory')
        parent=pd.read_csv(parent_path/'features.csv').set_index(['pair_id','answer_type'])
        pairs,_=load_pairs(cfg,'qa',0)
        if len(pairs)!=10000:raise ValueError('cohort differs')
        pending=any(store.load('pair:'+r['pair_id']) is None for r in pairs)
        model=tok=None
        if pending:store.status('loading_model',stage='multilayer_collection');model,tok=load_model(cfg)
        records=[];new_calls=0;timings=[];cumulative_pair_seconds=0.
        for i,row in enumerate(pairs):
            record,calls=collect_case(model,tok,cfg,row,parent,store,protocol,row['pair_id'] in protocol['reference_all_layers_case_ids'])
            records.extend(record['rows']);new_calls+=calls;cumulative_pair_seconds+=record['elapsed_seconds']
            if cumulative_pair_seconds>protocol['actual_unique_pair_collection_time_cap_seconds']:raise ValueError('actual collection time exceeded frozen cap')
            if not record['reference_all_layers']:timings.append(record['elapsed_seconds'])
            store.status('running',stage='multilayer_collection',completed=i+1,total=10000,new_forward_calls=new_calls,failed=0)
            print(f'PAIR {i+1}/10000 {row["pair_id"]} new_forwards={calls} total_new={new_calls} elapsed={record["elapsed_seconds"]:.3f}s',flush=True)
            if i+1==protocol['engineering_pairs']:
                estimate=1.5*float(np.median(timings))*10000;peak=torch.cuda.max_memory_allocated() if model else 0
                engineering={'n_pairs':i+1,'all_reference_checks_passed':True,'L20_cache_checks_passed':True,'median_pair_seconds':float(np.median(timings)),
                    'estimated_collection_seconds':estimate,'peak_allocated_bytes':peak,'budget_seconds':protocol['engineering_max_estimated_collection_seconds']}
                atomic_json(store.root/'engineering.json',engineering)
                if estimate>protocol['engineering_max_estimated_collection_seconds'] or peak>protocol['engineering_max_allocated_GPU_GiB']*1024**3:raise ValueError('frozen collection resource budget exceeded')
                print('ENGINEERING_PASSED '+json.dumps(engineering),flush=True)
        frame=pd.DataFrame(records)
        if len(frame)!=20000 or frame.duplicated(['pair_id','answer_type']).any():raise ValueError('incomplete/duplicated collection')
        frame.to_csv(store.root/'features.csv',index=False)
        atomic_json(store.root/'COLLECTION_DONE.json',{'status':'complete','n_pairs':10000,'total_unique_forward_calls':20000,'new_forward_calls':new_calls,'full_LM_calls':4,'backbone_only_calls':19996,'features_sha256':file_hash(store.root/'features.csv')})
        store.status('collection_complete',n_pairs=10000,new_forward_calls=new_calls,stage='multilayer_collection')
    except Exception as exc:
        store.status('stopped_at_gate',stage=args.stage,error=f'{type(exc).__name__}: {exc}')
        atomic_json(store.root/f'STOP_{args.stage}.json',{'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(),'thresholds_relaxed':False})
        print(traceback.format_exc(),flush=True);raise SystemExit(2)

if __name__=='__main__':main()
