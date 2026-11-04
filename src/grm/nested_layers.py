"""Nested grouped selection of one SwiGLU layer; outer labels never select it."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from grm.evaluate import _make_pipeline
from grm.run_store import atomic_json

LOGITS=['n_tokens','logprob_mean','logprob_sum','entropy_mean','top1_prob_mean','logit_gap_mean']
REGIMES=['rho_pp','rho_pn','rho_np','rho_nn','np_self_loop']

def baseline_columns(layers):return LOGITS+[f'L{layer}_abs_mass' for layer in layers]
def regime_columns(layer):return [f'L{layer}_{name}' for name in REGIMES]

def splits_for(y,groups,n,seed):
    splits=list(StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    coverage=np.zeros(len(y),dtype=int)
    for train,test in splits:
        if set(groups[train])&set(groups[test]):raise ValueError('group leakage')
        if len(np.unique(y[train]))!=2 or len(np.unique(y[test]))!=2:raise ValueError('single-class split')
        coverage[test]+=1
    if not np.all(coverage==1):raise ValueError('incomplete split coverage')
    return splits


def select_layer(frame,y,groups,layers,inner_folds=3,seed=1701,callback=None):
    """This API receives outer-training data only, including preprocessing."""
    y=np.asarray(y);groups=np.asarray(groups)
    inner=splits_for(y,groups,inner_folds,seed);base=baseline_columns(layers)
    baselines=[]
    for train,val in inner:
        model=_make_pipeline(.5).fit(frame.iloc[train][base].to_numpy(float),y[train])
        baselines.append(roc_auc_score(y[val],model.predict_proba(frame.iloc[val][base].to_numpy(float))[:,1]))
    curves=[]
    for layer in layers:
        cols=base+regime_columns(layer);scores=[]
        for train,val in inner:
            model=_make_pipeline(.5).fit(frame.iloc[train][cols].to_numpy(float),y[train])
            scores.append(roc_auc_score(y[val],model.predict_proba(frame.iloc[val][cols].to_numpy(float))[:,1]))
        row={'layer':layer,'inner_baseline_aurocs':baselines,'inner_augmented_aurocs':scores,
             'mean_inner_delta':float(np.mean(np.asarray(scores)-baselines))}
        curves.append(row)
        if callback:callback(row)
    # Maximal mean validation gain; deterministic smallest layer within 1e-12.
    maximum=max(r['mean_inner_delta'] for r in curves)
    selected=min(r['layer'] for r in curves if maximum-r['mean_inner_delta']<=1e-12)
    inner_groups=[{'train_groups':sorted(set(groups[t].tolist())), 'validation_groups':sorted(set(groups[v].tolist()))} for t,v in inner]
    return selected,curves,inner_groups


def fit_outer_fold(frame,y,groups,train,test,layers,fold,seed=1701,callback=None,inner_folds=3):
    y=np.asarray(y);groups=np.asarray(groups)
    if set(groups[train])&set(groups[test]):raise ValueError('outer group leakage')
    selected,curves,inner=select_layer(frame.iloc[train].reset_index(drop=True),y[train],groups[train],layers,
        inner_folds,seed+101*(fold+1),callback)
    base=baseline_columns(layers)
    columns={'baseline':base,'selected_augmented':base+regime_columns(selected),
             'selected_regime':regime_columns(selected)}
    if 20 in layers:columns['fixed_L20']=base+regime_columns(20)
    predictions={};models={}
    for name,cols in columns.items():
        model=_make_pipeline(.5).fit(frame.iloc[train][cols].to_numpy(float),y[train])
        predictions[name]=model.predict_proba(frame.iloc[test][cols].to_numpy(float))[:,1];models[name]=model
    return {'fold':fold,'selected_layer':selected,'selection_curve':curves,'inner_group_splits':inner,
        'outer_train_groups':sorted(set(groups[train].tolist())),'outer_test_groups':sorted(set(groups[test].tolist())),
        'columns':columns,'predictions':predictions,'models':models,
        'test_aurocs':{k:float(roc_auc_score(y[test],p)) for k,p in predictions.items()},
        'test_delta':float(roc_auc_score(y[test],predictions['selected_augmented'])-roc_auc_score(y[test],predictions['baseline']))}


def auc_kernel(y,score):
    order=np.argsort(score,kind='stable');ys=np.asarray(y)[order];p=np.asarray(score)[order]
    starts=np.r_[0,np.flatnonzero(np.diff(p)!=0)+1]
    def auc(w):
        w=np.asarray(w)[order];pos=np.add.reduceat(w*(ys==1),starts);neg=np.add.reduceat(w*(ys==0),starts)
        return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))
    return auc


def bootstrap_predictions(oof,rounds=2000,seed=1701):
    y=oof.label.to_numpy(int);codes,groups=pd.factorize(oof.pair_id,sort=False)
    names=[x for x in ['baseline','selected_augmented','selected_regime','fixed_L20'] if x in oof]
    kernels={n:auc_kernel(y,oof[n].to_numpy()) for n in names};dist={n:[] for n in names};delta=[]
    rng=np.random.default_rng(seed)
    for _ in range(rounds):
        counts=np.bincount(rng.choice(len(groups),len(groups)),minlength=len(groups));values={n:k(counts[codes]) for n,k in kernels.items()}
        for n,v in values.items():dist[n].append(v)
        delta.append(values['selected_augmented']-values['baseline'])
    def stat(values,point):
        return {'point':float(point),'ci95':np.percentile(values,[2.5,97.5]).tolist(),'bootstrap_std_ddof1':float(np.std(values,ddof=1))}
    result={n:stat(v,roc_auc_score(y,oof[n])) for n,v in dist.items()}
    return {'models':result,'primary_delta':stat(delta,result['selected_augmented']['point']-result['baseline']['point']),
        'rounds':rounds,'seed':seed,'CI_conditions_on_fixed_nested_OOF_predictions':True,'selection_and_retraining_uncertainty_not_rebootstrapped':True}


def run_nested(frame,store,protocol):
    frame=frame.sort_values(['pair_id','answer_type']).reset_index(drop=True)
    y=frame.answer_type.eq('halluc').to_numpy(int);groups=frame.pair_id.to_numpy()
    layers=protocol['layers'];splits=splits_for(y,groups,protocol['outer_folds'],protocol['seed'])
    oof=frame[['pair_id','answer_type']].copy();oof['label']=y;oof['fold']=-1
    names=['baseline','selected_augmented','selected_regime','fixed_L20']
    for n in names:oof[n]=np.nan
    selections=[];calls=0
    for fold,(train,test) in enumerate(splits):
        previous=store.load('outer:'+str(fold))
        if previous is None:
            def heartbeat(row):
                store.status('analyzing',stage='nested_selection',outer_fold=fold,inner_layer=row['layer'],outer_completed=len(selections))
                print(f'INNER outer={fold} layer={row["layer"]} delta={row["mean_inner_delta"]:.9g}',flush=True)
            result=fit_outer_fold(frame,y,groups,train,test,layers,fold,protocol['seed'],heartbeat,protocol['inner_folds'])
            model_root=store.root/'models'/str(fold);model_root.mkdir(parents=True,exist_ok=True)
            for name,model in result.pop('models').items():joblib.dump(model,model_root/(name+'.joblib'))
            result['test_indices']=test.tolist()
            store.save('outer:'+str(fold),result);previous=result
        if previous['test_indices']!=test.tolist():raise ValueError('outer split drift')
        for n,pred in previous['predictions'].items():oof.loc[test,n]=pred
        oof.loc[test,'fold']=fold;selections.append(previous)
        oof.to_csv(store.root/'nested_oof_partial.csv',index=False)
        print(f'OUTER_DONE fold={fold} selected={previous["selected_layer"]}',flush=True)
    if oof.fold.lt(0).any() or not np.isfinite(oof[names].to_numpy()).all():raise ValueError('incomplete OOF predictions')
    oof.to_csv(store.root/'nested_oof.csv',index=False)
    atomic_json(store.root/'selections.json',selections)
    report=bootstrap_predictions(oof,protocol['bootstrap_rounds'],protocol['seed'])
    for name in names:
        values=[s['test_aurocs'][name] for s in selections]
        report['models'][name].update(fold_aurocs=values,fold_mean=float(np.mean(values)),fold_std_ddof1=float(np.std(values,ddof=1)))
    report.update(n_pairs=len(set(groups)),n_sequences=len(frame),selected_layers=[s['selected_layer'] for s in selections],
        outer_folds=protocol['outer_folds'],inner_folds=protocol['inner_folds'],baseline_feature_count=len(baseline_columns(layers)),
        regime_signal_supported=report['models']['selected_regime']['ci95'][0]>.5,
        incremental_value_supported=report['primary_delta']['ci95'][0]>0,
        scope='historically_used_HaluEval_nested_internal_validation_not_fresh_independent_test')
    atomic_json(store.root/'report.json',report)
    return report
