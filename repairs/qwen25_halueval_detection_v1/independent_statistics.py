"""Independent count-weighted paired bootstrap from fixed OOF predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]

def auc_kernel(y,score):
    order=np.argsort(score,kind='stable');ys=np.asarray(y)[order]
    sorted_score=np.asarray(score)[order]
    starts=np.r_[0,np.flatnonzero(np.diff(sorted_score)!=0)+1]
    def auc(weights):
        w=np.asarray(weights)[order]
        pos=np.add.reduceat(w*(ys==1),starts)
        neg=np.add.reduceat(w*(ys==0),starts)
        denominator=pos.sum()*neg.sum()
        return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/denominator)
    return auc

def self_test():
    rng=np.random.default_rng(17)
    for n in [10,20,100]:
        y=np.tile([0,1],n//2);p=rng.integers(0,5,n).astype(float);w=rng.integers(0,5,n)
        w[0]=w[1]=1
        actual=auc_kernel(y,p)(w)
        assert abs(actual-roc_auc_score(y,p,sample_weight=w))<1e-12
    labels=np.array(['qa-0','qa-1','qa-2'])
    assert np.array_equal(np.random.default_rng(1701).choice(labels,20),labels[np.random.default_rng(1701).choice(3,20)])

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','pilot','full']);a=p.parse_args();self_test()
    out=ROOT/'experiments/qwen25_halueval_detection_v1'/a.stage/'results'
    frame=pd.read_csv(out/'evaluation/oof_predictions.csv');y=frame.answer_type.eq('halluc').to_numpy(int)
    codes,groups=pd.factorize(frame.pair_id,sort=False);n=len(groups)
    assert frame.groupby('pair_id').size().eq(2).all()
    names=['length','regime','logit','activation','baseline','baseline+regime']
    kernels={name:auc_kernel(y,frame[name].to_numpy()) for name in names}
    dist={name:[] for name in names};deltas=[]
    rng=np.random.default_rng(1701)
    for _ in range(2000):
        count=np.bincount(rng.choice(n,n,replace=True),minlength=n);weights=count[codes]
        values={name:func(weights) for name,func in kernels.items()}
        for name,value in values.items():dist[name].append(value)
        deltas.append(values['baseline+regime']-values['baseline'])
    published=pd.read_csv(out/'evaluation/metrics.csv').set_index('model')
    result={}
    for name,values in dist.items():
        auc=roc_auc_score(y,frame[name]);ci=np.percentile(values,[2.5,97.5])
        assert abs(auc-published.loc[name,'auroc'])<1e-12
        assert np.allclose(ci,published.loc[name,['ci_lo','ci_hi']].to_numpy(float),rtol=0,atol=1e-12)
        fold_auc=[roc_auc_score(sub.answer_type.eq('halluc'),sub[name]) for _,sub in frame.groupby('fold')]
        paired=frame.pivot(index='pair_id',columns='answer_type',values=name)
        concordance=(paired.halluc>paired.correct).astype(float)+.5*(paired.halluc==paired.correct)
        result[name]={'pooled_oof_auroc':auc,'bootstrap_ci95':ci.tolist(),
            'bootstrap_auroc_std_ddof1':float(np.std(values,ddof=1)),
            'fold_aurocs':fold_auc,'fold_auroc_mean':float(np.mean(fold_auc)),'fold_auroc_std_ddof1':float(np.std(fold_auc,ddof=1)),
            'within_pair_concordance':float(concordance.mean()),'within_pair_ties':int((paired.halluc==paired.correct).sum())}
    ci=np.percentile(deltas,[2.5,97.5]);d=pd.read_csv(out/'evaluation/deltas.csv');d=d[(d.base=='baseline')&(d.full=='baseline+regime')].iloc[0]
    assert np.allclose(ci,[d.ci_lo,d.ci_hi],rtol=0,atol=1e-12)
    stats={'status':'passed','stage':a.stage,'n_pairs':n,'bootstrap_rounds':2000,'seed':1701,
        'models':result,'baseline_plus_regime_delta':{'point':float(d.delta),'ci95':ci.tolist(),'bootstrap_std_ddof1':float(np.std(deltas,ddof=1))},
        'method':'paired group frequency weights; pre-sorted tie-aware Mann-Whitney AUROC; independently matches sklearn expanded-resample output',
        'CI_conditions_on_fixed_OOF_predictions_not_retraining':True,'fold_std_is_descriptive_not_seed_uncertainty':True}
    (out/'independent_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
