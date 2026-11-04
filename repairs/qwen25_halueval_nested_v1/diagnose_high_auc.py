"""Posthoc descriptive checks only: no training, model loading, or inference."""
import hashlib,json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[2]
old=ROOT/'experiments/qwen25_halueval_detection_v1/full/results';new=ROOT/'experiments/qwen25_halueval_nested_v1/results'
f=pd.read_csv(old/'features.csv');oof=pd.read_csv(new/'nested_oof.csv');y=f.answer_type.eq('halluc').astype(int)
columns=['n_tokens','logprob_mean','logprob_sum','entropy_mean','top1_prob_mean','logit_gap_mean']
features={c:{'raw_auc_higher_means_hallucinated':float(roc_auc_score(y,f[c])),
 'by_label':f.groupby('answer_type')[c].agg(['mean','median','std','min','max']).to_dict('index')} for c in columns}
pivot=f.pivot(index='pair_id',columns='answer_type',values='n_tokens');exact=pivot.index[pivot.correct==pivot.halluc]
subsets={}
for label,sub in [('all',oof),('equal_length',oof[oof.pair_id.isin(exact)])]:
 subsets[label]={'n_pairs':int(sub.pair_id.nunique()),'auroc':{name:float(roc_auc_score(sub.label,sub[name])) for name in ['baseline','selected_augmented','selected_regime','fixed_L20']}}
identity_error=(f.logprob_sum-f.logprob_mean*f.n_tokens).abs()
x={'scope':'posthoc_descriptive_diagnosis_not_new_primary_test','new_fits':0,'GPU_forward_calls':0,
 'features':features,'correct_shorter_pairs':int((pivot.correct<pivot.halluc).sum()),
 'np_self_loop_missing_by_label':f.groupby('answer_type').np_self_loop.apply(lambda s:int(s.isna().sum())).to_dict(),
 'logprob_sum_equals_length_times_mean_up_to_native_reduction_rounding_max_error':float(identity_error.max()),
 'fixed_nested_oof_evaluated_on_subsets_without_retraining':subsets,
 'interpretation':['high_combined_AUC_is_not_regime_only_AUC','length_and_answer_distribution_are_strong_benchmark_predictors',
 'sum_logprob_contains_length_information','subset_performance_drops_do_not_identify_a_causal_length_effect',
 'equal_length_subset_is_small_and_posthoc','primary_nested_gain_does_not_prove_fact_semantics_or_external_generalization'],
 'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [old/'features.csv',new/'nested_oof.csv']}}
current_path=new/'features.csv';current=pd.read_csv(current_path,usecols=['answer_type','L5_np_self_loop'])
x['L5_np_self_loop_missing_by_label']=current.groupby('answer_type').L5_np_self_loop.apply(lambda a:int(a.isna().sum())).to_dict()
x['provenance'][str(current_path.relative_to(ROOT))]=hashlib.sha256(current_path.read_bytes()).hexdigest()
path=new.parent/'high_auc_diagnosis.json';path.write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps({'correct_shorter_pairs':x['correct_shorter_pairs'],'subsets':subsets,'max_logprob_sum_identity_error':identity_error.max()},indent=2))
