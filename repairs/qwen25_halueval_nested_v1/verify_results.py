"""Independent token, split, preprocessing, model-prediction and CI audits."""
import hashlib,json,warnings
from pathlib import Path
import joblib
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/qwen25_halueval_nested_v1/results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 from datetime import datetime,timezone
 manifest=json.loads((OUT/'manifest.json').read_text())['identity'];protocol=manifest['protocol']
 assert sha(ROOT/'protocols/qwen25_halueval_nested_layers_v1.json')==manifest['protocol_sha256']
 for name,digest in manifest['sources'].items():assert sha(ROOT/name)==digest,name
 assert json.loads((OUT.parent/'analyze_exit.json').read_text())['exit_code']==0
 assert json.loads((OUT/'DONE.json').read_text())['n_pairs']==10000
 collection=json.loads((OUT/'COLLECTION_DONE.json').read_text())
 assert sha(OUT/'features.csv')==collection['features_sha256']
 assert collection['total_unique_forward_calls']==20000 and collection['full_LM_calls']==4
 frame=pd.read_csv(OUT/'features.csv').sort_values(['pair_id','answer_type']).reset_index(drop=True)
 assert len(frame)==20000 and frame.pair_id.nunique()==10000
 assert not frame.duplicated(['pair_id','answer_type']).any()
 assert frame.groupby('pair_id').answer_type.agg(set).map(lambda v:v=={'correct','halluc'}).all()
 indexed=frame.set_index(['pair_id','answer_type']);n_tokens=0;max_rho_error=0.;artifact_hashes={}
 for number,case in enumerate(sorted(set(frame.pair_id))):
  key=hashlib.sha256(('pair:'+case).encode()).hexdigest();record=json.loads((OUT/'checkpoints'/(key+'.json')).read_text())
  path=OUT/record['tokens_path'];assert sha(path)==record['tokens_sha256'];artifact_hashes[str(path.relative_to(OUT))]=record['tokens_sha256']
  assert record['all_L20_parent_checks_passed']
  with np.load(path,allow_pickle=False) as token:
   for label in ['correct','halluc']:
    values=token[label];assert values.shape[0]==28 and values.shape[2]==5
    assert values.shape[1]==int(indexed.loc[(case,label),'n_tokens'])
    assert np.isfinite(values).all() and (values[:,:,4]>0).all()
    error=np.max(np.abs(values[:,:,:4].sum(2)-1));max_rho_error=max(max_rho_error,float(error));assert error<1e-5
    means=values.astype(float).mean(1);state=values[:,:,:4].argmax(2);src=state[:,:-1];dest=state[:,1:]
    support=(src==2).sum(1);count=((src==2)&(dest==2)).sum(1)
    loop=np.divide(count,support,out=np.full(28,np.nan),where=support>0)
    row=indexed.loc[(case,label)]
    for layer in range(28):
     names=['rho_pp','rho_pn','rho_np','rho_nn','abs_mass'];actual=row[[f'L{layer}_{n}' for n in names]].to_numpy(float)
     np.testing.assert_allclose(actual,means[layer],rtol=1e-10,atol=1e-10)
     np.testing.assert_allclose(row[f'L{layer}_np_self_loop'],loop[layer],rtol=0,atol=1e-12,equal_nan=True)
     assert int(row[f'L{layer}_np_departures'])==support[layer]
    n_tokens+=values.shape[1]
  if (number+1)%1000==0:print('TOKEN_AUDIT',number+1,flush=True)
 selections=json.loads((OUT/'selections.json').read_text());oof=pd.read_csv(OUT/'nested_oof.csv');report=json.loads((OUT/'report.json').read_text())
 assert len(selections)==5 and oof.groupby('pair_id').fold.nunique().eq(1).all()
 assert frame.pair_id.tolist()==oof.pair_id.tolist() and frame.answer_type.tolist()==oof.answer_type.tolist()
 model_hashes={};selected=[]
 for result in selections:
  fold=result['fold'];train_groups=set(result['outer_train_groups']);test_groups=set(result['outer_test_groups'])
  assert not train_groups&test_groups and train_groups|test_groups==set(frame.pair_id)
  assert test_groups==set(oof.loc[oof.fold==fold,'pair_id'])
  coverage={}
  for split in result['inner_group_splits']:
   t=set(split['train_groups']);v=set(split['validation_groups']);assert not t&v and t|v==train_groups
   assert not (t|v)&test_groups
   for g in v:coverage[g]=coverage.get(g,0)+1
  assert set(coverage)==train_groups and set(coverage.values())=={1}
  curve=result['selection_curve'];assert sorted(r['layer'] for r in curve)==list(range(28))
  for row in curve:assert abs(np.mean(np.array(row['inner_augmented_aurocs'])-row['inner_baseline_aurocs'])-row['mean_inner_delta'])<1e-12
  maximum=max(r['mean_inner_delta'] for r in curve);layer=min(r['layer'] for r in curve if maximum-r['mean_inner_delta']<=1e-12)
  assert layer==result['selected_layer'];selected.append(layer)
  train=frame.pair_id.isin(train_groups).to_numpy();test=frame.pair_id.isin(test_groups).to_numpy()
  for name,cols in result['columns'].items():
   path=OUT/'models'/str(fold)/(name+'.joblib');model_hashes[str(path.relative_to(OUT))]=sha(path);model=joblib.load(path)
   X=frame.loc[train,cols].to_numpy(float)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore',RuntimeWarning);median=np.nanmedian(X,axis=0)
   median=np.nan_to_num(median,nan=0.)
   np.testing.assert_allclose(model.named_steps['imputer'].statistics_,median,rtol=0,atol=1e-10)
   transformed=model.named_steps['imputer'].transform(X)
   np.testing.assert_allclose(model.named_steps['scaler'].mean_,transformed.mean(0),rtol=1e-10,atol=1e-10)
   pred=model.predict_proba(frame.loc[test,cols].to_numpy(float))[:,1]
   np.testing.assert_allclose(pred,oof.loc[test,name],rtol=0,atol=1e-12)
   assert abs(roc_auc_score(oof.loc[test,'label'],pred)-result['test_aurocs'][name])<1e-12
 assert selected==report['selected_layers']
 # Independent sklearn sample-weighted paired bootstrap, rather than production rank kernel.
 y=oof.label.to_numpy(int);codes,groups=pd.factorize(oof.pair_id,sort=False);names=['baseline','selected_augmented','selected_regime'];dist={n:[] for n in names};delta=[]
 rng=np.random.default_rng(protocol['seed'])
 for k in range(protocol['bootstrap_rounds']):
  weights=np.bincount(rng.choice(len(groups),len(groups)),minlength=len(groups))[codes]
  values={n:roc_auc_score(y,oof[n],sample_weight=weights) for n in names}
  for n,value in values.items():dist[n].append(value)
  delta.append(values['selected_augmented']-values['baseline'])
  if (k+1)%500==0:print('INDEPENDENT_BOOTSTRAP',k+1,flush=True)
 for n in names:
  assert abs(roc_auc_score(y,oof[n])-report['models'][n]['point'])<1e-12
  np.testing.assert_allclose(np.percentile(dist[n],[2.5,97.5]),report['models'][n]['ci95'],rtol=0,atol=1e-12)
 np.testing.assert_allclose(np.percentile(delta,[2.5,97.5]),report['primary_delta']['ci95'],rtol=0,atol=1e-12)
 result={'status':'passed','completed_utc':datetime.now(timezone.utc).isoformat(),'n_pairs':10000,'n_sequences':20000,
  'all_raw_token_statistics_reaggregated':True,'token_count':n_tokens,'maximum_rho_sum_error':max_rho_error,
  'all_layer_masses_and_np_transitions_verified':True,'all_5_outer_and_15_inner_group_splits_verified':True,
  'heldout_groups_absent_from_inner_selection':True,'all_28_candidate_scores_and_tie_rules_verified':True,
  'outer_train_only_preprocessing_verified':True,'all_20_saved_models_reproduce_outer_predictions':True,
  'sklearn_independent_2000_round_paired_bootstrap_matches':True,'selected_layers':selected,
  'sources_unchanged_since_launch':True,'features_sha256':sha(OUT/'features.csv'),'models_sha256':model_hashes,
  'token_artifact_index_sha256':hashlib.sha256(json.dumps(artifact_hashes,sort_keys=True).encode()).hexdigest(),
  'audit_script_sha256':sha(Path(__file__))}
 (OUT/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
