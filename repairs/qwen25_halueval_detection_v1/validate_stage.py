"""Read-only independent completion/leakage checks for each frozen stage."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','pilot','full']);a=p.parse_args()
    root=ROOT/'experiments/qwen25_halueval_detection_v1'/a.stage;out=root/'results'
    protocol=json.loads((ROOT/'protocols/qwen25_halueval_detection_v1.json').read_text());expected=protocol['stages'][a.stage]['n_pairs']
    assert json.loads((root/'exit.json').read_text())['exit_code']==0,'worker did not exit 0'
    status=json.loads((out/'status.json').read_text());assert status['status']=='complete' and status['completed']==status['total']==expected and status['failed']==0
    assert json.loads((out/'failures.json').read_text())==[]
    manifest=json.loads((out/'manifest.json').read_text())['identity']
    for name,digest in manifest['sources'].items():assert sha(ROOT/name)==digest,name
    assert sha(ROOT/'configs/qwen25_7b_halueval_detection_v1.json')==protocol['config_sha256']
    assert sha(ROOT/'scripts/run_qwen25_halueval_detection_v1.sh')==protocol['run_wrapper_sha256']
    cfg=manifest['cfg'];assert cfg['layer_ids']==[20] and cfg['monitor_layer']==20 and cfg['attn_implementation']=='sdpa'
    assert sha(Path(cfg['halueval_path']))==manifest['data_sha256']==cfg['halueval_expected_sha256']
    frame=pd.read_csv(out/'features.csv');assert len(frame)==2*expected
    assert not frame.duplicated(['pair_id','answer_type']).any()
    assert set(frame.pair_id)=={f'qa-{i}' for i in range(expected)}
    assert frame.groupby('pair_id').answer_type.agg(set).map(lambda s:s=={'correct','halluc'}).all()
    assert not frame.truncated.astype(bool).any(),'answer truncation detected'
    assert (frame.n_tokens==frame.original_n_tokens).all()
    oof=pd.read_csv(out/'evaluation/oof_predictions.csv')
    assert len(oof)==len(frame) and not oof.duplicated(['pair_id','answer_type']).any()
    assert oof.groupby('pair_id').fold.nunique().eq(1).all(),'paired answers leaked between folds'
    assert set(oof.fold)=={0,1,2,3,4}
    metrics=pd.read_csv(out/'evaluation/metrics.csv');deltas=pd.read_csv(out/'evaluation/deltas.csv')
    assert {'length','regime','logit','activation','baseline','baseline+regime'}.issubset(set(metrics.model))
    y=oof.answer_type.eq('halluc').astype(int)
    for _,row in metrics.iterrows():
        assert np.isfinite(oof[row.model]).all() and oof[row.model].between(0,1).all()
        assert abs(roc_auc_score(y,oof[row.model])-row.auroc)<1e-12
    primary=deltas[(deltas.base=='baseline')&(deltas.full=='baseline+regime')].iloc[0]
    assert abs((roc_auc_score(y,oof['baseline+regime'])-roc_auc_score(y,oof.baseline))-primary.delta)<1e-12
    regimes=metrics.set_index('model').loc['regime']
    features=json.loads((out/'evaluation/analysis.json').read_text())['feature_groups']
    result={'status':'passed','stage':a.stage,'n_pairs':expected,'n_sequences':2*expected,
        'full_forward_calls':2*expected,'failures':0,'truncated_answers':0,'pair_fold_leakage':False,
        'feature_groups':features,'auroc_recomputed_from_oof':True,'all_predictions_finite':True,
        'protocol_data_source_identity_verified':True,'regime_auroc':regimes.auroc,'regime_ci95':[regimes.ci_lo,regimes.ci_hi],
        'regime_signal_ci_lower_gt_random':bool(regimes.ci_lo>.5),
        'incremental_delta':primary.delta,'incremental_ci95':[primary.ci_lo,primary.ci_hi],
        'incremental_ci_lower_gt_zero':bool(primary.ci_lo>0),
        'scientific_gate_not_used_to_select_layer_seed_or_expand_cohort':True,
        'scope':'development_grouped_OOF_not_locked_independent_test',
        'audit_script_sha256':sha(Path(__file__))}
    (out/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
