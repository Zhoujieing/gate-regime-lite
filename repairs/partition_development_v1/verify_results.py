import csv,hashlib,json,math,statistics
from pathlib import Path
r=Path('/home/wyj/test/idea1/gate_regime_lite');out=r/'experiments/partition_development_v1/results'
rows=[json.loads(x) for x in (r/'data/partition_causal_v1/development.jsonl').read_text().splitlines()]
records=[json.loads((out/'checkpoints'/(hashlib.sha256(('development:'+x['case_id']).encode()).hexdigest()+'.json')).read_text()) for x in rows]
assert len(records)==32
report=json.loads((out/'development/report.json').read_text());meta=json.loads((out/'manifest.json').read_text())['identity']
for name,digest in meta['sources'].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==digest,name
errors=[];matched=0;unmatched=[];expected=0;flat=[]
for row,rec in zip(rows,records):
    assert row['case_id']==rec['case_id'] and row['cluster_id']==rec['cluster_id']
    mask=set(rec['parent_mask_indices']);good=0
    for key,cond in rec['conditions'].items():
        s=cond['scores'];e=cond['effects']
        assert math.isclose(e['rescue'],s['C_to_K']-s['K'],abs_tol=1e-12)
        assert math.isclose(e['damage'],s['C']-s['K_to_C'],abs_tol=1e-12)
        assert math.isclose(e['bidirectional_effect'],(e['rescue']+e['damage'])/2,abs_tol=1e-12)
    assert rec['conditions']['zero']['effects']['rescue']==0
    assert rec['conditions']['zero']['effects']['damage']==0
    for seed,plan in rec['matching'].items():
        if 'selected_indices' in plan['C'] or 'selected_indices' in plan['K']:
            assert plan['C'].get('selected_indices')==plan['K'].get('selected_indices')
        if all(x['matched'] for x in plan.values()):
            good+=1
            for label,info in plan.items():
                assert not mask.intersection(info['selected_indices'])
                assert info['selected_count']==len(mask)==len(info['selected_indices'])
                assert info['actual_changed_count']==info['target_changed_count']
                assert .25<=info['scale']<=4 and info['updates']<=4
                assert info['relative_norm_error']<=.02
                diag=next(d for d in rec['conditions']['random_'+seed]['diagnostics'] if d['recipient_condition']==label)
                assert diag['changed_coordinate_counts']['product']==info['actual_changed_count']
                matched+=1;errors.append(info['relative_norm_error'])
        else:unmatched.append({'case_id':rec['case_id'],'seed':seed,'reasons':{k:v['reason'] for k,v in plan.items()}})
    expected+=30+2*good
    assert rec['fully_matched']==(good==8)
    if good==8:
        rand=statistics.mean(rec['conditions']['random_'+str(s)]['effects']['bidirectional_effect'] for s in range(8))
        assert math.isclose(rec['specificity'],rec['conditions']['target']['effects']['bidirectional_effect']-rand,abs_tol=1e-12)
    else:rand=None
    target=rec['conditions']['target']['effects']
    flat.append({'case_id':rec['case_id'],'cluster_id':rec['cluster_id'],**target,'mean_matched_random_bidirectional':rand,'specificity':rec['specificity'],'fully_matched':rec['fully_matched'],'matched_seed_pairs':good})
actual=json.loads((out/'forward_progress.json').read_text())['forward_calls']
assert actual==expected==report['real_model_forward_calls']
assert not (out/'confirmation').exists() and not (out/'unrelated').exists()
for key in ['rescue','damage','specificity']:
    values=[x[key] for x in flat if x[key] is not None]
    assert math.isclose(statistics.mean(values),report['metrics'][key]['mean'],abs_tol=1e-12)
with (out/'development/per_case.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
verification={'status':'passed','n_cases':32,'all_entity_ids_match_frozen_data':True,'source_hashes_unchanged_since_launch':True,'full_forward_calls':actual,'matched_direction_seed_combinations':matched,'maximum_relative_norm_error':max(errors),'unmatched_seed_pairs':unmatched,'scores_effects_recomputed':True,'native_counts_verified_against_patch_diagnostics':True,'confirmation_forward_calls':0,'unrelated_forward_calls':0}
(out/'development/verification.json').write_text(json.dumps(verification,indent=2)+'\n')
print(json.dumps(verification,indent=2));print(json.dumps({k:report[k] for k in ['metrics','advance_gates','advance_passed','development_required_n_approx']},indent=2))
