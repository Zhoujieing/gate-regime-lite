"""Outcome-preserving offline diagnosis; reads development only, no inference."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/partition_development_diagnosis_v1'
SOURCE=ROOT/'experiments/partition_development_v1/results'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(values):
    x=np.asarray(values,dtype=float)
    if not len(x):return {'n':0,'mean':None,'sd':None,'ci95':None}
    means=x[np.random.default_rng(1701).integers(0,len(x),(10000,len(x)))].mean(1)
    return {'n':len(x),'mean':float(x.mean()),'sd':float(x.std(ddof=1)) if len(x)>1 else None,
        'ci95':np.percentile(means,[2.5,97.5]).tolist(),'min':float(x.min()),'max':float(x.max()),
        'positive':int((x>0).sum()),'zero':int((x==0).sum()),'negative':int((x<0).sum())}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'data/partition_causal_v1/development.jsonl',SOURCE/'development/records.json',SOURCE/'development/report.json',SOURCE/'manifest.json']
    manifest=json.loads(paths[-1].read_text())['identity']
    for name,digest in manifest['sources'].items():assert sha(ROOT/name)==digest,name
    rows=[json.loads(line) for line in paths[0].read_text().splitlines()]
    records=json.loads(paths[1].read_text());published=json.loads(paths[2].read_text())
    assert len(rows)==len(records)==32
    metadata={r['case_id']:r for r in rows};flat=[];conditions={};all_scores=[];observed_forwards=0
    for rec in records:
        row=metadata[rec['case_id']];target=rec['conditions']['target'];base=target['scores'];gap=base['C']-base['K']
        assert gap>0 and rec['cluster_id']==row['cluster_id']
        flat.append({'case_id':rec['case_id'],'template_id':row['template_id'],'target_fact_position':row['target_fact_position'],
            'gold_city':row['gold_city'],'foil_city':row['foil_city'],'neutral_city':row['neutral_city'],
            'C_margin':base['C'],'K_margin':base['K'],'context_gap':gap,
            'whole_L20_rescue':rec['conditions']['whole_L20']['effects']['rescue'],
            'whole_L20_damage':rec['conditions']['whole_L20']['effects']['damage'],
            'whole_L20_bidirectional':rec['conditions']['whole_L20']['effects']['bidirectional_effect'],
            'np_rescue':target['effects']['rescue'],'np_damage':target['effects']['damage'],
            'np_bidirectional':target['effects']['bidirectional_effect'],'specificity':rec['specificity'],
            'whole_L20_over_context_gap':rec['conditions']['whole_L20']['effects']['bidirectional_effect']/gap,
            'fully_matched':rec['fully_matched']})
        assert rec['mask_reference_checksum']==target['diagnostics'][0]['mask_reference_checksum']
        observed_forwards+=2+2*len(rec['conditions'])
        for name,value in rec['conditions'].items():
            scores=value['scores'];effect=value['effects'];all_scores.extend(scores.values())
            assert scores['C']==base['C'] and scores['K']==base['K']
            assert effect['rescue']==scores['C_to_K']-base['K']
            assert effect['damage']==base['C']-scores['K_to_C']
            assert effect['bidirectional_effect']==(effect['rescue']+effect['damage'])/2
            for d in value['diagnostics']:
                assert d['forward_calls']==1
                assert d['site']['position']==row['conditions']['K']['other_position' if name=='other_position' else 'patch_position']
                assert d['site']['layer']==(int(name.split('L')[1]) if name.startswith('whole_L') else 20)
            entry=conditions.setdefault(name,{'rescue':[],'damage':[],'bidirectional':[],'changed_fraction':[],'pair_correct_after_patch':0,'patch_directions':0})
            for key in ['rescue','damage']:entry[key].append(effect[key])
            entry['bidirectional'].append(effect['bidirectional_effect'])
            entry['pair_correct_after_patch']+=sum(scores[key]>0 for key in ['C_to_K','K_to_C'])
            entry['patch_directions']+=2
            if name not in ['gate_only','up_only']:
                entry['changed_fraction'].append(statistics.mean(d['changed_coordinate_counts']['product']/d['mask_count'] for d in value['diagnostics']))
    assert observed_forwards==1452==published['real_model_forward_calls']
    for name,value in conditions.items():
        for key in ['rescue','damage','bidirectional','changed_fraction']:value[key]=summary(value[key])
    groups={}
    # These are descriptive strata. Template is confounded with the city-offset block.
    for field in ['template_id','target_fact_position','gold_city']:
        groups[field]={}
        for label in sorted({r[field] for r in flat}):
            group=[r for r in flat if r[field]==label]
            groups[field][label]={key:summary([r[key] for r in group if r[key] is not None])
                for key in ['context_gap','whole_L20_bidirectional','np_rescue','np_damage','specificity']}
    matched=[r for r in flat if r['fully_matched']]
    all_np=[r['np_bidirectional'] for r in flat]
    direction_consistency={'np_rescue_and_damage_both_positive':sum(r['np_rescue']>0 and r['np_damage']>0 for r in flat),
        'whole_L20_rescue_and_damage_both_positive':sum(r['whole_L20_rescue']>0 and r['whole_L20_damage']>0 for r in flat)}
    loo={key:{'minimum_mean':min(statistics.mean(r[key] for j,r in enumerate(group) if j!=i) for i in range(len(group))),
        'maximum_mean':max(statistics.mean(r[key] for j,r in enumerate(group) if j!=i) for i in range(len(group)))}
        for key,group in [('np_damage',flat),('specificity',matched)]}
    pair_accuracy={label:{'correct':sum(r[label+'_margin']>0 for r in flat),'n':32,'ties':sum(r[label+'_margin']==0 for r in flat)} for label in ['C','K']}
    sources=['src/grm/partition_patch.py','src/grm/partition_experiment.py','src/grm/partition_data.py','src/grm/model_io.py']
    import importlib.util
    package=Path(importlib.util.find_spec('transformers').origin).parent
    qwen=package/'models/qwen3/modeling_qwen3.py'
    result={'scope':'posthoc_development_diagnosis_not_confirmation','real_model_forward_calls':0,'GPU_forward_calls':0,
        'development_cases':32,'scoring_formula_recomputed':True,'intervention_sites_verified':True,
        'original_forward_budget_reconciled':observed_forwards,'baseline_two_candidate_accuracy':pair_accuracy,
        'baseline_margin':{label:summary([r[label+'_margin'] for r in flat]) for label in ['C','K']},
        'all_recorded_scores':{'n':len(all_scores),'all_on_1_over_16_grid':all(abs(s*16-round(s*16))<1e-12 for s in all_scores),
            'all_on_1_over_32_grid':all(abs(s*32-round(s*32))<1e-12 for s in all_scores),
            'entry_count_includes_repeated_baselines':True,
            'minimum_distinct_score_spacing':min(np.diff(sorted(set(all_scores))))},
        'conditions':conditions,'groups_descriptive_only':groups,'direction_consistency':direction_consistency,
        'sum_partition_effects_minus_whole_L20':summary([sum(rec['conditions'][key]['effects']['bidirectional_effect'] for key in ['target','pp','pn','nn'])-rec['conditions']['whole_L20']['effects']['bidirectional_effect'] for rec in records]),
        'leave_one_entity_out_mean_ranges':loo,'matched_subset':{
            'np_bidirectional_all':summary(all_np),'np_bidirectional_fully_matched':summary([r['np_bidirectional'] for r in matched]),
            'specificity':summary([r['specificity'] for r in matched])},
        'whole_L20_over_context_gap_per_entity':summary([r['whole_L20_over_context_gap'] for r in flat]),
        'baseline_and_precision_interpretation':{
            'binary_pair_accuracy_has_ceiling':True,'logit_margin_has_no_probability_ceiling':True,
            'natural_answer_correctness_observed':False,'individual_logits_or_hidden_tensors_saved':False,
            'full_precision_counterfactual_effect_identifiable_from_cache':False},
        'provenance':{str(p.relative_to(ROOT)):sha(p) for p in paths+[ROOT/s for s in sources]},
        'installed_qwen_source':{'path':str(qwen),'sha256':sha(qwen)},
        'analysis_source_sha256':sha(Path(__file__))}
    # A concrete pilot selection based only on existing metadata, not effect size.
    selected=[]
    for template in sorted({r['template_id'] for r in rows}):
        for pos in ['first','last']:
            selected.append(min((r for r in rows if r['template_id']==template and r['target_fact_position']==pos),key=lambda r:r['case_id'])['case_id'])
    assert len(selected)==len(set(selected))==8
    result['proposed_pilot_ids_not_executed']=selected
    (OUT/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (OUT/'per_case.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    print(json.dumps({k:result[k] for k in ['baseline_two_candidate_accuracy','baseline_margin','direction_consistency','all_recorded_scores','leave_one_entity_out_mean_ranges','whole_L20_over_context_gap_per_entity','proposed_pilot_ids_not_executed']},indent=2))

if __name__=='__main__':main()
