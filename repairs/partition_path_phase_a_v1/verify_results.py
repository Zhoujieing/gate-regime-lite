"""Independent CPU-only verification from stored native tensors, no inference."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/partition_path_phase_a_v1/results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):
    a=np.asarray(v,dtype=float);means=a[np.random.default_rng(1701).integers(0,len(a),(10000,len(a)))].mean(1)
    return {'n':len(a),'mean':float(a.mean()),'std_ddof1':float(a.std(ddof=1)),'ci_lo':float(np.percentile(means,2.5)),'ci_hi':float(np.percentile(means,97.5))}

def main():
    torch.set_num_threads(1)
    e=json.loads((ROOT/'protocols/partition_path_phase_a_v1.json').read_text());manifest=json.loads((OUT/'manifest.json').read_text())['identity']
    for name,digest in manifest['sources'].items():assert sha(ROOT/name)==digest,name
    assert sha(ROOT/'protocols/partition_path_phase_a_v1.json')==manifest['execution_sha256']
    rows={r['case_id']:r for r in [json.loads(s) for s in (ROOT/'data/partition_causal_v1/development.jsonl').read_text().splitlines()]}
    records=json.loads((OUT/'records.json').read_text());report=json.loads((OUT/'report.json').read_text())
    assert [r['case_id'] for r in records]==e['selected_case_ids']
    old={r['case_id']:r for r in json.loads((ROOT/'experiments/partition_development_v1/results/development/records.json').read_text())}
    assert len(records)==8 and sum(r['forward_calls'] for r in records)==report['full_forward_calls']==96
    assert json.loads((OUT.parent/'exit.json').read_text())['exit_code']==0
    assert json.loads((OUT/'DONE.json').read_text())['forward_calls']==96
    native_error=fp32_error=0.;audits=0;flat=[];precision={name:[] for name in ['rescue','damage','bidirectional_effect']}
    for rec in records:
        case=rec['case_id'];row=rows[case]
        path=OUT/rec['tensor_artifact'];assert sha(path)==rec['tensor_sha256']
        blob=torch.load(path,map_location='cpu',weights_only=True)
        assert blob['case_id']==case and len(blob['forwards'])==12
        assert blob['candidate_weight_rows_native'].dtype==torch.bfloat16
        for label in ['C','K']:
            assert blob['input_ids'][label][0].tolist()==row['conditions'][label]['input_ids']
        recalculated={}
        for op,value in blob['forwards'].items():
            assert value['native_logits'].dtype==value['final_norm_hidden'].dtype==torch.bfloat16
            logits=value['native_logits'][0,0].float();h=value['final_norm_hidden'].float()
            fp32=F.linear(h,blob['candidate_weight_rows_native'].float())
            error=float((fp32-value['fp32_candidate_logits']).abs().max());fp32_error=max(fp32_error,error)
            assert error<=e['FP32_CPU_audit_absolute_tolerance'],(case,op,error)
            margin=float(logits[row['gold_token_id']]-logits[row['foil_token_id']])
            recalculated[op]={'native':margin,'fp32_head':float(value['fp32_candidate_logits'][0,0]-value['fp32_candidate_logits'][0,1])}
            if op.startswith('baseline_'):
                assert margin==old[case]['conditions']['target']['scores'][op[-1]]
                assert margin==rec['baseline'][op[-1]]['native']
            audits+=1
        for name,value in rec['conditions'].items():
            for recipient,donor,direction in [('K','C','C_to_K'),('C','K','K_to_C')]:
                op=name+'_'+direction
                assert recalculated[op]['native']==value['patched'][direction]['native']
                assert recalculated[op]['fp32_head']==value['patched'][direction]['fp32_head']
                if name!='whole_mlp':
                    expected='baseline_'+(donor if name in ['final_residual','sequence_residual'] else recipient)
                    error=float((blob['forwards'][op]['native_logits'].float()-blob['forwards'][expected]['native_logits'].float()).abs().max())
                    assert error==0;native_error=max(native_error,error)
                    assert torch.equal(blob['forwards'][op]['final_norm_hidden'],blob['forwards'][expected]['final_norm_hidden'])
                else:assert recalculated[op]['native']==old[case]['conditions']['whole_L20']['scores'][direction]
            for readout in ['native','fp32_head']:
                c=recalculated['baseline_C'][readout];k=recalculated['baseline_K'][readout]
                rescue=recalculated[name+'_C_to_K'][readout]-k;damage=c-recalculated[name+'_K_to_C'][readout]
                effects={'rescue':rescue,'damage':damage,'bidirectional_effect':(rescue+damage)/2}
                assert effects=={key:value['effects'][readout][key] for key in effects}
                flat.append({'case_id':case,'condition':name,'readout':readout,'baseline_gap':c-k,**effects})
            if name=='whole_mlp':
                for metric in precision:precision[metric].append(value['effects']['fp32_head'][metric]-value['effects']['native'][metric])
    for condition in report['conditions']:
        for readout in ['native','fp32_head']:
            for metric in ['rescue','damage','bidirectional_effect']:
                expected=stats([r[metric] for r in flat if r['condition']==condition and r['readout']==readout])
                actual=report['conditions'][condition][readout][metric]
                for key in expected:assert abs(expected[key]-actual[key])<1e-10,(condition,readout,metric,key)
    with (OUT/'per_case.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    result={'status':'passed','n_cases':8,'full_forward_calls':96,'native_full_vocabulary_path_control_max_error':native_error,
        'original_development_baseline_and_MLP_scores_exact':True,'CPU_FP32_logit_audit_max_error':fp32_error,'FP32_audit_tolerance':e['FP32_CPU_audit_absolute_tolerance'],
        'readouts_audited_from_native_tensors':audits,'source_hashes_unchanged_since_launch':True,
        'whole_MLP_precision_difference':{key:stats(v) for key,v in precision.items()},
        'phase_B_forward_calls':0,'phase_C_forward_calls':0,'confirmation_forward_calls':0,
        'verification_source_sha256':sha(Path(__file__))}
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    for name in report['conditions']:
        print(name,{key:report['conditions'][name][key]['bidirectional_effect'] for key in ['native','fp32_head']})

if __name__=='__main__':main()
