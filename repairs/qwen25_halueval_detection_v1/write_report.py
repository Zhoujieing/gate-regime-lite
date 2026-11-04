"""Render a final report only after the fixed full-stage audits succeed."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    root=ROOT/'experiments/qwen25_halueval_detection_v1';out=root/'full/results'
    v=json.loads((out/'independent_verification.json').read_text());stats=json.loads((out/'independent_statistics.json').read_text())
    assert v['status']==stats['status']=='passed' and v['n_pairs']==10000
    stages={stage:json.loads((root/stage/'exit.json').read_text()) for stage in ['smoke','pilot','full']}
    assert all(s['exit_code']==0 for s in stages.values())
    weights=json.loads((root/'model_weight_sha256.json').read_text())
    assert weights['fresh_full_rehash'] and len(weights['sha256'])==4
    for stage in stages:
        manifest=json.loads((root/stage/'results/manifest.json').read_text())['identity']
        assert manifest['model']==weights['model_identity']
        assert manifest['sources']==json.loads((out/'manifest.json').read_text())['identity']['sources']
    frame=pd.read_csv(out/'features.csv');missing=pd.read_csv(out/'evaluation/missingness.csv')
    pivot=frame.pivot(index='pair_id',columns='answer_type',values='n_tokens')
    length_diagnostics={'exact_length_pairs':int((pivot.correct==pivot.halluc).sum()),
        'near_length_pairs_abs_diff_le1':int((pivot.correct-pivot.halluc).abs().le(1).sum()),
        'mean_correct_length':float(pivot.correct.mean()),'mean_hallucinated_length':float(pivot.halluc.mean()),
        'correct_shorter_than_hallucinated_pairs':int((pivot.correct<pivot.halluc).sum())}
    exact=pd.read_csv(out/'evaluation/length_exact/metrics.csv').set_index('model')
    exact_delta=pd.read_csv(out/'evaluation/length_exact/deltas.csv').iloc[0]
    exact_summary={'n_pairs':int(exact.loc['regime','n_pairs']),'regime_auroc':float(exact.loc['regime','auroc']),'regime_ci95':[float(exact.loc['regime','ci_lo']),float(exact.loc['regime','ci_hi'])],'baseline_auroc':float(exact.loc['baseline','auroc']),'delta':float(exact_delta.delta),'delta_ci95':[float(exact_delta.ci_lo),float(exact_delta.ci_hi)],'scope':'automatic_development_length_matched_subset_not_independent_confirmation'}
    nan_diag={'np_self_loop_missing_counts':{row.answer_type:int(row.missing) for _,row in missing[missing.feature=='np_self_loop'].iterrows()},
        'np_self_loop_observedness_raw_auroc':float(roc_auc_score(frame.answer_type.eq('halluc'),frame.np_self_loop.notna().astype(int))),
        'interpretation':'descriptive posthoc diagnostic; missingness and answer length can predict benchmark labels; not a selected detector'}
    signal=v['regime_signal_ci_lower_gt_random'];increment=v['incremental_ci_lower_gt_zero']
    result={'status':'complete','fixed_full_n_pairs':10000,'n_sequences':20000,'layer':20,'seed':1701,
        'stages':stages,'real_forward_calls_by_stage':{'smoke':40,'pilot':2000,'full':20000},'real_forward_calls_total':22040,
        'regime_classification_signal_supported_on_benchmark':signal,'incremental_value_over_frozen_baseline_supported':increment,
        'detection_innovation_confirmed_independently':False,'locked_independent_test':False,'causal_explanation_established':False,'hallucination_mitigation_established':False,
        'regime':stats['models']['regime'],'baseline':stats['models']['baseline'],'baseline_plus_regime':stats['models']['baseline+regime'],
        'primary_delta':stats['baseline_plus_regime_delta'],'length_diagnostics':length_diagnostics,'length_exact_secondary':exact_summary,'missingness_diagnostics':nan_diag,
        'full_weight_sha256_recorded':True,'protocol_unchanged':True,'scope':'offline teacher-forced answer-level HaluEval labels; grouped OOF; same model and benchmark only'}
    (root/'final_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    text='''# Qwen2.5-7B-Instruct / HaluEval QA：冻结检测实验结果

使用本地Qwen2.5-7B-Instruct、现有iti环境、GPU2、BF16、SDPA。输入Knowledge+Question，分别teacher-force官方正确/幻觉答案。
固定零基L20，四区制占比和np_self_loop；逻辑回归C=0.5、balanced；训练折内中位数填补/缺测指示和标准化。
同一问题两个答案始终同折，五折StratifiedGroupKFold，seed1701；主报告固定10,000对/20,000个答案，未择层、择种子或按结果换样本。

## 结论

'''
    text+=f"区制特征的AUROC区间下界>0.5：**{'通过' if signal else '未通过'}**。强基线加入区制后的ΔAUROC区间下界>0：**{'通过' if increment else '未通过'}**。\n\n"
    if signal and not increment:
        text+='支持“这些内部特征可以在本基准上区分两类给定答案”；没有证据支持“所提特征在长度、置信度与激活质量之上提供独特增量”。不能将分类信号等同于检测创新性成立。\n\n'
    elif signal and increment:
        text+='本次分组交叉验证支持分类信号与相对冻结基线的增量，仍需独立数据/封存测试验证，不能直接称为已泛化的检测创新。\n\n'
    else:text+='本次固定协议未满足预设的区制分类信号判据，不改层、种子或阈值以追求通过。\n\n'
    text+='''## 固定全量主结果

| 模型 | pooled OOF AUROC | 95%配对组bootstrap区间 | bootstrap AUROC标准差 | 5折AUROC均值±SD | 同问题成对排序一致率 |
|---|---:|---|---:|---|---:|
'''
    labels={'length':'仅答案长度','regime':'区制特征','activation':'激活质量','logit':'置信度特征','baseline':'长度+置信度+激活质量','baseline+regime':'强基线+区制'}
    for key,label in labels.items():
        m=stats['models'][key];lo,hi=m['bootstrap_ci95']
        text+=f"| {label} | {m['pooled_oof_auroc']:.9f} | [{lo:.9f}, {hi:.9f}] | {m['bootstrap_auroc_std_ddof1']:.9f} | {m['fold_auroc_mean']:.9f} ± {m['fold_auroc_std_ddof1']:.9f} | {m['within_pair_concordance']:.9f} |\n"
    d=stats['baseline_plus_regime_delta'];lo,hi=d['ci95']
    text+=f"\n主增量ΔAUROC={d['point']:.9f}，95%区间[{lo:.9f}, {hi:.9f}]，bootstrap标准差={d['bootstrap_std_ddof1']:.9f}。\n"
    text+='''
区间按问题组重采样2000次，固定OOF预测，不包含重新训练或超参选择的不确定性。折间SD是描述性统计，不是多随机种子不确定性。排序一致率按同一问题中幻觉答案预测分数是否更高计算，平局计0.5。
full与baseline+regime是相同特征集合，不能当两份独立证据。0.20是转移监测内部阈值，不是经验证的幻觉告警工作点；本实验没有用测试结果校准告警阈值。

## 工程与来源检查

三阶段分别20对/40前向、1000对/2000前向、10000对/20000前向，共22040次真实模型前向。阶段相互独立重采集，样本重叠，不是三个独立验证队列。
全量在查看试验指标前已确定；阶段推进仅依据工程完成/无失败/无截断/身份一致，不依据分类分数选择样本量。
全部退出0，失败0、答案截断0，五折配对无泄漏。没有静默跳过样本，所有预定问题均纳入。
独立重算全部AUROC和主ΔAUROC；另用按配对频数加权的Mann-Whitney算法独立复现2000次bootstrap区间，与原sklearn展开抽样结果一致。
原数据SHA256与冻结值一致：89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88。模型四权重分片本轮重新完整SHA256，元数据在哈希前后及各阶段一致。

## 长度与缺测诊断

'''
    text+=f"正确答案平均token数={length_diagnostics['mean_correct_length']:.6f}，幻觉答案={length_diagnostics['mean_hallucinated_length']:.6f}；正确更短的配对={length_diagnostics['correct_shorter_than_hallucinated_pairs']}/10000。等长配对={length_diagnostics['exact_length_pairs']}，长度差≤1的配对={length_diagnostics['near_length_pairs_abs_diff_le1']}。\n\n"
    text+=f"np_self_loop缺测：{nan_diag['np_self_loop_missing_counts']}。仅“该量是否可观测”的原始AUROC={nan_diag['np_self_loop_observedness_raw_auroc']:.9f}，提示缺测模式本身携带分类信息。缺测在训练折内填补并显式指示，不伪造为0。\n\n"
    text+=f"等长子集n={exact_summary['n_pairs']}：区制AUROC={exact_summary['regime_auroc']:.9f}，95%区间{exact_summary['regime_ci95']}；强基线AUROC={exact_summary['baseline_auroc']:.9f}；加入区制的ΔAUROC={exact_summary['delta']:.9f}，95%区间{exact_summary['delta_ci95']}。该子集支持有限的长度匹配分类信号，但没有支持强基线之上的增量。\n\n"
    text+='''这些是描述性诊断，不能据此声称已确定性能的因果来源。主分类器包含缺测指示，AUROC并不自动证明区制内容在理解事实错误。等长子集自动评估见full/results/evaluation/length_exact/，它是开发诊断，不是独立确认。

## 可声称与不可声称

结果限于HaluEval已有答案标签的离线答案级识别。没有把答案标签当token错误位置，没有验证自由生成事实性、实时告警工作点、在线预防或干预缓解。
这些HaluEval样本在项目其他历史实验中可能已被使用；本次OOF训练/测试按问题隔离，但不声称是从未查看的独立测试集。
原分区因果实验的失败门槛没有改变，本轮分类结果不能覆盖原损伤/特异性失败。即使预测能力成立，也不独立建立机制解释。

## 文件

- [精确摘要](final_summary.json)
- [全量原生评估](full/results/evaluation/REPORT.md)、[metrics.csv](full/results/evaluation/metrics.csv)、[deltas.csv](full/results/evaluation/deltas.csv)
- [独立工程复核](full/results/independent_verification.json)、[独立统计复核](full/results/independent_statistics.json)
- [逐答案OOF](full/results/evaluation/oof_predictions.csv)、[特征](full/results/features.csv)、[缺测](full/results/evaluation/missingness.csv)
- [全量日志](full/worker.log)、[状态](full/results/status.json)、[退出码](full/exit.json)
- [完整模型权重SHA256](model_weight_sha256.json)
- [冻结检测协议](../../protocols/qwen25_halueval_detection_v1.json)、[执行计划](execution_plan.json)

未进行新的层/种子搜索、分类器调参或检测阈值选择。下一步若要验证独立检测价值，应冻结检测器并使用独立事实标注的自然生成答案或新基准，不通过当前数据反复调参来改写结果。
'''
    (root/'RESULTS.md').write_text(text)
    print(json.dumps({'signal':signal,'incremental':increment,'regime_auc':result['regime']['pooled_oof_auroc'],'baseline_auc':result['baseline']['pooled_oof_auroc'],'combined_auc':result['baseline_plus_regime']['pooled_oof_auroc'],'delta':d},indent=2))

if __name__=='__main__':main()
