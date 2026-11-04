"""Render nested-selection results only after independent verification passes."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'experiments/qwen25_halueval_nested_v1';OUT=RUN/'results'
def main():
 report=json.loads((OUT/'report.json').read_text());audit=json.loads((OUT/'independent_verification.json').read_text());selections=json.loads((OUT/'selections.json').read_text())
 assert audit['status']=='passed' and report['n_pairs']==audit['n_pairs']==10000
 models=report['models'];d=report['primary_delta'];passed=report['incremental_value_supported']
 text='''# 全28层嵌套选层：Qwen2.5-7B-Instruct / HaluEval QA

固定10,000对、20,000答案。外层5折、内层3折，按问题分组，seed1701。内层比较全部28层，按相对统一强基线的平均验证AUROC增量选层；1e-12内平局取较小层号。所有候选均不使用外层测试分数选层。
统一基线为答案长度、5个置信度摘要、全部28层abs_mass，共34个原始特征。每层候选再加入4个rho和np_self_loop，缺测指示及标准化只在相应训练分区拟合。逻辑回归C=0.5固定。

## 主结果

'''
 text+=f"外层各折所选层：{report['selected_layers']}。区制分类信号判据：{'通过' if report['regime_signal_supported'] else '未通过'}。嵌套选层后相对统一强基线的增量判据：{'通过' if passed else '未通过'}。\n\n"
 text+='| 模型 | pooled nested OOF AUROC | 95%区间 | bootstrap标准差 | 外层折AUROC均值±SD |\n|---|---:|---|---:|---|\n'
 labels={'baseline':'统一强基线（34维）','selected_augmented':'统一强基线+内层所选层区制','selected_regime':'内层所选层的区制单独分类','fixed_L20':'统一强基线+固定L20（次要对照）'}
 for name,label in labels.items():
  m=models[name];lo,hi=m['ci95'];text+=f"| {label} | {m['point']:.9f} | [{lo:.9f}, {hi:.9f}] | {m['bootstrap_std_ddof1']:.9f} | {m['fold_mean']:.9f} ± {m['fold_std_ddof1']:.9f} |\n"
 text+=f"\n主ΔAUROC={d['point']:.9f}，95%区间[{d['ci95'][0]:.9f}, {d['ci95'][1]:.9f}]，bootstrap标准差={d['bootstrap_std_ddof1']:.9f}。\n\n"
 text+='通过意味着本次嵌套内部验证支持相对冻结基线的增量，仍需新数据确认。\n\n' if passed else '当前未获得相对冻结强基线的正增量证据；不能通过外层结果再选另一层或调参来改写主结论。\n\n'
 text+='## 每折选择与外层表现\n\n| 外层折 | 内层所选层 | 内层平均ΔAUROC | 外层基线AUROC | 外层增强AUROC | 外层ΔAUROC |\n|---|---:|---:|---:|---:|---:|\n'
 for s in selections:
  c=next(x for x in s['selection_curve'] if x['layer']==s['selected_layer'])
  text+=f"| {s['fold']} | {s['selected_layer']} | {c['mean_inner_delta']:.9f} | {s['test_aurocs']['baseline']:.9f} | {s['test_aurocs']['selected_augmented']:.9f} | {s['test_delta']:.9f} |\n"
 text+='''
所有折均强制按内层规则选一个候选，即使内层最佳增量非正也不切换成别的策略。所选层频率不是“全模型最佳层”证明。fixed_L20只是预先规定的次要对照，不能因其成绩更好就替换主模型。
当前34维强基线与先前7维L20基线不同；主增量只能比较本次相同外层划分上的34维基线和增强模型。

## 完成与复核

全层采集已完成20,000次前向（4次含完整LM head的参考前向、19,996次仅骨干前向）。前20对工程检查通过；全部新L20统计与旧缓存核验通过。
89项CPU检查通过，包括FP32/BF16采集等价、外层测试标签与特征扰动不影响选层，以及加权AUC的独立验证。
独立复核重新聚合全部token统计、核对所有token文件SHA256、28层rho与转移、5个外层及15个内层组隔离、28候选选层规则、训练分区的填补/标准化、20个保存模型的外层预测，并使用sklearn独立复现2000次配对bootstrap区间。

原先的后台任务在采集完成后因外部项目目录消失，找不到qa_data.json，CPU分析未启动。原失败exit及worker.log已保留。已从官方仓库恢复SHA256完全一致的文件到本项目data/raw/halueval/qa_data.json，并在旧配置路径建立兼容链接。配置、原采集代码、分区、随机种子及已有特征未修改，GPU采集未重跑。
恢复文件SHA256：89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88。

## 解释边界

这是历史已使用HaluEval上的嵌套内部验证，不是全新封存测试。内层选择减少本流程中的选层偏差，不能消除历史研究者已看过该基准的影响。
95%区间按问题组重采样2000次，条件于保存的nested OOF预测，没有在每次bootstrap中重新训练和重新选层；折间SD是描述性结果，不是多随机种子不确定性。
任务是teacher-forced已标注答案级分类；不等于自然生成事实性、错误发生位置、在线阻止、机制解释或幻觉缓解。原因果实验失败门槛不因本结果变化。

## 产物

- [精确统计](results/report.json)
- [逐折选择和内层曲线](results/selections.json)
- [nested OOF预测](results/nested_oof.csv)
- [独立复核](results/independent_verification.json)
- [采集完成记录](results/COLLECTION_DONE.json)、[全层特征](results/features.csv)
- [工程检查](results/engineering.json)、[冻结协议](../../protocols/qwen25_halueval_nested_layers_v1.json)
- [最初运行日志](worker.log)、[最初失败退出码](exit_initial_analysis_failed.json)
- [CPU续跑日志](analysis_resume_v1.log)、[数据恢复记录](data_path_recovery.json)

未新增GPU实验、改变层集合或选择规则。后续如要做独立验证，应在冻结检测器后使用新基准或独立核验的生成答案。
'''
 (RUN/'RESULTS.md').write_text(text)
 print(json.dumps({'selected_layers':report['selected_layers'],'primary_delta':d,'incremental_value_supported':passed},indent=2))
if __name__=='__main__':main()
