> 第 3 项进度：分区修补接口已通过 CPU 工程验证，见 [实现说明](protocols/partition_interfaces_v1.md)。新增接口测试 24 项；当前全部工程回归共 63 项通过。未运行冻结数据或真实模型。以下旧缓存审计的科学边界不变。

# 阶段性总结（v2 修复后）

**当前完成的是测量/评估代码修复与 CPU 工程验证，不是幻觉机制的科学确认。Qwen3-8B 新采集和 GPU 实验未执行。**

原 SUMMARY_REPORT.md 中的 0.924、不可干预、低功耗、聚焦、语义停滞等强解释已撤回；原文保存在 repairs/pre_v2_sources/SUMMARY_REPORT.md.legacy。

## 已通过的工程验证

- 原有区制核心测试 5 项；新增回归测试 24 项，包括随机小型 Qwen3 的真实 attention、实际干预路径、bf16、token 对齐、配对分组、完整流程与缓存复用。
- 54 个 Python 文件语法检查、17 个入口 --help 检查通过。
- 输入 CSV 哈希未变，旧结果保留。

## 旧缓存审计（不是 v2 激活复验）

相同 10,000 对、20,000 条答案，5 折 StratifiedGroupKFold；训练折内填补和标准化，缺失指示器显式保留；200 次按 pair bootstrap。旧 attention 列排除。

| 模型 | OOF AUROC | 95% CI |
|---|---:|---|
| length | 0.958332 | [0.955825, 0.961066] |
| semantic | 0.940434 | [0.937212, 0.943818] |
| regime | 0.813444 | [0.808352, 0.818515] |
| baseline | 0.959392 | [0.957105, 0.961944] |
| regime+semantic | 0.956604 | [0.953956, 0.959318] |
| length+semantic | 0.972942 | [0.970721, 0.975101] |
| full | 0.976425 | [0.974160, 0.978572] |

这里 baseline 仅包含缓存实际可用的 length+abs_mass，没有 logit。完整特征集合见 analysis.json；不能称为已超越 length+logit+abs_mass 强基线。
缺失指示器可能携带长度信息，旧 semantic 切片仍含 prompt 边界。OOF 增量可以描述该缓存上的条件关联，不能确立语义机制。

长度完全匹配的 198 对中，186 对具备两侧有效 semantic 指标：

| 原始分数 | AUROC | 95% CI |
|---|---:|---|
| norm_trend | 0.562363 | [0.538438, 0.590839] |
| cosine_sim_mean | 0.555108 | [0.533366, 0.580897] |

短答案和缺失值必须显式报告，不能把总体高 AUC 直接解释为长度独立的机制。该子集也不证明信号严格等于零。

预警缓存仅 19,388 条保存了完整轨迹，612 条轨迹不完整而被排除。修正监测的结果不能据此外推为完整 20,000 条的新版性能。

## 证据文件

- [缓存审计报告](experiments/cache_audit_v2_final/results/evaluation/REPORT.md)
- [原始分数与等长子集](experiments/cache_audit_v2_final/results/evaluation/raw_scores.csv)
- [OOF 预测](experiments/cache_audit_v2_final/results/evaluation/oof_predictions.csv)
- [缺失覆盖率](experiments/cache_audit_v2_final/results/evaluation/missingness.csv)
- [修复说明](REPAIR_REPORT.md)
- [后续可解释性验证计划](INTERPRETABLE_PLAN.md)

下一步先审阅冻结的小规模 v2 采集协议，再重新测量真实 attention、无边界语义轨迹、实际干预和自由生成事实性。
