# 下一步（修复后）

执行顺序以 [INTERPRETABLE_PLAN.md](INTERPRETABLE_PLAN.md) 为准，工程验证以 [REPAIR_REPORT.md](REPAIR_REPORT.md) 为准。

先检查 v2 CPU 回归测试和缓存审计，再人工审阅小规模 Qwen3-8B 采集协议；本次修复不启动该采集。

需要重采集：实际 attention、排除 prompt 边界的语义轨迹、实际生效的内部干预、正确对齐的自由生成监测。旧 CSV 的重分析不能补回这些缺失测量。

暂缓跨模型扩展、全量 attention/Granger、多模态特征堆叠与机制报告生成。先证明信号超出长度/边界/文本来源，再开展定向因果实验。

旧计划快照保存在 repairs/pre_v2_sources/FUTURE_PLAN.md.legacy，不再把其预期结果视作已验证结论。
