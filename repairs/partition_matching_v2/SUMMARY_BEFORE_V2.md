# 当前阶段结果：真实模型工程试运行已停止

Qwen3-8B 已在 GPU 2（A800 80GB）上运行。计划 8 对工程检查，在第 4 对匹配门槛处停止，共执行 16 次基线/零剂量完整前向。任务退出码 2，显存已释放，未放宽门槛或重采样对照。

- 已完成的 4 对：零剂量 logits 最大误差 0；分区 float32 重构符合冻结组合容差。
- 失败样本 engineering-003：目标实际变化坐标 4,552，种子 2/4/6/7 的随机对照仅变化 4,357–4,372；输出范数误差符合 2% 要求，但非零变化计数不一致。
- 原因：约 0.47–0.49 的缩放使部分小变化在 bf16 舍入后归零，当前统一标量缩放构造没有同时满足全部对照要求。
- 尚无非零分区修补的完整前向；开发集/确认集前向均为 0。当前不能支持或否定 L20/np 的因果创新点。

CPU 验证：66 项 unittest 和 5 项核心测试通过，总计 71 项。CPU 正确性不能替代真实模型匹配可行性。冻结数据和主协议保持原哈希。

完整结果：[真实模型报告](experiments/partition_validation_v1/RESULTS.md)。精确诊断：[partial_report.json](experiments/partition_validation_v1/results/engineering/partial_report.json)。执行补充：[partition_execution_v1.json](protocols/partition_execution_v1.json)。

后续应先设计原生精度下同时满足非零变化数和输出范数的新匹配算法，以新执行版本重新冻结和检查；保留 v1 失败结果，不删除计数条件或放宽阈值。该新版本尚未启动。

此前的 CPU 修复及旧缓存审计总结保存在 repairs/partition_interfaces_v1/SUMMARY_BEFORE_REAL_MODEL.md；旧缓存数字依然不构成机制确认。
