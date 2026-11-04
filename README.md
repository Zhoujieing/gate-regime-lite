# gate-regime-lite

研究 Qwen3-8B、Qwen2.5-7B-Instruct 的 SwiGLU 符号区制与答案事实标签之间的关系。当前定位为内部测量与探索性关联分析；尚未证明幻觉因果机制、稳定吸引子或在线纠错能力。

后续[全28层嵌套选层](experiments/qwen25_halueval_nested_v1/RESULTS.md)已完成：外层5折、内层3折，五折均选择L5（第6层）；相对统一34维强基线，ΔAUROC=**0.000922660**，95%区间**[0.000569447,0.001265193]**，获得小幅正增量证据。这是历史HaluEval上的内部验证，仍需新数据检验，不确立因果机制或缓解能力。

2026-11-03 已完成 Qwen2.5-7B-Instruct / HaluEval QA 的固定L20答案级检测评估（10,000对）：区制AUROC **0.940096440**，但强基线加入区制的ΔAUROC **0.000075305**，95%区间跨0。支持本基准分类信号，不支持独特增量；不是独立封存测试或在线幻觉防止。详见[检测报告](experiments/qwen25_halueval_detection_v1/RESULTS.md)。

当前已冻结 L20/np 的受控事实选择主假设并构建配对数据，见 [分区实验协议](protocols/partition_causal_v1.md)。`s26_build_partition_data.py` 仅使用本地 tokenizer。分区修补接口已通过随机小模型的 CPU 工程验证，见 [第 3 项实现说明](protocols/partition_interfaces_v1.md)；v2 原生匹配算法保留原门槛，已通过 8 对真实 Qwen3-8B 工程检查，见 [v2 工程报告](experiments/partition_validation_v2/RESULTS.md)。v1 失败记录保留。32 对开发实验已完成，共 1,452 次前向；损伤和特异性未达到原推进门槛，确认集未运行，见 [开发报告](experiments/partition_development_v1/RESULTS.md)。

后续[离线诊断](experiments/partition_development_diagnosis_v1/RESULTS.md)及[96次路径校准phase A](experiments/partition_path_phase_a_v1/RESULTS.md)已完成。完整残差阳性/零剂量/结构性负对照精确通过，原MLP分支效应在FP32算术读出下仍弱；原主假设失败状态保持不变，位置扫描和确认未运行。

2026-11-02 修复版采用 measurement_v2。修复范围、验证结果和重采集边界见 [REPAIR_REPORT.md](REPAIR_REPORT.md)。旧脚本快照见 `repairs/pre_v2_sources/`，旧实验文件保留原位。历史说明和结果不等于当前有效证据。

## 数学对象

`g = gate_proj(h)`，`v = up_proj(h)`，`z = SiLU(g) * v`，`MLP(h) = down_proj(z)`。
四区制按 g/v 的符号划分；rho 是各区制的绝对激活质量占比，不是神经元数量比例。
负 gate 不等于零输出，坐标正负不等于事实正误。详见 [REGIME_DESIGN.md](REGIME_DESIGN.md)。

## 修复后的入口

| 入口 | 用途 | 默认输出根目录 |
|---|---|---|
| s11_streaming_detector.py | QA teacher-forcing token 检测 | experiments/streaming_qa_v2 |
| s12_factscore.py | 独立标注的传记配对；禁止自动把生成文本标为幻觉 | experiments/streaming_factscore_v2 |
| s13_mushroom.py | Mu-SHROOM，fast tokenizer offset mapping | experiments/streaming_mushroom_v2 |
| s14_halueval_subtask.py | dialogue/summarization teacher-forcing | experiments/streaming_halueval_v2 |
| s15_online_vs_offline.py | 标注答案与未核验生成答案的分布观测 | experiments/online_vs_offline_v2 |
| s16_transition_diagnostic.py | 基于缓存的转移计数与联合 KL | 输入 workdir/results/transition_v2 |
| s17/s17b/s17c | gate 偏置、投影缩放、真正的输入噪声 | experiments/intervention_*_v2 |
| s18_regime_monitor.py | 正确的区制迁移监测 | experiments/monitor_v2 |
| s19_regime_intervention.py | 无中止基线对比策略干预；不自动评估事实正确率 | experiments/intervention_generation_v2 |
| s20_interpretable.py / s24_integration.py | 统一采集和分组评估 | experiments/integration_v2 |
| s21_attention.py | 模型真实 eager attention | experiments/attention_v2 |
| s22_granger.py | 描述性时序比较；默认不做 Granger/因果检验 | experiments/temporal_v2 |
| s23_semantic_drift.py | 位置明确的隐藏状态轨迹 | experiments/semantic_v2 |
| s25_reanalyze_cache.py | CPU 审计旧 CSV；不修复旧激活测量 | experiments/cache_audit_v2_final |

新运行必须使用空目录，或与已有 manifest 身份完全一致的目录；不能覆盖／混入未版本化旧结果。
新 prompt 统一使用 system prompt、完整知识/上下文和 `enable_thinking=False`，因此与旧 question-only 或不同 chat template 的结果不是同一协议。

## 环境与 CPU 验证

使用现有 iti 环境，不安装新依赖：

```bash
cd /home/wyj/test/idea1/gate_regime_lite
CUDA_VISIBLE_DEVICES='' USE_TF=0 /home/wyj/miniconda3/envs/iti/bin/python tests/test_regimes.py
CUDA_VISIBLE_DEVICES='' USE_TF=0 /home/wyj/miniconda3/envs/iti/bin/python -m unittest discover -s tests -p 'test_repair_v2.py' -v
```

回归测试仅使用随机初始化的小模型和合成数据，不加载 Qwen3-8B，不构成科学复验。

## 后续采集命令（本次未执行）

```bash
python scripts/s24_integration.py --n-pairs 20 --gpu-id 2 --rounds 200
python scripts/s21_attention.py --n-pairs 20 --gpu-id 2
python scripts/s23_semantic_drift.py --n-pairs 20 --gpu-id 2
python scripts/s18_regime_monitor.py --n-pairs 20 --gpu-id 2
python scripts/s22_granger.py --n-pairs 20 --gpu-id 2
```

`--n-pairs 0` 才表示全量。默认小规模不代表允许自动推进到全量；先冻结科学协议并检查试运行。
`--max-new` 是答案采集上限；超长上下文明确失败，不静默截断 prompt。
`--layers` 统一控制分析层；采集 regime 时必须包含配置中的 monitor_layer（默认 20）。不支持隐式丢弃 batch 行，当前逐序列执行。

每个 pair 的两侧原子保存到 results/checkpoints；成功检查点自动复用，失败 pair 记录到 failures.json 并返回非零退出码。`--analyze-only` 禁止加载模型；缺少缓存时报告不完整。

`manifest.json` 保存参数、配置、数据哈希、源码哈希、包版本和本地模型身份；权重仅记录文件大小/mtime，不声称已完成全权重哈希。
`status.json` 记录当前项与心跳；进程退出前未完成会标为 incomplete，kill -9 后需结合心跳识别。`complete` 仅表示该工程运行完成。

## 位置、评估与标签边界

隐藏状态同时输出 post（答案处理后）、pre（预测前，含 prompt 末位置）、pre_no_boundary 和固定前 K 个答案状态。固定 K 子分析只保留两侧均有 K 个状态的 pair。最终 hidden state 已经过模型最终 RMSNorm，不能将 norm 直接称为计算功率或语义收敛。

所有分类组合使用相同完整 pair、相同分组 folds；imputer/scaler 在训练折内拟合；缺失指示器显式保留并单独报告覆盖率，防止默默排除短正确答案。生成 OOF 预测、配对增量 CI、等长子集和特征清单。

HaluEval 的 token 标签仅表示所属答案的标签，不是事实错误起点。Mu-SHROOM 使用独立字符标注。生成文本在独立核验前不赋事实标签。FActScore 入口要求 `--data`：每行必须有 pair_id、prompt、correct、hallucinated、label_source，且这两侧标签必须来自独立核验。

`s22 --onsets` 可接独立 JSONL 标注（pair_id、answer_type、onset_token、annotation_source）；onset_token 为从 0 开始的答案位置，null 表示经标注无错误。超出已采集范围的起点不计算提前量。该比较本身不证明因果。

旧 s00–s10 保留为历史分析工具。s03 拒绝向没有 v2 身份的旧激活 manifest 追加新采集；s00 的工程输出改写 results/engineering_v2，s02 的默认输出改为 experiments/baseline_v2。
