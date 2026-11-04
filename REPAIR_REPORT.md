# 修复报告 — 2026-11-02

## 范围与完成状态

已修复本次审计发现的测量、时序、干预、评估、标签和结果溯源问题。原脚本和主要说明文档保存在 repairs/pre_v2_sources/*.legacy；原模型、环境、数据与实验 CSV 未被覆盖。新入口使用独立 v2 输出目录。

完成：CPU 单测、随机小模型完整流程与断点复用、入口验证、旧缓存的分组重分析。
未执行：Qwen3-8B 重采集、GPU 实验、自由生成事实正确率评价、独立确认或跨模型实验。工程完成不等于科学假设成立。

## 修复映射

| 问题 | 当前实现 | 验证/边界 |
|---|---|---|
| 重算 gate/up 绕过干预 | hooks.py 捕获真实投影输出及 down_proj 实际输入 | gate 调用一次；实际乘积可重建输出；bf16 完备性通过 |
| 将负 gate 称为关闭/低功耗 | regimes.py 与 REGIME_DESIGN.md 使用代数定义 | 不把坐标符号当固定语义 |
| 自循环公式错误 | transitions.py 统一相邻计数 | 孤立 np、连续 np、缺测、短序列测试 |
| 无转移误记为零 | NaN/null 与 departures/support 分开记录 | 没有支持量时不估计条件概率 |
| 未来窗口回填 | 仅用当前/过去完整窗口，不回填 | 前缀不受未来变化影响 |
| 零差异被 argmax 记成起点 0 | first_divergence 返回 None | 零差异/缺测测试通过 |
| 自定义无 mask attention | 使用模型实际 eager attentions | 包含真实归一化、RoPE 和 causal mask；float32 熵 |
| prompt 模板不一致 | 全部新采集调用 build_chat_prefix | system prompt、完整上下文、thinking=False |
| prompt/答案边界与长度斜率混淆 | post/pre/pre_no_boundary/固定 K 分开保存 | 固定 K 只用双方均有 K 状态的 pair；最终 RMSNorm 边界显式说明 |
| 每层重复切片 | 按明确绝对位置一次选择 | 随机 Qwen3 的逐层特征非空且数值有限 |
| 假输入噪声 | forward_pre_hook 返回真正修改的输入 | 非零改变计算，零噪声严格恒等 |
| 输出 bias 被误叫 gate bias | s17 明确作用于 gate_proj；output_bias 单列为不同工具 | 不再用同层上游未变证明鲁棒 |
| 生成取第一个状态、mask 长度不匹配 | 每次真实 forward 捕获最后已处理位置，ids/mask 同长 | 每个已生成 token 恰好被观察一次，包括 token 上限位置 |
| baseline 也被中止 | baseline 明确 intervene_halt=False | 固定上限控制测试通过；默认 greedy，采样显式记录 |
| ordinary CV 泄漏 pair | 相同 StratifiedGroupKFold splits | 强制检查训练/测试组无重叠，保存 fold 与 OOF |
| 组合特征不公平 | 完整集合并集，同样本同 folds | 保存特征清单、样本数、缺失率、配对 CI |
| 缺失短正确答案被静默删去 | 完整 pair 主分析；训练折内填补和缺失指示 | 另报缺失覆盖率与按 pair 完整的原始分数；缺失自身可能携带长度，不作机制解释 |
| 缺少强基线 | 新采集输出 length、完整 token uncertainty、abs_mass | 旧缓存无 logit，审计 baseline 明确只有 length+abs_mass |
| FActScore 假标签 | 必须提供独立核验 paired JSONL 与 label_source | 未核验生成不自动标成幻觉 |
| Mu-SHROOM 字符错位 | fast tokenizer offset_mapping；实际字符 OOF 映射 | Unicode/跨度/覆盖率测试；不再把序列平均称字符评价 |
| 声称已做 Granger | 默认只做描述性比较；lag 工具修复但不自动调用 | 无独立事实错误时序不做因果检验；独立 onsets 必须有 annotation_source |
| KL 出现负值 | 对池化联合转移计数归一化后计算 KL | 非负测试；无数据为 NaN，不能假造分布 |
| 实验不可续跑/失败不透明 | pair 原子 checkpoint、manifest 身份锁、failures/status | 源码/参数/数据身份漂移拒绝复用，单侧失败不保存半对 |
| 旧结果混入新采集 | 新 v2 默认目录；非空无身份目录拒绝写入 | s03 额外拒绝向旧激活 manifest 追加新采集 |
| 文档数字与代码不一致 | 从 metrics/OOF 生成报告，替换 SUMMARY_REPORT | 历史记录顶部标注失效边界；未复验不引用旧强结论 |

## 已完成验证

- tests/test_regimes.py：5 项通过。
- tests/test_repair_v2.py：24 项通过。
- 54 个 Python 文件语法检查通过；17 个修复入口 --help 通过。
- git diff --check 在最终检查中核对。
- 随机小型 Qwen3 为本地构造，无模型下载、无 Qwen3-8B 权重加载。
- 验证记录及源码 SHA256：repairs/verification.json。

## 旧缓存审计

命令（已执行，CUDA_VISIBLE_DEVICES 为空，CPU 单线程）：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' USE_TF=0 \
/home/wyj/miniconda3/envs/iti/bin/python scripts/s25_reanalyze_cache.py --rounds 200
```

输出：experiments/cache_audit_v2_final/results。status.json 为 complete；manifest 保存输入和源码哈希；evaluation 保存同 pair/splits 的 OOF、特征列表、覆盖率、增量区间、等长子集。200 次 bootstrap 的区间是对固定 OOF 预测的条件区间，不包含重新训练不确定性。

旧 attention 已排除；旧 semantic 仍含边界污染，不能由 CSV 恢复正确激活。监测仅复算完整保存的 19,388 条轨迹，612 条不完整轨迹排除。具体数值见 SUMMARY_REPORT.md 与自动生成的 evaluation/REPORT.md。

## 后续重采集与使用限制

需重采集：真实 attention、post/pre 边界消融、实际干预、正确对齐的自由生成轨迹。v2 添加了完整知识上下文，不能与旧 question-only 设置混为同一协议。

现有阈值只是明确记录的工程默认值，不是独立验证后的工作点。teacher forcing 的答案级标签不提供错误发生位置；分布接近幻觉样本不能给未核验生成赋事实标签。生成长度、rho 改变或拒答增加不等同于事实错误减少。

当前按序列执行，显式拒绝 batch>1，避免旧代码默默取 batch[0]；没有伪装的 batch 优化。真实 Qwen3-8B 环境/显存/吞吐仍需单独小规模检查。可解释性实验的冻结条件见 INTERPRETABLE_PLAN.md。
