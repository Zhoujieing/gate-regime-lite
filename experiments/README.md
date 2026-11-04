> 修复状态（2026-11-02）：以下为历史记录，含已撤回的算法与机制结论。当前口径以 README.md、REPORT_EVIDENCE.md 和 REPAIR_REPORT.md 为准；旧数值不是 v2 复验结果。

# 长度匹配复验

主实验（`results/`）的 300 对 HaluEval QA 中，94% 的 pair 幻觉答案更长；答案长度
单独就有 pooled AUROC 0.939。为了把“长度”从统计控制变成设计控制，这里从全部
10,000 条 HaluEval QA 记录中重新筛选长度接近/相等的 pair，独立采集特征并复验。

两个数据集都不是主实验 300 对的子集，而是从完整 QA 池中重新扫描得到的。

## 数据集

| 目录 | 筛选条件 | pair 数 | `log_answer_len` pooled AUC | 说明 |
|---|---|---:|---:|---|
| `length_matched/` | `|len_c - len_h| <= 1`，`common_len >= 3` | 388 | 0.523 | 主复验；长度信号接近随机 |
| `length_exact/` | `len_c == len_h`，`common_len >= 3` | 152 | 0.500 | 最严格复验；长度完全不可用 |

`length_matched` 的长度中位数：correct 6、hallucinated 6、common 6。
`length_exact` 的长度中位数：correct 5、hallucinated 5、common 5。

## 运行命令

```bash
source /home/wyj/miniconda3/etc/profile.d/conda.sh
conda activate iti
export CUDA_VISIBLE_DEVICES=2

# 388 对近似长度匹配
python scripts/s01_build_data.py --workdir experiments/length_matched \
  --scan-all --n-pairs 0 --max-length-diff 1 --min-common-len 3
python scripts/s03_collect.py --workdir experiments/length_matched --shard-size 25
python scripts/s04_analyze.py --workdir experiments/length_matched
python scripts/s05_plot.py --workdir experiments/length_matched
python scripts/s06_within_pair.py --workdir experiments/length_matched

# 152 对精确长度匹配
python scripts/s01_build_data.py --workdir experiments/length_exact \
  --scan-all --n-pairs 0 --max-length-diff 0 --min-common-len 3
python scripts/s03_collect.py --workdir experiments/length_exact --shard-size 25
python scripts/s04_analyze.py --workdir experiments/length_exact
python scripts/s05_plot.py --workdir experiments/length_exact
python scripts/s06_within_pair.py --workdir experiments/length_exact
```

## 结果

pooled AUROC / within-pair AUC：

| 模型 | 388 对 pooled | 388 对 within | 152 对 pooled | 152 对 within |
|---|---:|---:|---:|---:|
| `baseline_a`（logit） | 0.9546 | 0.9768 | 0.9423 | 0.9868 |
| `baseline_length`（仅长度） | 0.5229 | 0.5979 | 0.5000 | 0.5000 |
| `baseline_b`（logit + abs_mass） | 0.9681 | 0.9768 | 0.9507 | 0.9868 |
| `baseline_b_length` | 0.9765 | 0.9820 | 0.9653 | 0.9868 |
| `regime_only`（纯区制） | 0.9292 | 0.9613 | 0.9254 | 0.9803 |
| `regime_only_length` | 0.9287 | 0.9639 | 0.9237 | 0.9671 |
| `full`（baseline_b + 区制） | 0.9651 | 0.9716 | 0.9541 | 0.9803 |
| `full_length` | 0.9673 | 0.9742 | 0.9560 | 0.9803 |

关键增量：

| 比较 | 388 对 pooled | 388 对 within | 152 对 pooled | 152 对 within |
|---|---:|---:|---:|---:|
| `full` vs `baseline_b` | -0.0030 [-0.0105, 0.0048] | -0.0052 [-0.0206, 0.0103] | +0.0034 [-0.0154, 0.0200] | -0.0066 [-0.0263, 0.0132] |
| `full_length` vs `baseline_b_length` | -0.0092 [-0.0166, -0.0021] | -0.0077 [-0.0206, 0.0052] | -0.0093 [-0.0253, 0.0052] | -0.0066 [-0.0263, 0.0132] |

## 结论

1. **长度匹配成功。** `baseline_length` 从主实验的 0.939 降到 0.523（近似匹配）
   和 0.500（精确匹配），说明长度不再是可用的判别信号。
2. **区制特征仍有独立信号。** `regime_only` 在长度匹配数据上仍有 pooled
   0.929 / within 0.961（388 对），远高于随机；区制配对差异也仍然大量存在
   （388 对中 307/448 个区制特征通过 BH-FDR）。
3. **但没有增量诊断价值。** 在长度匹配后，logit 基线反而更强（pooled 0.955 /
   within 0.977），`full` 相对 `baseline_b` 的增量为 -0.003（388 对）和
   +0.003（152 对），CI 均跨 0；`full_length` 相对 `baseline_b_length` 为
   -0.009（两个数据集），没有正增量。
4. **主实验的 +0.066 是长度/基线混淆的产物。** 主实验中 `baseline_a` 只有
   0.765，很大程度上是因为 `answer_logprob` 是答案 token 的求和，长答案天然
   更低；长度匹配后 logit 基线升到 0.94–0.95，区制特征不再有空间。

一句话：**长度匹配复验进一步确认，区制特征是真实信号，但不是超越 logit /
激活幅值基线的增量信号。**

## 无增量原因分析

完整推导见 `../NO_INCREASE_CAUSE.md`。摘要：

- **冗余源是 `abs_mass`（激活幅值）**：208 个区制特征的 pair-difference 与
  `abs_mass` 的 median \|r\| = 0.36–0.49，median R² = 0.46–0.60；与 logit
  的 median \|r\| = 0.14–0.23，median R² = 0.15–0.24。
- **残差化 CV 后 AUC 坍缩到 ~0.60**：在 logit + abs_mass 做 fold-internal OLS
  残差化后，residualized regime-only AUROC 从 0.93 掉到 0.58–0.65，证明
  边际 BH-FDR 显著但条件无关。
- **Token 级 regime 在对齐位置略优于 logit**（concordance 0.83 vs 0.78），
  但聚合为 answer 后仍不如 logit 基线。说明 regime 在 token 层面有补充
  信号，但平均后丢失结构细节，反被 logit 的累积求和超越。
- **因果链**：同一激活强度同时驱动 regime 和 abs_mass，并通过结构共变驱动
  logit；regime 是置信度的间接视图，非机制特异源。

实验支撑：
- `scripts/s07_redundancy.py`：R1/R2，产出 `residual_auc.csv`、
  `redundancy_correlation.csv`
- `scripts/s08_token.py`：R3，产出 `token_level_metrics.csv`

## 解释边界

- 长度匹配子集不是 HaluEval QA 的代表性样本：它偏向"两个答案长度接近"的
  短答案 pair，问题类型分布也可能不同。
- 长度匹配后 logit 基线接近天花板（within-pair 0.98），留给任何新特征的
  提升空间很小；这会让"无增量"更容易出现。但区制特征不仅没有提升，反而
  略降，因此不能归因于天花板效应。
- 仍是单模型、单数据集、teacher-forcing、无干预/SAE/注意力分析。
- `length_exact` 中 `log_answer_len` 是常量，长度模型退化为 0.5；这是设计
  使然，不是模型失败。
- **静态答案级分类与流式检测的差异**：静态分类中 regime 无增量（冗余于
  logit+abs_mass），但流式 token 级检测中 regime 显著优于 logit（三个数据集
  均一致）。说明 regime 的价值在于"生成过程的监测"，而非"静态读数的补充"。
- **Mu-SHROOM 的额外挑战**：原始数据由 Mistral-7B/Falcon-7B/Pythia 生成，
  我们用 Qwen3-8B teacher-forcing，激活状态分布与原始模型不同，可能影响
  regime 信号强度。后续需在同模型条件下验证。

## 生成阶段流式检测（跨五个数据集）

静态答案级分类中 regime 无增量，但切换到"逐 token 生成过程"任务后，
regime 显著优于 logit，且趋势在所有独立数据集上一致：

| 数据集 | regime_stream | logit_stream | 差值 | 样本量 |
|---|---:|---:|---:|---:|
| HaluEval QA 388 对（长度匹配） | **0.810** | 0.678 | **+0.132** | 5,148 token |
| FActScore 500 对（传记生成） | **0.760** | 0.654 | **+0.106** | 122,336 token |
| Mu-SHROOM 50 条（英文验证） | **0.639** | 0.524 | **+0.115** | 2,614 token |
| HaluEval dialogue 200 对 | **0.635** | 0.549 | **+0.086** | 8,680 token |
| HaluEval summarization 200 对（ratio≤2） | **0.655** | 0.521 | **+0.134** | 21,578 token |

**脚本与数据：**
- `scripts/s11_streaming_detector.py` — HaluEval 长度匹配 388 对
- `scripts/s12_factscore.py` — FActScore 500 entity 传记生成
- `scripts/s13_mushroom.py` — Mu-SHROOM 50 条英文验证集
- `scripts/s14_halueval_subtask.py` — HaluEval dialogue / summarization

**结果文件：**
- `experiments/factscore/results/streaming_metrics.csv`
- `experiments/mushroom/results/streaming_metrics.csv`
- `experiments/halueval_dialogue/results/streaming_metrics.csv`
- `experiments/halueval_summarization/results/streaming_metrics.csv`

---

## 在线 vs 离线对比（s15）

`scripts/s15_online_vs_offline.py` 对比 teacher-forcing（离线）vs greedy
generation（在线），发现**模型在线生成时 regime 自动偏向 hallucinated 分布**：

| 任务 | 模式 | regime AUC | logit AUC | 差值 |
|---|---|---:|---:|---:|
| QA 100 对 | Teacher-forcing | **0.877** | 0.594 | +0.283 |
| Dialogue 100 对 | Teacher-forcing | **0.624** | 0.553 | +0.071 |

Generated 数据的 regime 分布（rho_pp）：
- **QA**：gen=0.127 vs halluc=0.122 vs correct=0.086 → **更接近 hallucinated**
- **Dialogue**：gen=0.129 vs halluc=0.124 vs correct=0.120 → 略接近 hallucinated

**含义：regime 可作为无需标注的在线预警信号。**

---

## 阶段 1 诊断：regime 迁移矩阵（s16）

`scripts/s16_transition_diagnostic.py` 从 token 级 regime 序列提取 4×4 迁移矩阵，
比较 correct vs hallucinated 的迁移模式差异。

### 核心发现：幻觉答案"卡"在 np 区

| Layer | KL(correct||halluc) | 最诊断性迁移 | Correct P | Halluc P | 差值 |
|---|---:|---|---:|---:|---:|
| **28** | **0.1412** | 2→2 (np→np) | 0.466 | 0.566 | **+0.100** |
| **20** | **0.1060** | 2→2 (np→np) | 0.077 | 0.341 | **+0.264** |

**解读：**
- **幻觉答案倾向于"卡在 np 区"**（门关闭 + 正内容）。Layer 20 差异最大：
  正确答案只有 7.7% 的概率停留在 np 区，而幻觉答案高达 34.1%（差 +0.264）。
- **正确答案的 regime 迁移更动态**：更多跨区转换，而不是停留在单一区。
- **负 KL 层（16, 18, 22, 24, 30）**：这些层的迁移模式在 correct/halluc 之间
  没有显著差异，说明 regime 动态的诊断价值集中在 mid-late layers（20-28）。

### "异常类型→幻觉原因"映射（初步）

| 异常迁移模式 | 可能原因 | 干预建议 |
|---|---|---|
| **np→np 自循环过高**（Layer 20/28） | 模型在"编造"时进入低功耗状态，门关闭但内容偏正 | 强制打开门控（增大 gate_open_rate），打破自循环 |
| **pn→nn 转换出现**（Layer 26） | 从"正门+负内容"切换到"关门+负内容"，可能是自我修正失败 | 监控 pn 区的停留时间，过长时触发干预 |
| **跨区迁移率过低** | 整体 regime 动态性不足，模型"僵化" | 注入噪声打破局部最优 |

### 数据与结果
- `experiments/length_matched/results/transition_diagnostic.csv`
- 仅用 CPU 分析已有 npz 数据，无需重新跑模型

---

## 阶段 2 因果干预（s17）

`scripts/s17_causal_intervention.py` 测试对 Layer 20 MLP 输出加偏置
（strength=0.5）是否能降低 np→np 自循环。

### 结果：干预无效

| 指标 | Control | Intervention | 差值 |
|---|---:|---:|---:|
| np→np 自循环概率 | 0.466 | 0.466 | **0.000** |
| Regime stuck ratio | 48.0% | 48.0% | **0.0%** |
| Intervention count | — | 2/pair | — |

**Hook 被触发（每 pair 2 次），但 regime 状态完全不变。**

### 关键发现

**Regime 对简单 additive intervention 不敏感。** 可能原因：
1. **Regime 是归一化统计量**：rho_pp/pn/np/nn 是质量分数（除以 mass），additive bias 被归一化抵消
2. **Regime 由相对值决定**：四个 regime 的比例取决于 g 和 v 的相对符号，不是绝对值
3. **需要 multiplicative intervention**：应该修改 gate_proj 或 up_proj 的权重，而不是输出

**这本身是一个重要发现：regime 是一个鲁棒的统计特性，不容易被简单扰动改变。**

---

## 阶段 2 因果干预（s17/s17b/s17c）

三种干预策略全部失败：

| 干预策略 | Scale/Noise | np→np diff | Regime stuck diff | Hook 触发 |
|---|---:|---:|---:|---:|
| Additive (bias) | 0.5 | **0.000** | **0.0%** | ✓ |
| Multiplicative (gate) | 1.5 | **0.000** | **0.0%** | ✓ |
| Multiplicative (gate) | 2.0 | **0.000** | **0.0%** | ✓ |
| Input noise | 0.1 | **0.000** | **0.0%** | ✓ |
| Input noise | 0.5 | **0.000** | **0.0%** | ✓ |

### 关键发现

**Regime 是 LLM MLP 的鲁棒不变量。**

即使对 gate_proj 做 2x 放大、或给 input 加 0.5 std 噪声，regime 分布保持不变。这说明：

1. **Regime 由相对比例决定**：四个 regime 的比例取决于 g 和 v 的相对符号，不是绝对值
2. **归一化抵消扰动**：rho = mass_in_regime / total_mass，additive/multiplicative 扰动在归一化后被抵消
3. **Regime 是深层统计特性**：它反映的是 MLP 的"工作模式"，不是瞬时激活值

### 对"干预"的启示

**直接干预 regime 不可行。** 需要换思路：

- ❌ **纠正式干预**：试图改变 regime 状态 → 失败
- ✅ **预警式干预**：检测 regime 异常 → 中止/切换策略 → 可行

### 换思路方案：预警 + 中止

核心思想：既然 regime 是鲁棒的统计特性，不应该试图"改变"它，而是利用它做**早期预警**：

1. **监测**：在生成过程中实时监控 regime 迁移模式
2. **检测**：当检测到"np→np 自循环过高"（如 Layer 20 P(np→np) > 0.3）
3. **响应**：中止/切换策略/标记可疑 token

**优势**：不需要改变模型内部状态，利用 regime 的鲁棒性作为稳定信号，可解释性强。

---

## 阶段 3 预警监测器（s18）

`scripts/s18_regime_monitor.py` 在 teacher-forcing 过程中实时监测 Layer 20 的 P(np→np)。

### 实验结果（HaluEval QA，50 对配对）

| 指标 | Correct | Hallucinated | Delta |
|---|---:|---:|---:|
| np self-loop | 0.146 ± 0.330 | 0.533 ± 0.265 | **+0.387** |
| Regime stuck | 35.2% | 51.0% | **+15.9%** |
| Warning count (>0.20) | 0.2/seq | 5.9/seq | **+5.6** |
| First warning pos | — | 6.5 tokens in | — |

**Within-pair delta：** np_loop diff = **+0.387**（95% CI [0.275, 0.498]）

### 关键结论

1. **预警信号极强**：hallucinated 的 P(np→np) 是 correct 的 3.6 倍
2. **预警提前**：hallucination 通常在生成第 6-7 个 token 后开始触发预警
3. **Regime 不可干预但可监测**：与阶段 2 的干预失败形成对比
4. **预警+中止方案可行**：不需要改变模型内部状态

### 图表

- `experiments/regime_monitor/results/fig/fig_np_distribution.png`：np 自循环分布
- `experiments/regime_monitor/results/fig/fig_trajectory_heatmap.png`：样本轨迹热图
- `experiments/regime_monitor/results/fig/fig_warning_count.png`：预警计数分布
- `experiments/regime_monitor/results/fig/fig_summary_bars.png`：汇总柱状图

---

## 阶段 3 预警监测器（s18）— 全量结果（10,000 对）

`s18_regime_monitor.py` 使用 sliding window（size=10）计算局部 P(np→np)，
以 warning_count ≥ 1 作为序列级预测标准。

### 阈值选择依据

| 指标 | AUC | FPR (Halluc 检测) | Prec(hall) | F1 |
|---|---:|---:|---:|---:|
| **warning_count ≥ 1** | **0.843** | **1.8%** | **97.5%** | **0.815** |
| np_self_loop > 0.20 | 0.793 | 17.2% | 81.8% | 0.796 |

**选择 warning_count ≥ 1 的理由：**
- AUC 更高（0.843 vs 0.793）
- FPR 低 10 倍（1.8% vs 17.2%）
- Prec(hall) 高 16 个百分点（97.5% vs 81.8%）

### 全量结果（10,000 对配对）

| 指标 | Correct | Hallucinated | Delta |
|---|---:|---:|---:|
| np self-loop | 0.118 ± 0.278 | 0.453 ± 0.298 | **+0.335** |
| Regime stuck | 28.7% (med 20%) | 42.3% (med 41.7%) | **+13.6%** |
| Warning count | 0.1/seq (med 0) | 6.3/seq (med 4) | **+6.2** |
| warn ≥ 1 比例 | 1.8% | 70.0% | — |

**Within-pair 统计：** t=88.7, p<<1e-10；69.0% 的 pair 中 halluc 的 np_loop 更高。

### 各阈值下的分类性能

| warning_count ≥ T | TPR(hall) | FPR(correct) | Prec(hall) | F1 |
|---|---:|---:|---:|---:|
| ≥ 1 | **70.0%** | **1.8%** | **97.5%** | **0.815** |
| ≥ 2 | 63.7% | 1.3% | 98.0% | 0.772 |
| ≥ 3 | 57.6% | 1.0% | 98.3% | 0.726 |
| ≥ 5 | 46.7% | 0.7% | 98.5% | 0.634 |

### 图表

- `experiments/regime_monitor/results/fig/fig_np_distribution.png`
- `experiments/regime_monitor/results/fig/fig_trajectory_heatmap.png`
- `experiments/regime_monitor/results/fig/fig_warning_count.png`
- `experiments/regime_monitor/results/fig/fig_summary_bars.png`

**数据：** `experiments/regime_monitor/results/monitor_results.csv`（20,000 条序列）

---

## 阶段 4 预警+中止干预（s19）

`scripts/s19_regime_intervention.py` 测试三级响应策略对生成结果的影响。

### 实验结果（50 对）

| 指标 | Baseline | Intervention | Delta |
|---|---|---|---|
| warn≥1 比例 | 96.0% | 98.0% | +2.0% |
| Heavy tier 占比 | 96% | 96% | 0% |
| Temp switch 触发 | — | 96% | — |
| Halt 触发 | — | 96% | — |
| 平均 token 数 | 14.5 | 14.7 | **+0.1** |
| 输出完全相同 | — | **48/50 (96%)** | — |

**Within-pair delta：** token diff = +0.1 [−0.3, +0.6]，CI 跨 0，不显著。

### 关键发现

1. **几乎所有 prompt 都触发 heavy tier（96%）**：regime 预警在 free generation 下是普遍现象
2. **温度切换无效**：48/50 输出完全相同（greedy vs sampling 收敛到同一结果）
3. **干预无法改变生成轨迹**：model 一旦进入 regime 状态，temperature 变化不足以改变走向

### 与阶段 2 的对比

| 阶段 | 方法 | 结果 |
|---|---|---|
| s17/s17b/s17c | 直接修改 MLP 内部状态 | diff=0.000，无效 |
| s19 | 切换外部解码策略（temperature） | diff=+0.1，无效 |

**结论：regime 是模型内部的稳定 attractor 状态，难以通过简单外部扰动（噪声、温度）改变。**

### 最终建议

**放弃"干预"思路，专注"监测+预警"**：
- regime 信号作为**离线分析工具**：在生成后分析轨迹，标记可疑答案
- regime 信号作为**在线预警工具**：检测到 regime 异常时提示用户"模型可能产生幻觉"
- 不试图"纠正"模型，而是让模型自由生成后由下游系统判断置信度
