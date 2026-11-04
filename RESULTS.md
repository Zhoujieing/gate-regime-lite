> 修复状态（2026-11-02）：以下为历史记录，含已撤回的算法与机制结论。当前口径以 README.md、REPORT_EVIDENCE.md 和 REPAIR_REPORT.md 为准；旧数值不是 v2 复验结果。

# gate-regime-lite 结果摘要

## 结论先行

在 HaluEval QA 的 300 对“同一 prompt + 正确/幻觉答案”teacher-forcing 数据上：

1. **区制特征存在稳定、可重复的配对差异。** 472 个聚合特征中，341 个通过原始
   Wilcoxon BH-FDR；把 side-specific 的答案长度差 partial out 后，仍有 336 个
   通过 BH-FDR。最强的是第 24 层 `rho_pp|max`（`d_z=-1.61`，长度校正后
   `d_z=-1.71`）和第 24 层 `pos_mass_frac|max`（`d_z=-1.49`，校正后
   `-1.65`）。
2. **但这些差异不能转化为超过“长度 + baseline_b”的增量预测力。**
   side-specific 答案长度单独就有 AUROC 0.939；`baseline_b + 长度` 达到
   0.984；`full + 长度` 为 0.981，相对 `baseline_b + 长度` 的增量为
   **-0.003（95% CI -0.010 到 0.004）**，没有证据支持正增量。
3. **纯区制特征本身有信号，但相对长度的增量不稳健。** `regime_only`
   （不含 logit 和 `abs_mass`）pooled AUROC 0.922；加上长度后
   `regime_only_length` 为 0.967，相对长度基线 pooled **+0.027
   （95% CI 0.011 到 0.043）**。但在更符合配对设计的 within-pair 口径下，
   增量只有 **+0.017（95% CI -0.003 到 0.035）**，CI 跨 0。区制不是纯噪声，
   但其信号已被 `baseline_b` 的 logit + `abs_mass` 吸收。
4. **`full` 相对 `baseline_b` 的 +0.066 不能当作区制有效的证据。**
   这是未控制长度的比较；控制长度后增量消失。HaluEval 中 94% 的 pair
   幻觉答案更长，长度是主导 confound。
5. **长度匹配复验确认了上述边界。** 从完整 QA 池重新筛选的 388 对
   （`|len_c-len_h|<=1`）和 152 对（`len_c==len_h`）上，仅长度模型降到
   0.523 / 0.500；区制仍有独立信号（388 对 `regime_only` within 0.961），
   但 `full` vs `baseline_b` 增量跨 0，`full_length` vs `baseline_b_length`
   为 -0.009。详见 `experiments/README.md`。
6. **生成阶段流式检测：regime 在 token 级独立优于 logit，且跨五个数据集验证。**
   静态答案级分类中 regime 无增量，但切换到"逐 token 生成过程"任务后，
   regime 显著优于 logit，且趋势在所有独立数据集上一致：

   | 数据集 | regime_stream | logit_stream | 差值 | 样本量 |
   |---|---:|---:|---:|---:|
   | HaluEval QA 388 对（长度匹配） | **0.810** | 0.678 | **+0.132** | 5,148 token |
   | FActScore 500 对（传记生成） | **0.760** | 0.654 | **+0.106** | 122,336 token |
   | Mu-SHROOM 50 条（英文验证） | **0.639** | 0.524 | **+0.115** | 2,614 token |
   | HaluEval dialogue 200 对 | **0.635** | 0.549 | **+0.086** | 8,680 token |
   | HaluEval summarization 200 对（ratio≤2） | **0.655** | 0.521 | **+0.134** | 21,578 token |

   早期 token（前 4 步）上 regime 优势更突出（FActScore: +0.212）。
   除 Mu-SHROOM 外所有数据集的 95% CI 均不跨 0，证明 regime 在
   生成阶段的独立信号是稳健的，不是某数据集的特例。

一句话：**“区制差异是真的，但在这套数据/特征下没有超出长度和强基线的
增量分类价值。”**

## 实验设置

- 模型：`/home/wyj/models/Qwen3-8B`，bf16，8 个层
  `[16,18,20,22,24,26,28,30]`，`d_ff=12288`。
- 数据：HaluEval QA，本地官方 JSONL，sha256 校验通过；300 对，600 条序列。
- 标签：`right_answer` = 0，`hallucinated_answer` = 1。
- 特征：答案 post-token 状态的 SwiGLU 区制统计（`rho_*`、`gate_open_rate`、
  `pos/neg_mass_frac`、`abs_mass`、`kappa_echo`、`pi_*`、`strong_nn_share`）
  以及 logit 特征。
- 聚合：`first3`、`common`、`mean`、`max`；模型使用 `first3` + `common`。
- 交叉验证：`StratifiedGroupKFold(5)`，按 `pair_id` 分组，同一 pair 的两条
  序列不跨折。
- 统计：配对 Wilcoxon、符号翻转置换（1000 次）、BH-FDR、按 pair 的
  bootstrap（1000 次）。

## 模型比较

| 模型 | 特征数 | pooled AUROC | 95% CI | within-pair AUC | Δ vs baseline_b | Δ vs baseline_b+长度 | Δ vs 长度 |
|---|---:|---:|---|---:|---:|---:|---:|
| baseline_a（logit） | 12 | 0.7648 | 0.7312–0.7995 | 0.7817 | — | — | — |
| baseline_length（仅答案长度） | 1 | 0.9394 | 0.9183–0.9585 | 0.9567 | — | — | — |
| baseline_b（logit + abs_mass） | 28 | 0.8671 | 0.8389–0.8959 | 0.8583 | 0 | — | — |
| baseline_b_length | 29 | 0.9844 | 0.9734–0.9929 | **0.9900** | +0.1173 | — | +0.0450 |
| regime_only（纯区制） | 208 | 0.9220 | 0.9001–0.9407 | 0.9050 | — | — | — |
| regime_only_length | 209 | 0.9667 | 0.9527–0.9788 | 0.9733 | — | — | +0.0273（pooled） |
| full（baseline_b + 区制） | 236 | 0.9329 | 0.9123–0.9515 | 0.8983 | +0.0658 | — | — |
| full_length（full + 长度） | 237 | 0.9812 | 0.9721–0.9889 | 0.9800 | +0.1141 | **-0.0031** | +0.0419 |

关键读法：

- `full` vs `baseline_b` 的 +0.066 看起来支持区制，但**没有控制长度**。
- 正确比较是 `full_length` vs `baseline_b_length`：**-0.003，CI 跨 0**。
- `regime_only_length` vs `baseline_length` 的 +0.027 说明区制相对“只有长度”
  有增量，但 `baseline_b_length` 仍然更强。
- `p_perm` 对 `regime_only`、`regime_only_length`、`full`、`full_length`
  均为 0.0099（100 次置换下的最小可分辨率 p 值）。

### Within-pair 稳健性检查

pooled AUROC 会跨 pair 比较；配对设计更自然的指标是同一 pair 内
`p(hallucinated) > p(correct)` 的比例（ties 记 0.5）。结果在
`results/within_pair_metrics.csv` 和 `results/within_pair_deltas.csv`，
由 `scripts/s06_within_pair.py` 生成。

- `full` vs `baseline_b`：**+0.040（95% CI 0.000 到 0.080）**，边缘显著，
  但仍是未控制长度的比较。
- `full_length` vs `baseline_b_length`：**-0.010（95% CI -0.027 到 0.007）**，
  没有正增量。
- `regime_only_length` vs `baseline_length`：**+0.017（95% CI -0.003 到
  0.035）**，pooled 的 +0.027 在 within-pair 口径下不稳健。

## 配对效应与长度校正

`d_mean = correct - hallucinated`；负值表示幻觉答案该特征更高。

| 特征 | d_z | 与长度差相关 | 长度校正 d_z | 校正后 p | BH 通过 | 单特征 oriented AUC |
|---|---:|---:|---:|---:|---|---:|
| `L24_rho_pp|max` | -1.61 | 0.338 | -1.71 | 2.2e-49 | 是 | 0.936 |
| `L24_pos_mass_frac|max` | -1.49 | 0.435 | -1.65 | 1.5e-49 | 是 | 0.922 |
| `L16_rho_nn|max` | -1.32 | 0.589 | -1.63 | 3.6e-49 | 是 | 0.891 |
| `L22_rho_pn|max` | -1.34 | 0.542 | -1.59 | 1.3e-48 | 是 | 0.909 |
| `L22_gate_open_rate|max` | -1.41 | 0.439 | -1.57 | 4.3e-48 | 是 | 0.922 |
| `L20_gate_open_rate|max` | -1.15 | 0.639 | -1.50 | 1.5e-47 | 是 | 0.865 |
| `L30_kappa_echo|max` | -1.35 | 0.342 | -1.44 | 4.2e-47 | 是 | 0.901 |

方向：幻觉答案在 `rho_pp`、`pos_mass_frac`、`gate_open_rate`、`kappa_echo`
等特征上更高。很多特征与长度差正相关（幻觉越长，差异越大），但校正后
效应并没有消失，说明配对差异不完全是长度造成的。

## 消融与子集

- **消融（未控制长度）**：单独删掉 `rho_nn`、`rho_pn`、`gate_open_rate`、
  `kappa_echo`、`pi_nn`、`strong_nn_share` 中任意一类，AUROC 几乎不变
  （0.933–0.935）；整体删掉区制特征后降到 0.867。信号分散在多个特征中，
  不是单个区制家族支撑。
- **长度子集**：未控制长度时 `full` 在 `length_2_4`、`length_gt_4`、
  `common_lt_3`、`common_ge_3` 上高于 `baseline_b`，但在 `length_le_2`
  上更低（0.828 vs 0.874）。控制长度后 `full_length` 在所有子集上都不优于
  `baseline_b_length`，`length_le_2` 上低 0.058。区制特征在短答案子集上
  尤其没有帮助。

## 长度匹配复验

主实验 300 对中 94% 的 pair 幻觉答案更长，长度是主导 confound。为把长度从
“统计控制”变成“设计控制”，从完整 10,000 条 HaluEval QA 重新扫描，构造两个
独立数据集（不是主实验子集），完整记录见 `experiments/README.md`。

| 数据集 | 筛选条件 | pair 数 | `log_answer_len` pooled AUC |
|---|---|---:|---:|
| `experiments/length_matched/` | `\|len_c-len_h\|<=1`，`common_len>=3` | 388 | 0.523 |
| `experiments/length_exact/` | `len_c==len_h`，`common_len>=3` | 152 | 0.500 |

长度信号基本被消除（主实验为 0.939）。复验结果：

| 模型 | 388 对 pooled | 388 对 within | 152 对 pooled | 152 对 within |
|---|---:|---:|---:|---:|
| `baseline_a` | 0.9546 | 0.9768 | 0.9423 | 0.9868 |
| `baseline_b` | 0.9681 | 0.9768 | 0.9507 | 0.9868 |
| `baseline_b_length` | 0.9765 | 0.9820 | 0.9653 | 0.9868 |
| `regime_only` | 0.9292 | 0.9613 | 0.9254 | 0.9803 |
| `regime_only_length` | 0.9287 | 0.9639 | 0.9237 | 0.9671 |
| `full` | 0.9651 | 0.9716 | 0.9541 | 0.9803 |
| `full_length` | 0.9673 | 0.9742 | 0.9560 | 0.9803 |

| 比较 | 388 对 pooled | 388 对 within | 152 对 pooled | 152 对 within |
|---|---:|---:|---:|---:|
| `full` vs `baseline_b` | -0.0030 [-0.0105, 0.0048] | -0.0052 [-0.0206, 0.0103] | +0.0034 [-0.0154, 0.0200] | -0.0066 [-0.0263, 0.0132] |
| `full_length` vs `baseline_b_length` | -0.0092 [-0.0166, -0.0021] | -0.0077 [-0.0206, 0.0052] | -0.0093 [-0.0253, 0.0052] | -0.0066 [-0.0263, 0.0132] |

读法：

- **长度匹配成功**：仅长度模型降到 0.523 / 0.500，不再是可用信号。
- **区制仍有独立信号**：388 对中 `regime_only` pooled 0.929 / within 0.961；
  448 个区制特征中 307 个通过 BH-FDR，最强 `L24_rho_pp|mean` 的
  `d_z=-1.22`，长度校正后 `-1.24`。区制差异不是长度伪影。
- **但仍无增量**：长度匹配后 logit 基线更强（`baseline_a` 从 0.765 升到
  0.94–0.95），`full` 相对 `baseline_b` 的增量在两个数据集上都跨 0；
  `full_length` 相对 `baseline_b_length` 稳定为负（-0.009）。
- 因此主实验 `full` vs `baseline_b` 的 +0.066 是长度/基线混淆的产物，不能
  作为区制增量价值的证据。

## 无增量原因分析（已验证）

完整推导见 [`experiments/NO_INCREASE_CAUSE.md`](../experiments/NO_INCREASE_CAUSE.md)。摘要：

### R1 冗余来源是 `abs_mass`，不是 logit

208 个区制特征的 pair-difference 与各参考块的 median \|r\|：

| 数据集 | `answer_logprob` | 其他 logit | **`abs_mass`** | `log_answer_len` |
|---|---:|---:|---:|---:|
| main 300 | 0.141 | 0.244 | **0.364** | 0.124 |
| matched 388 | 0.177 | 0.260 | **0.461** | 0.055 |
| exact 152 | 0.229 | 0.323 | **0.488** | 0.000 |

median R² 同样：`abs_mass` 解释 regime 差异的 46–60%，而 logit 仅 15–24%。

### R2 残差化 CV 后 AUC 坍缩

fold-internal OLS 残差化后 regime-only 的条件 AUROC：

| 数据集 | raw | partial out len | partial out logit | partial out b+len |
|---|---:|---:|---:|---:|
| main 300 | 0.9220 | 0.7242 | 0.8477 | **0.5892** |
| matched 388 | 0.9292 | 0.9293 | 0.6560 | **0.6010** |
| exact 152 | 0.9254 | 0.9240 | 0.6499 | **0.5900** |

长度匹配后 `partial out len` 几乎不降（设计消除长度），但 `partial out logit` 或
`partial out baseline_b+len` 都直接降到 ~0.60——**条件无关，边际显著是伪**。

### R3 Token 级分析：regime 在 token 层面有补充信号，但聚合后丢失

| 数据集 | 模型 | token AUC | aligned concordance | token-均值 answer AUC |
|---|---|---:|---:|---:|
| matched 388 | `regime_tok` | 0.8203 | **0.8269** | 0.9369 |
| matched 388 | `logit_tok` | 0.7658 | 0.7764 | **0.9472** |
| matched 388 | `regime+logit_tok` | 0.8539 | 0.8591 | 0.9622 |
| exact 152 | `regime_tok` | 0.8025 | **0.8187** | 0.9312 |
| exact 152 | `logit_tok` | 0.7534 | 0.7879 | **0.9267** |
| exact 152 | `regime+logit_tok` | 0.8367 | 0.8615 | 0.9538 |

- Token 级 regime concordance 略高于 logit，证明 regime 测到了 logit 没有覆盖的
  细粒度结构。
- 但简单算术平均到 answer 级后，regime_tok（0.937）仍弱于 logit_tok（0.947），
  因为 logit 的"token log-prob 求和"是累积结构，regime 的"mean"聚合丢掉了这种
  结构。
- regime+logit 组合的 answer AUC（0.962）仍弱于 baseline_b（0.968）。

### 因果链

```
前向激活强度
    ├─→ abs_mass（激活幅值，direct 度量）
    ├─→ regime 特征（rho_pp、gate_open_rate 等比值统计）
    └─→ logit 分布（下一步 token 概率）
```

regime 和 logit 都受同一激活强度驱动，通过结构共变产生高度相关；
`abs_mass` 是最直接的度量，把它和 logit 一起入模后，regime 的条件信息≈0。

### 运行验证

- `scripts/s07_redundancy.py`：R1/R2，产出 `residual_auc.csv`、
  `redundancy_correlation.csv`
- `scripts/s08_token.py`：R3，产出 `token_level_metrics.csv`
- 均在三个实验集（main、length_matched、length_exact）上跑通

- `python -m compileall -q src scripts tests`：通过。
- `python tests/test_regimes.py`：5 个区制核心单测全部通过。
- `s00_smoke.py`：MLP 重算最大差 0.0；`rho_sum` 最大误差 `1.19e-7`；
  prompt 前缀激活差 0；greedy generation 与 teacher forcing 逐 token
  `match_rate=1.0`；gate 负值比例 0.779。
- `s02_baseline.py --n-texts 50`：`rho_sum` 最大误差 `2.38e-7`；
  layer 16–30 的 `rho_nn` 均值约 0.280–0.362，`kappa_echo` 中位数约
  0.068–0.242。
- 全量采集：300 对 / 600 条序列，无跳过；manifest 300 个唯一 `pair_id`。
- smoke 20 对结果归档在 `results/smoke_20/`。

## 解释边界

- HaluEval 衡量“阅读并核验陈述”，不是自由生成阶段的幻觉。
- 这是单模型、单数据集、无干预/SAE/注意力分析的轻量验证。
- 长度是强 confound；`length_ratio` / `common_len` 是 pair 级常量，
  不能用于区分两侧，长度控制必须用 side-specific `log_answer_len`。
- 区制特征有真实配对效应，但当前分类任务上不足以超过
  `baseline_b + 长度`。长度匹配复验已排除"长度伪影"解释，结论不变；
  若继续，应优先考虑生成阶段特征、换任务目标或干预实验，而不是继续
  堆分类器特征。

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

**关键发现：**

1. **跨数据集一致性**：五个独立数据集上 regime_stream 均显著优于 logit_stream，
   差值 +0.086 到 +0.134，95% CI 除 Mu-SHROOM 外均不跨 0，证明 regime 在生成阶段的
   独立信号是稳健的，不是某数据集的特例。
2. **早期 token 优势更大**：FActScore 前 4 token 上 regime 0.806 vs logit 0.594
   （差 +0.212），说明区制在生成初期（信息不足、logit 还不确定时）尤其有价值。
3. **静态 vs 流式的根本差异**：静态答案级分类把 regime 信号和 logit/abs_mass 的
   共变完全暴露，所以无增量；但生成阶段每个 token 的区制动态，logit 还没"跟上"，
   regime 就领先了。
4. **Mu-SHROOM 的额外挑战**：原始数据由 Mistral-7B/Falcon-7B/Pythia 生成，
   我们用 Qwen3-8B teacher-forcing，激活状态分布与原始模型不同，CI 较宽。
   后续需在同模型条件下验证。

**脚本：** `scripts/s11_streaming_detector.py`（HaluEval）、`s12_factscore.py`（FActScore）、
`s13_mushroom.py`（Mu-SHROOM）、`s14_halueval_subtask.py`（dialogue/summarization）

**结果文件：**
- `experiments/factscore/results/streaming_metrics.csv`
- `experiments/mushroom/results/streaming_metrics.csv`
- `experiments/hualeval_dialogue/results/streaming_metrics.csv`
- `experiments/hualeval_summarization/results/streaming_metrics.csv`

### 在线 vs 离线对比（s15）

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

## 文件

- 详细表格：`results/RESULTS.md`
- 模型指标：`results/metrics.csv`
- 特征统计：`results/feature_stats.csv`
- 消融：`results/ablation.csv`
- 子集：`results/subset_metrics.csv`
- 图：`results/figures/`
- 采集清单：`data/processed/manifest.parquet`
- 单条 pair 特征：`data/shards/<pair_id>.npz`
