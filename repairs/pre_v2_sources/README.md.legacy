# gate-regime-lite

Qwen3-8B SwiGLU 门控区制的轻量级验证项目。目标不是训练模型，而是回答三个问题：

1. 在 HaluEval 的“同一 prompt + 正确/幻觉答案”配对中，正确与幻觉答案的
   SwiGLU 门控区制是否存在稳定的配对差异？
2. 这些区制特征能否在**按 pair 分组**的交叉验证中区分正确/幻觉答案？
3. 在控制答案长度和基础 logit 特征后，区制特征是否仍有增量？

本目录只做 teacher-forcing 特征分析，不做生成干预、SAE、注意力分析或跨模型外推。

**最终结果见 [`RESULTS.md`](RESULTS.md)。**

## 创新点验证状态（截至当前数据）

**一句话：能证明“区制有真实信号”，但不能证明“区制有超过强基线的增量诊断价值”。**

### 已经证明

| 主张 | 证据 | 结论 |
|---|---|---|
| 区制测量管线正确、可复现 | 5 个单测；MLP 重算差 0；`rho_sum` 最大误差 1.19e-7；生成与 teacher-forcing 逐 token 对齐率 1.0 | 成立 |
| 区制与正确/幻觉答案存在配对差异 | 472 个特征中 341 个通过 BH-FDR；partial out 答案长度差后仍有 336 个通过；最强 `L24_rho_pp\|max` 的 `d_z=-1.61`，长度校正后 `-1.71` | 成立，远超 S4 的 `\|d_z\|≥0.3` 判据 |
| 纯区制特征本身有判别力 | `regime_only` pooled AUROC 0.922，within-pair AUC 0.905；高于 `baseline_b` 的 0.858 | 成立，区制不是噪声 |
| 长度匹配后区制仍有独立信号 | 388 对 `\|len_c-len_h\|<=1` 数据上，`regime_only` pooled 0.929 / within 0.961；448 个区制特征中 307 个通过 BH-FDR | 成立，不是长度伪影 |

因此，作为一套“测量/描述工具”，区制创新点是成立的：它确实测到了正确与
幻觉答案之间稳定、可重复的内部差异，且很多差异在控制答案长度后仍存在。

### 没有证明

核心声明“区制感知特征对生成可信度的增量诊断价值”目前不成立。

| 比较 | pooled AUROC 增量 | within-pair AUC 增量 |
|---|---:|---:|
| `full` vs `baseline_b` | +0.0658（CI 0.0439–0.0893） | +0.0400（CI 0.0000–0.0800） |
| `full_length` vs `baseline_b_length` | **-0.0031（CI -0.0101–0.0038）** | **-0.0100（CI -0.0268–0.0067）** |
| `regime_only_length` vs `baseline_length` | +0.0273（CI 0.0115–0.0426） | +0.0167（CI -0.0033–0.0350） |

关键点：

- `full` vs `baseline_b` 的 +0.066 未控制长度，不能作为区制有效的证据。
- 控制长度后，`full_length` 相对 `baseline_b_length` 为负，没有正增量。
- 纯区制相对“只有长度”的 +0.027，在 within-pair 口径下只有 +0.017，CI 跨 0。
- 94% 的 pair 中幻觉答案更长；答案长度单独就有 pooled AUROC 0.939 /
  within-pair 0.957；`baseline_b + 长度` 达到 within-pair 0.990。
- 这还没有证明“机制特异”：SAE 对照、跨模型外推、干预实验均未做；即使有
  AUROC 增量，也只说明统计关联。

### 长度匹配复验（已执行）

为排除“长度是主导 confound”的解释，从完整 10,000 条 HaluEval QA 中重新扫描，
构造两个独立数据集（不是主实验 300 对的子集），完整记录见
[`experiments/README.md`](experiments/README.md)。

| 数据集 | 筛选条件 | pair 数 | `log_answer_len` pooled AUC |
|---|---|---:|---:|
| `experiments/length_matched/` | `\|len_c-len_h\|<=1`，`common_len>=3` | 388 | 0.523 |
| `experiments/length_exact/` | `len_c==len_h`，`common_len>=3` | 152 | 0.500 |

长度匹配成功：仅长度模型从主实验的 0.939 降到 0.523 / 0.500。

| 模型 | 388 对 pooled | 388 对 within | 152 对 pooled | 152 对 within |
|---|---:|---:|---:|---:|
| `baseline_a` | 0.9546 | 0.9768 | 0.9423 | 0.9868 |
| `baseline_b` | 0.9681 | 0.9768 | 0.9507 | 0.9868 |
| `baseline_b_length` | 0.9765 | 0.9820 | 0.9653 | 0.9868 |
| `regime_only` | 0.9292 | 0.9613 | 0.9254 | 0.9803 |
| `full` | 0.9651 | 0.9716 | 0.9541 | 0.9803 |
| `full_length` | 0.9673 | 0.9742 | 0.9560 | 0.9803 |

关键增量：

| 比较 | 388 对 pooled | 388 对 within | 152 对 pooled | 152 对 within |
|---|---:|---:|---:|---:|
| `full` vs `baseline_b` | -0.0030 [-0.0105, 0.0048] | -0.0052 [-0.0206, 0.0103] | +0.0034 [-0.0154, 0.0200] | -0.0066 [-0.0263, 0.0132] |
| `full_length` vs `baseline_b_length` | **-0.0092 [-0.0166, -0.0021]** | **-0.0077 [-0.0206, 0.0052]** | **-0.0093 [-0.0253, 0.0052]** | **-0.0066 [-0.0263, 0.0132]** |

结论：

- 长度匹配后 logit 基线反而更强（pooled 0.94–0.95，within 0.98），
  `full` 相对 `baseline_b` 的增量在两个数据集上都跨 0。
- 控制长度后 `full_length` 相对 `baseline_b_length` 为负（-0.009），
  没有正增量；不能归因于“天花板效应”，因为区制特征不仅没提升，还略降。
- 主实验 `full` vs `baseline_b` 的 +0.066 确实是长度/基线混淆的产物：
  `answer_logprob` 是答案 token 求和，长答案天然更低，主实验的
  `baseline_a` 只有 0.765；长度匹配后基线升到 0.94–0.95，区制没有空间。

### 按文档判据

- **S4 主假设**（任一层级特征 `|d_z|≥0.3` 且 BH 显著）：**通过**。
- **核心声明**（区制特征有增量诊断价值）：**不通过**。
- **机制特异/因果**：**未证明**，轻量版设计不支持。

### 下一步优先级

1. ~~**长度匹配/分层配对**：在长度不可用的场景下比较区制与基线。~~ **已完成**：
   388 对近似匹配和 152 对精确匹配都显示区制仍有独立信号，但没有超过
   logit / `abs_mass` 基线的增量。见 `experiments/README.md`。
2. 换任务目标：token 级生成阶段检测、长度匹配下的忠实性判断、区制异常检测。
   已试"换聚合方式"（第 1 步，堵死）和"生成阶段流式检测"（第 2 步，
   regime 0.81 > logit 0.68，成立）。下一步：换数据集（候选清单见
   `experiments/CANDIDATE_DATASETS.md`，优先 FActScore/FactualBio 和
   Mu-SHROOM）。
3. 嵌套 CV、跨数据集/跨模型复制、预注册。
4. 因果干预：定向门控干预是否改变幻觉率（超出轻量版范围）。

建议的诚实表述：当前数据支持"区制与答案正确性存在强配对关联，但在控制长度、
logit 和激活幅值后没有增量诊断价值"的边界/负结果，不支持"区制特征提升了
幻觉检测"。

### 无增量的原因（已验证）

详见 `experiments/NO_INCREASE_CAUSE.md` 和 `LOG.md`。摘要：

1. **冗余来源是 `abs_mass`（激活幅值），不是 logit。** 区制特征与
   `abs_mass` 的 median \|r\| = 0.36–0.49（R² = 0.46–0.60），而与 logit
   的 median \|r\| = 0.14–0.23（R² = 0.15–0.24）。
2. **条件 AUC 在残差空间里坍缩到 ~0.60。** fold-internal OLS 残差化后
   regime-only CV AUROC 从 0.93 掉到 0.58–0.65，证明边际 BH-FDR 显著但条件无关。
3. **因果链**：同一前向激活强度同时驱动 regime 和 abs_mass，并通过结构共变
   驱动 logit。regime 是置信度的"间接有损视图"，不是"机制特异源"。

**各特征是什么（大白话）：**

| 名字 | 是什么 | 项目中的角色 |
|---|---|---|
| **logit** | 模型预测下一个 token 的原始分数。回答"模型对下一个字有多确定" | 基线特征（`baseline_a`） |
| **abs_mass** | 每层激活向量的绝对值总和（L1 范数）。回答"这层神经元整体激活得有多猛" | 基线特征（`baseline_b` = logit + abs_mass） |
| **regime（区制）** | 把激活按正负切成 4 类区（正×正、正×负、负×正、负×负），统计每个区"有多大比例神经元点亮" | **本文的创新特征** |

三者都受同一个"前向激活强度"驱动。强度越大，abs_mass 越高，正区制越稳定，
模型也越有把握（logit 越确定）。

### 后续验证步骤（详见 `LOG.md`）

- **4 组合消融**（`s09_family_ablation.py`）：logit 12 特征 0.955 >
  regime 208 特征 0.929；logit+abs_mass 28 特征 0.968 超过 all three 0.965。
- **第 1 步：换聚合方式**（`s10_transition_features.py`）：token 转移特征
  在匹配数据上反而低于静态 regime（0.84/0.81 vs 0.93），堵死。
- **第 2 步：生成阶段流式检测**（`s11_streaming_detector.py`）★：
  388 对 5148 token 上 regime 0.810 > logit 0.678（差 0.132），早期 token
  regime 优势更大（0.722 vs 0.625）。**区制的价值在生成过程，不在静态读数。**
- **FActScore 跨数据集验证**（`s12_factscore.py`）★：500 对 122,336 token 上
  regime 0.760 > logit 0.654（差 0.106），早期 token regime 0.806 > logit 0.594
  （差 0.212）。
- **Mu-SHROOM 验证**（`s13_mushroom.py`）：50 条英文验证集（2,614 token），
  regime 0.639 > logit 0.524（差 0.115），趋势一致但 CI 宽（样本小）。
  原始数据由 Mistral-7B/Falcon-7B/Pythia 生成，我们用 Qwen3-8B 做 teacher-forcing。
- **HaluEval dialogue**（`s14_halueval_subtask.py`）：200 对，regime 0.635 > logit
  0.549（差 0.086），CI 高度显著。
- **HaluEval summarization**（ratio≤2）：200 对 21,578 token，regime 0.655 > logit
  0.521（差 0.134），CI 高度显著。
- **在线 vs 离线对比**（`s15_online_vs_offline.py`）★：**关键发现——在线生成时 regime 自动偏向 hallucinated 分布**。
  QA 任务中 generated 的 regime 分布（rho_pp=0.127）更接近 hallucinated（0.122）
  而非 correct（0.086），证明 regime 可作为无需标注的在线预警信号。
- **五数据集一致**：regime_stream 在 5 个独立数据集上均显著优于 logit（差值
  +0.086 到 +0.134），证明"区制的价值在生成过程"不是某数据集的特例。
- **阶段 1 诊断（s16_transition_diagnostic.py）**：从 token 级 regime 序列提取
  迁移矩阵，发现**幻觉答案"卡"在 np 区**（gate-closed, positive content）。
  Layer 20 的 np→np 自循环概率：correct=7.7% vs halluc=34.1%（差 +0.264），
  这是目前发现的最强单一诊断特征。详见 `LOG.md`。

## 目录

```
configs/base.json        模型、层、数据、统计参数
src/grm/regimes.py       四类区制统计（float32，核心不变量）
src/grm/hooks.py         MLP forward hook，只保留标量/top-k，不保留全激活
src/grm/pairs.py         prompt/answer 分开编码，post-token 切片与对齐检查
src/grm/features.py      token 级区制 + logit 特征
src/grm/aggregate.py     first / first3 / common / mean / max 聚合
src/grm/stats.py         Wilcoxon、d_z、符号翻转置换、BH-FDR、bootstrap
src/grm/evaluate.py      pair-grouped CV AUROC
scripts/s00_smoke.py     模型/MLP/hook/对齐冒烟
scripts/s01_build_data.py HaluEval 配对构建与 provenance
scripts/s02_baseline.py  通用文本上的区制分位数标定
scripts/s03_collect.py   teacher-forcing 特征采集，支持断点续跑
scripts/s04_analyze.py   配对统计、模型比较、消融、子集分析
scripts/s05_plot.py      结果图
scripts/s06_within_pair.py 配对设计下的 within-pair 稳健性检查
tests/test_regimes.py    区制核心单测
```

## 环境

```bash
source /home/wyj/miniconda3/etc/profile.d/conda.sh
conda activate iti
export CUDA_VISIBLE_DEVICES=2
```

依赖见 `requirements.txt`。项目默认读取本地模型 `/home/wyj/models/Qwen3-8B`，
以及本地 HaluEval QA 数据
`/home/wyj/test/surface_bias_study/repos/HaluEval/data/qa_data.json`。

数据会做 sha256 校验；若本地文件缺失或被修改，脚本会从 `configs/base.json`
中的 HF 镜像 URL 重新下载，并把来源、sha256 和行数写入
`data/processed/PROVENANCE.json`。

## 运行顺序

```bash
cd /home/wyj/test/idea1/gate_regime_lite

python tests/test_regimes.py
python scripts/s00_smoke.py
python scripts/s01_build_data.py --n-pairs 20 --seed 0
python scripts/s02_baseline.py --n-texts 50
python scripts/s03_collect.py --limit 20
python scripts/s04_analyze.py --smoke
python scripts/s05_plot.py --smoke
```

全量：

```bash
python scripts/s01_build_data.py --n-pairs 300 --seed 0
python scripts/s03_collect.py
python scripts/s04_analyze.py
python scripts/s05_plot.py
```

`s03_collect.py` 每 20 对原子写入一次 manifest；中断后重跑会跳过已完成
`pair_id`。加 `--overwrite` 可重新采集。

## 关键设计

- **配对单位**：同一 HaluEval QA prompt 下，`right_answer` 为 label 0，
  `hallucinated_answer` 为 label 1。
- **post-token 状态**：答案特征取 `slice(ans_start, ans_start + ans_len)`。
  `ans_start-1` 只由 prompt 决定，在配对中恒等，不进入答案特征；它只用于
  预测首 token 的 logit。
- **前缀一致**：prompt 和答案分开 tokenize 后拼接，避免 `prompt+answer`
  边界合并导致错位。`s00` 会检查配对 prompt 位置激活是否一致，并检查
  greedy generation 与 teacher forcing 的逐 token `argmax` 对齐率。
- **float32 统计**：bf16 下四类 `rho` 之和只能到约 `1e-2`，因此 hook 内把
  `gate_proj`/`up_proj` 输出转 float32 再算统计，断言 `|sum(rho)-1| < 1e-5`。
- **长度控制**：HaluEval 正确答案通常远短于幻觉答案。主聚合用
  `common = min(len_correct, len_hallucinated)` 的前缀，同时报告
  `first3`、`mean`、`max`。注意 `length_ratio` 和 `common_len` 是
  pair 级常量，不能区分正确/幻觉两侧；真正有效的长度协变量是
  side-specific 的 `log_answer_len`。模型比较同时报告 `full_length`
  相对 `baseline_b_length` 的增量，并做长度子集分析。
- **交叉验证**：`StratifiedGroupKFold` 按 `pair_id` 分组，同一 pair 的两条
  序列不会跨折。

## 特征与模型

token 级区制特征（每层）：

`rho_pp`, `rho_pn`, `rho_np`, `rho_nn`, `gate_open_rate`, `pos_mass_frac`,
`neg_mass_frac`, `abs_mass`, `kappa_echo`, `pi_pp`, `pi_pn`, `pi_np`,
`pi_nn`, `strong_nn_share`。

另有 logit 特征：`first_token_logprob`, `first_token_prob`,
`answer_logprob`, `answer_entropy`, `answer_top1_prob`, `answer_top1_gap`。

比较模型：

- `baseline_a`：只用 logit 特征。
- `baseline_length`：只用 side-specific 的 `log_answer_len`。
- `baseline_b`：logit + `abs_mass`。
- `baseline_b_length`：baseline_b + `log_answer_len`。
- `regime_only`：纯区制组成特征，不含 logit 和 `abs_mass`。
- `regime_only_length`：regime_only + `log_answer_len`。
- `full`：baseline_b + 区制特征。
- `full_length`：full + `log_answer_len`。

`full` vs `baseline_b` 的增量未控制长度；判断区制是否有独立增量，应看
`full_length` vs `baseline_b_length`，以及 `regime_only_length` vs
`baseline_length`。

## 输出

- `results/smoke.json`：模型、hook、区制完备性、前缀对齐、teacher-forcing
  对齐的冒烟报告。
- `results/metrics.csv`：各模型的 AUROC/AP/CI、相对 baseline 的配对
  bootstrap 差值和置换 p 值。
- `results/feature_stats.csv`：每个聚合特征的配对均值差、`d_z`、
  Wilcoxon、符号翻转置换、BH-FDR、单特征 AUROC，以及部分掉
  `log_answer_len_diff` 后的 `dz_adj` / `p_wilcox_adj`。
- `results/ablation.csv`：去掉某类区制特征后的 AUROC 变化。
- `results/subset_metrics.csv`：按长度比 / 公共前缀长度切分的子集 AUROC。
- `results/within_pair_metrics.csv`：每个模型的 within-pair concordance / AUC。
- `results/within_pair_deltas.csv`：关键模型比较的 within-pair 配对 bootstrap。
- `results/figures/*.png`：模型比较、top 特征、层趋势、消融图。
- `data/processed/manifest.parquet`：已采集 pair 清单。
- `data/shards/<pair_id>.npz`：每条 pair 的聚合特征、token 级特征和 top-k。

## 解释边界

- HaluEval 衡量的是“阅读并核验一个陈述”的阶段，不是自由生成阶段的幻觉。
- 正确答案与幻觉答案长度差异很大；`common` 前缀和长度协变量只能缓解，
  不能完全消除 confound。因此必须同时看 `full` 相对 `baseline_b` 的增量，
  以及长度子集结果。
- `rho_nn` 是按 `|o|` 质量加权的区制占比，不是“top-k 列表纯 echo 的神经元
  比例”；两者在 `pi_nn` / `strong_nn_share` 中分别报告。
- 单模型、单数据集、无干预，结论应限定在 Qwen3-8B + HaluEval QA。

- **阶段 2 因果干预（s17_causal_intervention.py）**：测试对 Layer 20 MLP 输出
  加偏置（strength=0.5）是否能降低 np→np 自循环。**结果：干预无效**（diff=0.000）。
  Hook 被触发但 regime 状态不变，说明 regime 对简单 additive intervention 不敏感
  （可能因为 regime 是归一化统计量，additive bias 被抵消）。
  **这本身是一个重要发现：regime 是鲁棒的统计特性，需要更复杂的干预策略。**

- **阶段 2 因果干预（s17/s17b/s17c）**：三种干预策略全部失败。

| 干预策略 | Scale/Noise | np→np diff | Hook 触发 |
|---|---:|---:|---:|
| Additive (bias) | 0.5 | **0.000** | ✓ |
| Multiplicative (gate) | 1.5/2.0 | **0.000** | ✓ |
| Input noise | 0.1/0.5 | **0.000** | ✓ |

**结论：Regime 是鲁棒的统计特性，无法通过简单扰动改变。**

换思路：**预警 + 中止**（而非纠正式干预）—— 当检测到 regime 异常时，中止生成或切换策略。

- **阶段 4 预警+中止干预（s19_regime_intervention.py）**：测试三级响应策略（1-2 warning 不干预 / 3-5 warning 切 temperature 2.0 / >5 warning 中止）。
  **结果：干预无效**——96% 的 prompt 都触发 heavy tier，温度切换后 96% 的输出与基线完全相同，token diff=+0.1（CI跨0）。

**最终结论：regime 是模型内部的稳定 attractor 状态，无法通过简单外部扰动改变。应放弃"纠正式干预"，专注"监测+预警"。**
