> 修复状态（2026-11-02）：以下为历史记录，含已撤回的算法与机制结论。当前口径以 README.md、REPORT_EVIDENCE.md 和 REPAIR_REPORT.md 为准；旧数值不是 v2 复验结果。

# 无增量原因分析

通过 R1（共线性）和 R2（残差化 CV）两个 CPU 验证脚本对三个数据集（主实验 300 对、长度匹配 388 对、精确匹配 152 对）做完整诊断，得到以下结论。

## R1：冗余来自 `abs_mass`（激活幅值），不是 logit

| 数据集 | 参考块 | median \|r\| | p90 \|r\| | max \|r\| | median R² | p90 R² |
|---|---|---:|---:|---:|---:|---:|
| main 300 | `answer_logprob`（logit） | 0.141 | 0.324 | 0.384 | 0.150 | 1.000 |
| main 300 | 其他 logit feats | 0.244 | 0.358 | 0.451 | 0.150 | 1.000 |
| main 300 | **`abs_mass`** | **0.364** | **0.739** | **0.800** | **0.465** | **1.000** |
| main 300 | `log_answer_len_diff` | 0.124 | 0.331 | 0.453 | 0.036 | 1.000 |
| length_matched 388 | `answer_logprob` | 0.177 | 0.321 | 0.448 | 0.167 | 1.000 |
| length_matched 388 | 其他 logit feats | 0.260 | 0.405 | 0.445 | 0.167 | 1.000 |
| length_matched 388 | **`abs_mass`** | **0.461** | **0.807** | **0.866** | **0.515** | **1.000** |
| length_matched 388 | `log_answer_len_diff` | 0.055 | 0.143 | 0.243 | 0.011 | 1.000 |
| length_exact 152 | `answer_logprob` | 0.229 | 0.368 | 0.472 | 0.241 | 1.000 |
| length_exact 152 | 其他 logit feats | 0.323 | 0.450 | 0.505 | 0.241 | 1.000 |
| length_exact 152 | **`abs_mass`** | **0.488** | **0.808** | **0.878** | **0.600** | **1.000** |

读法：

- **logit 相关度低**：median \|r\| ≈ 0.14–0.23，median R² ≈ 0.15–0.24。说明 regime 的配对差异并不主要由 logit 解释。
- **`abs_mass` 相关度高**：median \|r\| ≈ 0.36–0.49，median R² ≈ 0.46–0.60。激活幅值和 regime 状态之间存在**结构性共变**：激活越稳定（abs_mass 越高），正区制越集中（rho_pp 越高），两者都反映同一底层"置信度"状态。
- **长度不是冗余来源**：main 上 log_answer_len_diff 的 median \|r\| = 0.124、R² = 0.036；length_matched 上更是 0.055 / 0.011。这解释了为何残差化去掉 `log_answer_len` 几乎不影响 AUROC。

结论：**冗余主要来自 `abs_mass`，不是 logit**。`baseline_b` 用 logit + `abs_mass` 已经覆盖了 regime 的大部分信号。

## R2：条件 AUROC 在残余空间中趋近噪声

fold-internal 残差化（训练 fold 内 OLS，避免泄漏）后分类器的 CV AUROC：

| 数据集 | 参考 baseline | partial out len | partial out logit | partial out b+len |
|---|---:|---:|---:|---:|
| main 300 | 0.9220 | **0.7242** | 0.8477 | 0.5892 |
| length_matched 388 | 0.9292 | 0.9293 | **0.6560** | **0.6010** |
| length_exact 152 | 0.9254 | 0.9240 | **0.6499** | **0.5900** |

关键读法：

- **主实验** partial out len 后 AUC 从 0.922 降到 0.724：说明主实验里 regime 配对差异有很大一块是"长度 + 激活"耦合的伪影（这与主实验 94% pair 幻觉更长一致）。
- **长度匹配集** partial out len 后 AUC 几乎不变（0.929 → 0.929）：设计控制消除了长度伪影。
- **长度匹配集 partial out logit 后** AUC 从 0.929 降到 0.656：即便只去掉 logit，余下的 regime 信号也只有 ~0.66，已经接近噪声边界。
- **partial out baseline_b+len 后** AUC 在两个匹配数据集上都掉到 0.58–0.60：在 logit + abs_mass + 长度的联合残差空间里，region features 几乎**没有可分类的信息**（pooled AUC 约等于 0.5–0.6，CI 跨 0）。

这一结论与 R1 一致：region 信号的边际显著（通过 BH-FDR）是**真实存在的**，但在 logit + abs_mass 的联合调节后，边际效应被"吸收"，残差不再包含足够信号来驱动分类。

## R3：Token 级分析——区制在 token 层面有补充信号，但聚合后丢失

从已有 npz 分片提取每 token 的 regime 状态（无需重新 GPU 跑模型），对比三种 token 特征：

| 数据集 | 模型 | token AUC | 对齐 concordance | answer_auc（token 均值） |
|---|---|---:|---:|---:|
| main 300 | regime_tok（仅 regime） | 0.8994 | 0.8970 | 0.9712 |
| main 300 | logit_tok（仅 4 个 logit） | 0.6059 | 0.6115 | 0.7188 |
| main 300 | regime+logit_tok | 0.9018 | 0.9035 | 0.9758 |
| matched 388 | regime_tok | 0.8203 | 0.8269 | 0.9369 |
| matched 388 | logit_tok | 0.7658 | 0.7764 | 0.9472 |
| matched 388 | regime+logit_tok | 0.8539 | 0.8591 | 0.9622 |
| exact 152 | regime_tok | 0.8025 | 0.8187 | 0.9312 |
| exact 152 | logit_tok | 0.7534 | 0.7879 | 0.9267 |
| exact 152 | regime+logit_tok | 0.8367 | 0.8615 | 0.9538 |

注："answer_auc（token 均值）"指将每 token 预测值**简单算术平均**作为答案级预测的 AUC；这是 token 信号的"理论上限"，不是实际分类器结果。

关键发现：

1. **Token 级 regime concordance 略高于 logit**（matched 0.827 vs 0.776）。这意味着 regime 在**同一 token 位置**的判别力比 logit 更细，确实测到了 logit 没覆盖到的东西。
2. **但 token-level pooled AUC 并没有超越 logit_tok 很多**（matched 0.820 vs 0.766），且 regime+logit 的组合仅比单独 regime 提升 3.4 pp，比单独 logit 提升 8.8 pp——说明**logit 才是主力，regime 是次要补充**。
3. **Token 均值的 answer_auc 在 matched 上 regime 仍不如 logit**（0.937 vs 0.947）：简单平均抹掉了 regime 的 token 结构细节，反而比 logit 的累积结构损失更多。
4. **Token 级 regime+logit 的 answer_auc（0.962）仍低于 baseline_b（0.968）**：说明即便把 regime 和 logit 都保留到 token 级别再平均，也不如 baseline_b 直接在答案级别聚合 logit 来的强。

## 因果链总结

```
"真实问题类型"
    ↓
  [前向激活强度] ──────────────────────────────────────┐
    ↓                                                 │
  [regime 特征]          [abs_mass 特征]              │
    └───────→ 高度共变 ───────────────────────────────┘
    ↓
  [logit 分布（下一步 token 概率）]        ← regime 与 abs_mass 的结构共变
    └──────────────────────────────────────────────→ 解释了 regime 配对差异
```

- regime 信号和 logit 信号都受同一个"激活强度"驱动。`abs_mass` 是这个驱动的**直接度量**，所以它把 regime 的特征信息大部分吸收掉了。
- 去掉 `abs_mass` 后，regime 的残差信号还能给到 ~0.65 AUC（matched），但**远不及 baseline_a** 的 0.955，证明 logit 本身是更强的信号。
- 因此：**区制不是"机制特异"的诊断源，而是置信度/惊讶度的间接有损视图**。其边际显著是真实的，但条件无关（给定 logit + abs_mass 后不再提供新信息）。

## 文件

- `results/residual_auc.csv`、`results/redundancy_correlation.csv`：主实验残差化 + 共线性结果
- `experiments/length_matched/results/residual_auc.csv` 等：同
- `scripts/s07_redundancy.py`：R1/R2 脚本
- `scripts/s08_token.py`：R3 脚本
