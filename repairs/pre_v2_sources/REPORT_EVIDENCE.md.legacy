# regime 作为幻觉预警信号 — 实验证据汇总

> 供导师汇报使用。所有实验均在 Qwen3-8B 上进行，主数据集为 HaluEval QA（10,000 条）。

---

## 一、核心结论

**regime 特征是可靠的幻觉预警信号，但不适合直接干预。**

| 维度 | 结论 |
|---|---|
| 离线分析 | ✓ 强信号（AUC 0.84，FPR 1.8%，Prec 97.5%） |
| 在线预警 | ✓ 无需标注即可使用（生成时 regime 自动偏向幻觉分布） |
| 直接干预 | ✗ 所有 6 种干预策略均无效（regime 是鲁棒不变量） |
| 组合使用 | ✓ regime + logit 组合 AUC 最高（FActScore 0.842） |

---

## 二、证据清单

### 证据 1：静态答案级分类（主实验，300 对）

| 模型 | AUROC | 95% CI | 说明 |
|---|---:|---|---|
| baseline_a（仅 logit） | 0.7648 | [0.7312, 0.7995] | 弱信号 |
| baseline_length（仅长度） | 0.9394 | [0.9183, 0.9585] | 长度是强混淆因素 |
| baseline_b（logit + abs_mass） | 0.8671 | [0.8387, 0.8932] | 激活幅值是主要信号 |
| **regime_only** | **0.9220** | — | regime 本身是真实信号 |
| full（baseline_b + regime） | 0.9329 | — | 但控制长度后增量=−0.003(CI跨0) |

**结论**：regime 有独立信号，但被 `abs_mass`（激活幅值）解释。

---

### 证据 2：长度匹配复验（388 对 + 152 对）

| 模型 | 388 对 pooled | 388 对 within | 152 对 pooled | 152 对 within |
|---|---:|---:|---:|---:|
| baseline_length（仅长度） | **0.523** | 0.598 | **0.500** | 0.500 |
| regime_only | 0.929 | **0.961** | 0.925 | **0.980** |
| full vs baseline_b 增量 | −0.003 | −0.005 | +0.003 | −0.007 |

**结论**：长度信号已消除（AUC≈0.5），regime 仍有独立信号，但无增量。

---

### 证据 3：★ 生成阶段流式检测（5 个独立数据集）

| 数据集 | regime_stream | logit_stream | **差值** | Token 数 |
|---|---:|---:|---:|---:|
| HaluEval QA 388 对 | **0.810** | 0.678 | **+0.132** | 5,148 |
| FActScore 500 对 | **0.760** | 0.654 | **+0.106** | 122,336 |
| Mu-SHROOM 50 条 | **0.639** | 0.524 | **+0.115** | 2,614 |
| HaluEval Dialogue 200 对 | **0.635** | 0.549 | **+0.086** | 8,680 |
| HaluEval Summarization 200 对 | **0.655** | 0.521 | **+0.134** | 21,578 |

**regime + logit 组合（FActScore）：AUC = 0.842**

**结论**：在所有 5 个独立数据集上，regime 一致显著优于 logit（差 +0.086~+0.134）。这是 regime 价值的核心证据。

---

### 证据 4：★ 全量 HaluEval QA 预警监测（10,000 对）

#### AUC 对比
- **AUC(warning_count) = 0.843**（优于 np_self_loop 的 0.793）
- AUC(regime_stuck) = 0.680

#### warning_count ≥ T 分类性能
| 阈值 | TPR(hall) | FPR(correct) | Prec(hall) | F1 |
|---|---:|---:|---:|---:|
| ≥ 1 | **70.0%** | **1.8%** | **97.5%** | **0.815** |
| ≥ 2 | 63.7% | 1.3% | 98.0% | 0.772 |
| ≥ 3 | 57.6% | 1.0% | 98.3% | 0.726 |

#### Within-pair delta（10,000 对配对）
- np_loop diff = **+0.335** CI=[0.328, 0.343]，t=88.7，p<<1e-10
- warn diff = **+6.2**
- 69.0% 的 pair 中 hallucinated 的 np_loop > correct
- 69.5% 的 pair 中 hallucinated 的 warning_count > correct

#### 分布对比
| | np_loop mean | np_loop median | warn mean | warn≥1 比例 |
|---|---:|---:|---:|---:|
| Correct | 0.118 | 0.000 | 0.1 | **1.8%** |
| Hallucinated | 0.453 | 0.500 | 6.3 | **70.0%** |

**结论**：warning_count ≥ 1 作为预警阈值，FPR 仅 1.8%，TPR 70%，Prec 97.5%。信号极强且稳定。

---

### 证据 5：迁移矩阵诊断

| Layer | KL(correct\|\|halluc) | 最诊断迁移 | Correct P | Halluc P | 差值 |
|---|---:|---|---:|---:|---:|
| **20** | **0.1060** | **np→np** | 7.7% | **34.1%** | **+0.264** |
| **28** | **0.1412** | **np→np** | 46.6% | **56.6%** | **+0.100** |

**结论**：幻觉答案"卡"在 np 区（门关闭+正内容）。Layer 20 np→np 自循环是最强单一诊断特征。

---

### 证据 6：★ 在线生成时 regime 自动偏向 hallucinated 分布

| 任务 | regime AUC（teacher-forcing） | logit AUC | 差值 |
|---|---:|---:|---:|
| QA 100 对 | **0.877** | 0.594 | **+0.283** |
| Dialogue 100 对 | **0.624** | 0.553 | **+0.071** |

rho_pp 分布：gen(0.127) > halluc(0.122) >> correct(0.086)

**结论**：regime 可在**无需标注**的情况下作为在线预警信号使用。

---

### 证据 7：干预实验（6 种策略全部失败）

| 策略 | 参数 | np_loop 变化 | 结论 |
|---|---|---:|---|
| Additive bias | +0.5 | 0.000 | 无效 |
| Multiplicative gate | ×1.5 | 0.000 | 无效 |
| Multiplicative gate | ×2.0 | 0.000 | 无效 |
| Input noise | 0.1 std | 0.000 | 无效 |
| Input noise | 0.5 std | 0.000 | 无效 |
| Temperature switch | T: 1.0→2.0 | token_diff=+0.1 (CI跨0) | 无效 |

**结论**：regime 是鲁棒不变量，不可通过简单扰动改变。

---

## 三、最终建议

### 可行方案：预警 + 离线分析
1. **离线分析**：生成完成后，计算 regime 轨迹，若 warning_count ≥ 1 则标记该答案为"低置信度"
2. **在线预警**：生成过程中实时监测 regime，检测到异常时提示用户（不改变生成结果）
3. **组合使用**：regime + logit 组合 AUC 最高（FActScore 0.842）

### 不可行方案：直接干预
- 所有 6 种干预策略（additive/multiplicative/noise/temperature）均无效
- regime 是鲁棒统计特性，无法通过外部扰动改变

---

## 四、数据与图表位置

| 类型 | 路径 |
|---|---|
| 全量预警监测数据 | `experiments/regime_monitor/results/monitor_results.csv`（20,000 行） |
| 流式检测数据 | `experiments/*/results/streaming_tokens.csv` |
| 迁移矩阵诊断 | `experiments/length_matched/results/transition_diagnostic.csv` |
| 预警分布图 | `experiments/regime_monitor/results/fig/`（4 张图） |
| 干预实验数据 | `experiments/causal_intervention/results/`、`experiments/regime_intervention/results/` |

---

## 附录：门控模式分析

### 触发预警的幻觉答案的门控状态

#### 数学定义

np regime = (g ≤ 0) AND (v > 0)
- g = W_gate × h：门控信号，g ≤ 0 → SwiGLU 门关闭
- v = W_up × h：内容信号，v > 0 → 正内容
- o = SiLU(g) × v ≈ 0：输出被完全阻断

**物理含义**：MLP 层大部分激活被"关门"，信息流受阻，模型进入"半休眠"状态。

#### 四种门控模式（10,000 对）

| 模式 | 占比 | halluc np_loop | correct np_loop | halluc tokens | 解释 |
|---|---:|---:|---:|---:|---|
| **A: hall_only_stuck** | **57.3%** | 0.604 | 0.000 | 17 | 标准幻觉：门关闭，信息流受阻 |
| B: both_stuck | 13.8% | 0.642 | 0.699 | 17 | 长答案通病，非特异性 |
| C: both_free | 19.3% | 0.000 | 0.000 | 11 | 短答案，预警失效 |
| D: correct_stuck | 2.1% | 0.012 | 0.670 | 12 | 反向异常 |

#### ★ 关键发现：预警效果强烈依赖答案长度

| halluc 长度 | n 对 | TPR | FPR |
|---|---:|---:|---:|
| ≤ 3 token | 97 | **0%** | 0.0% |
| 4-5 token | 190 | **0%** | 0.0% |
| 7-9 token | 1,635 | **0%** | 1.3% |
| **11-14 token** | 2,313 | **95.8%** | **1.4%** |
| **16-19 token** | 1,602 | **98.7%** | **2.2%** |
| **≥ 21 token** | 2,383 | **99.8%** | **2.3%** |

**结论：预警在短答案（≤10 token）上完全失效，在长答案（≥11 token）上效果极佳。**

#### 因果机制假设

```
模型遇到不知道的问题
    ↓
需要编造内容
    ↓
MLP 层进入"低功耗模式"：g→负（门关），v→正（尝试生成正向陈述）
    ↓
np regime 主导（门关闭+正内容）
    ↓
连续多个 token 保持门关闭状态（高 np→np 自循环）
    ↓
生成内容缺乏实质性信息，陷入重复/编造 → 幻觉
```

**与 correct 答案的对比**：
- 正确答案需要活跃的 MLP 计算 → pp/pn regime 更多 → np_self_loop 低
- 正确答案的门频繁开合（动态迁移）→ 信息流畅通

