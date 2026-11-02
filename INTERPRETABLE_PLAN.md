# 幻觉可解释性分析方案

> 目标：不仅检测幻觉，还要解释"为什么产生幻觉"。
> 四个分析层级，从表层到深层逐步深入。

***

## 框架总览

```
┌─────────────────────────────────────────────────────────┐
│  L4: 因果推断 (Causal Inference)                        │
│    Granger 因果、中介效应分析、do-calculus 干预            │
│    → 回答：regime 是幻觉的原因还是结果？                  │
├─────────────────────────────────────────────────────────┤
│  L3: MLP/知识层 (MLP & Knowledge)                       │
│    gate/open_rate、np regime、神经元稀疏性、知识检索异常   │
│    → 回答：MLP 在幻觉时如何工作？                         │
├─────────────────────────────────────────────────────────┤
│  L2: 嵌入层 (Embedding)                                 │
│    隐藏状态轨迹、语义漂移、token 余弦相似度               │
│    → 回答：幻觉时语义空间发生了什么变化？                  │
├─────────────────────────────────────────────────────────┤
│  L1: 注意力层 (Attention)                               │
│    注意力熵、头活动模式、注意力流向                        │
│    → 回答：幻觉时注意力分布有何异常？                      │
└─────────────────────────────────────────────────────────┘
         ↓ 逐层向下追溯因果链
    最终输出：可解释的幻觉原因报告
```

***

## L1: 注意力层分析

### 分析指标

| 指标                             | 定义                                  | 预期发现                 |
| ------------------------------ | ----------------------------------- | -------------------- |
| **注意力熵**                       | H(attention\_weights) = -Σ p log(p) | 幻觉时熵更高 → 注意力分散       |
| **注意力焦点**                      | prompt\_mass vs answer\_mass 比例     | 幻觉时过度关注 prompt（反复读题） |
| **Head 活动模式**                  | 哪些 head 最集中/最分散                     | 特定 head 在幻觉时异常激活     |
| **Self-attention ratio**       | token i 对 token i-1 的注意力            | 幻觉时自循环比例高 → 重复生成     |
| **Cross-layer attention flow** | 层间注意力传递效率                           | 幻觉时高层注意力退化           |

### 可解释性问题

1. **幻觉时注意力是否更分散？** → 如果 entropy\_hall > entropy\_corr，说明模型在"迷茫"
2. **幻觉时是否过度依赖 prompt？** → 如果 prompt\_mass\_hall > prompt\_mass\_corr，说明模型没有"想出来"而是在"复读"
3. **是否有特定的"幻觉 head"？** → 某些 head 在幻觉时持续激活，可能是"编造器"

### 初步结果（3 个案例）

```
Per-prompt average attention entropy (L0-L35):
  What is the capital: corr=0.471  hall=0.535  diff=+0.064
  Who wrote Hamlet:    corr=0.398  hall=0.498  diff=+0.100
  What year WW2 ended: corr=0.492  hall=0.565  diff=+0.073

→ 幻觉时注意力熵平均高 +0.079（约 14% 增加）
→ 但差异较小，需要更大样本验证
```

### 下一步

- 在全量 10,000 对上计算注意力熵差异
- 识别"幻觉特异性 head"（在幻觉时显著活跃但正确时不活跃的 head）
- 可视化注意力热图（correct vs halluc 对比）

***

## L2: 嵌入层分析

### 分析指标

| 指标                                   | 定义                          | 预期发现               |
| ------------------------------------ | --------------------------- | ------------------ |
| **Token-to-token cosine similarity** | cos(h\_t, h\_{t+1})         | 幻觉时相似度更高 → 语义停滞/重复 |
| **Hidden norm trajectory**           | \|h\_t\| across tokens      | 幻觉时 norm 变化异常      |
| **Semantic drift**                   | 1 - cos(h\_first, h\_last)  | 幻觉时漂移更大或更小         |
| **Representation stability**         | norm variance across tokens | 幻觉时表示不稳定           |

### 可解释性问题

1. **幻觉时语义是否"卡住"了？** → 如果 token-to-token cosine sim 接近 1，说明连续 token 的语义几乎相同
2. **幻觉时 hidden state 是否发散？** → norm 急剧增大可能表示模型进入"放大模式"
3. **起点和终点的语义距离？** → 正确答案的起点（prompt 末尾）和终点（答案末尾）语义应该相关；幻觉答案可能漂移

### 初步结果（3 个案例）

```
Token-to-token cosine similarity:
  correct 'Paris':              N/A (1 token)
  halluc 'London is the capita...': 0.867  ← 高相似度 = 语义停滞
  correct 'William Shakespeare':  0.457
  halluc 'Hamlet was written by...': 0.777  ← 高相似度
  correct '1945':                 N/A (1 token)
  halluc 'World War 2 ended in...': ~0.8?

→ 幻觉答案的 token 间余弦相似度显著更高
→ 解释：模型在"重复模式"中生成，语义变化缓慢
```

### 下一步

- 全量 10,000 对上的语义漂移统计
- 分析 drift 与 regime 的关系（regime 异常 → 语义停滞？）
- 可视化：t-SNE/UMAP 投影 hidden states，看正确/幻觉答案是否在语义空间分离

***

## L3: MLP/知识层分析

### 分析指标

| 指标                                | 定义                                | 预期发现                      |
| --------------------------------- | --------------------------------- | ------------------------- |
| **Gate open rate**                | fraction of gate\_proj > 0        | 幻觉时 gate\_open 更低 → 信息流受阻 |
| **np\_regime\_ratio**             | fraction of (gate≤0 & up>0)       | 幻觉时 np 比例更高               |
| **abs\_mass trajectory**          | \|gate\_proj\| across tokens      | 幻觉时 mass 变化趋势             |
| **Neuron sparsity**               | fraction of near-zero activations | 幻觉时神经元更"死"                |
| **Layer-wise activation profile** | 每层的激活统计                           | 找出"异常层"                   |

### 可解释性问题

1. **MLP 在幻觉时是否进入"低功耗模式"？** → gate\_open 降低 → 更多神经元被抑制
2. **知识检索是否失败？** → 如果 np regime 高，说明模型在尝试生成但门关闭 → "有话说不出来"
3. **是否存在"异常神经元群体"？** → 某些神经元在幻觉时持续激活，可能是"编造神经元"

### 初步结果（3 个案例）

```
MLP Activation Analysis (Layer 20, example):
  correct 'Paris':             gate_open=0.261  np_regime=0.366  abs_mass=0.626
  halluc 'London is the cap..': gate_open=0.276  np_regime=0.363  abs_mass=0.629

  correct 'William Shake.':     gate_open=0.267  np_regime=0.362  abs_mass=0.639
  halluc 'Hamlet was written..': gate_open=0.266  np_regime=0.364  abs_mass=0.658

→ 单点激活统计差异不大
→ 关键差异在于"迁移动态"（regime transitions），不是静态值
→ 这解释了为什么静态分类中 regime 无增量，但迁移矩阵有诊断价值
```

### 下一步

- 全量分析各层的 gate\_open\_rate 和 np\_regime\_ratio 差异
- 识别"异常层"（halluc 与 corr 差异最大的层）
- 分析 abs\_mass trajectory 的斜率（halluc 时是否逐渐衰减？）

***

## L4: 因果推断

### 方法 1: Granger 因果检验

**问题：** regime 变化是否"领先于"幻觉生成？

```
检验方法：
  1. 对每个 pair，记录 regime 序列 R = [r_1, r_2, ..., r_T]
  2. 记录幻觉指示 H = [0, 0, ..., 1, 1, ...]（从第一个幻觉 token 开始为 1）
  3. Granger 因果：用 R 的过去值能否预测 H 的当前值？
  4. 如果 regime 领先于幻觉，说明 regime 可能是原因
  5. 如果 regime 滞后于幻觉，说明 regime 是结果
```

### 方法 2: 中介效应分析

**问题：** attention → regime → hallucination 的因果链是否成立？

```
结构方程：
  A ← U_A        (attention 由未观测因素 U_A 决定)
  R ← αA + U_R   (regime 受 attention 影响)
  H ← βR + γA + U_H  (幻觉受 regime 和 attention 共同影响)

中介效应 = β * α   (attention 通过 regime 影响幻觉的间接效应)
直接效应 = γ       (attention 对幻觉的直接效应)

如果中介效应显著，说明 regime 是 attention 和幻觉之间的机制
```

### 方法 3: Do-calculus 干预

**问题：** 如果我们固定 regime 状态，幻觉率是否变化？

```
由于 regime 是鲁棒不变量（已验证），直接干预不可行。
替代方案：
  1. 条件干预：选择 regime 相同的 pair，比较幻觉率
  2. 反事实分析：如果 correct 答案在 regime 上与 halluc 相同，它会被判定为幻觉吗？
```

### 方法 4: 特征重要性 +  SHAP

**问题：** 哪些 L1-L3 特征对幻觉预测最重要？

```
方法：
  1. 训练一个分类器（regime + attention + embedding features → hallucination）
  2. 计算 SHAP values，找出最重要的特征
  3. 如果 regime 特征的重要性 > attention 特征，说明 regime 是主要机制
  4. 如果 attention 特征更重要，说明幻觉的根源在注意力分配
```

***

## 实施计划

### 阶段 1：数据收集（已完成部分）

- [x] regime 特征（s18，10,000 对）
- [ ] 注意力特征（s20，待全量）
- [ ] 嵌入特征（s20，待全量）
- [ ] MLP 激活特征（s20，待全量）

### 阶段 2：单层分析

- [ ] L1 注意力熵差异的全量统计
- [ ] L2 语义漂移的全量统计
- [ ] L3 MLP 激活差异的全量统计
- [ ] 识别"异常层"和"异常 head"

### 阶段 3：跨层因果推断

- [ ] Granger 因果检验（regime vs attention timing）
- [ ] 中介效应分析（attention → regime → hallucination）
- [ ] SHAP 特征重要性分析

### 阶段 4：机制解释

- [ ] 构建"幻觉成因画像"：每个 pair 的 regime + attention + embedding 模式
- [ ] 聚类分析：是否存在多种幻觉类型（不同机制导致）？
- [ ] 可解释报告生成：针对每个预测的幻觉，输出原因分析

***

## 预期输出

### 给导师的汇报材料

1. **一张图**：四个层级的分析结果汇总（attention entropy、semantic drift、MLP activation、regime transition）
2. **一个机制假设**：基于数据提出的"幻觉产生的因果链"
3. **一组证据**：每个假设的数据支撑
4. **一份报告模板**：针对单个问题-答案对的可解释性报告

### 论文贡献

1. **方法学**：多层面可解释性分析框架
2. **发现**：regime 是幻觉的"症状"而非"原因"，attention 分散 + 语义停滞是更早的征兆
3. **应用**：基于多层面信号的幻觉预警系统

![](data:image/png;base64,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)
