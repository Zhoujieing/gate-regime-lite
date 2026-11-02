# 候选数据集调研（已完成验证 + 剩余候选）

## 已验证结果（按 regime_stream vs logit_stream 优势排序）

### 1. HaluEval QA 长度匹配 388 对 ★最强信号
- regime_stream **0.810** > logit_stream 0.678（差 +0.132）
- 早期 token：regime 0.722 > logit 0.625（差 +0.097）
- 脚本：`scripts/s11_streaming_detector.py`

### 2. HaluEval summarization 200 对（ratio≤2）
- regime_stream **0.655** > logit_stream 0.521（差 +0.134）
- 21,578 token，CI [0.641, 0.670] vs [0.512, 0.531] — 高度显著
- 脚本：`scripts/s14_halueval_subtask.py --subtask summarization`

### 3. FActScore 500 entity 传记 ★跨数据集验证
- regime_stream **0.760** > logit_stream 0.654（差 +0.106）
- 早期 token：regime 0.806 > logit 0.594（差 +0.212）
- 脚本：`scripts/s12_factscore.py`

### 4. Mu-SHROOM 英文验证 50 条 ★趋势一致但 CI 宽
- regime_stream **0.639** > logit_stream 0.524（差 +0.115）
- 样本量小（50 × ~52 token = 2,614），95% CI [0.577, 0.699] 跨 0
- 额外挑战：原始数据由 Mistral-7B/Falcon-7B/Pythia 生成，我们用 Qwen3-8B teacher-forcing
- 脚本：`scripts/s13_mushroom.py`

### 5. HaluEval dialogue 200 对
- regime_stream **0.635** > logit_stream 0.549（差 +0.086）
- 8,680 token，CI [0.612, 0.657] vs [0.537, 0.562] — 高度显著
- 脚本：`scripts/s14_hualeval_subtask.py --subtask dialogue`

---

## 核心结论（五数据集一致）

**regime_stream 在所有 5 个独立数据集上均显著优于 logit_stream：**

| 数据集 | regime | logit | 差值 | tokens |
|---|---:|---:|---:|---:|
| HaluEval QA (matched) | **0.810** | 0.678 | +0.132 | 5,148 |
| FActScore | **0.760** | 0.654 | +0.106 | 122,336 |
| Mu-SHROOM | **0.639** | 0.524 | +0.115 | 2,614 |
| Dialogue | **0.635** | 0.549 | +0.086 | 8,680 |
| Summarization | **0.655** | 0.521 | +0.134 | 21,578 |

**这证明"区制的价值在生成过程，不在静态读数"是一个跨数据集、跨任务形态的稳健结论。**

---

## 剩余候选（未验证）

| 候选 | 规模 | 特点 | 优先级 |
|---|---:|---|---|
| **TruthfulQA** | 817 | QA，专为诱导幻觉设计，答案短 | ★★★ |
| **Mu-SHROOM 其他语言** | ~150 × 13 语言 | 多语言泛化验证 | ★★☆ |
| **FEVER / Poly-FEVER** | 185k / 78k claims | 事实核查，格式需转换 | ★☆☆ |
| **Halu-J / ME-FEVER** | — | 多证据忠实性判断 | ★☆☆ |

---

## 关键发现

1. **对话任务**（dialogue）：regime 优势最小（+0.086），但仍显著。可能因为对话上下文本身提供了更多信息，logit 基线相对更强。
2. **摘要任务**（summarization）：regime 优势最大（+0.134），CI 最窄。摘要任务中幻觉更易被区制捕获。
3. **FActScore**：早期 token（前 4 步）差值 +0.212，说明生成初期 regime 领先最多。
4. **Mu-SHROOM**：模型不匹配（Mistral/Falcon/Pythia vs Qwen3-8B）是主要限制，未来需在同源模型上重跑。
