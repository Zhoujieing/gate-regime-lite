# 冻结的上下文事实选择数据 v1

协议：../../protocols/partition_causal_v1.json（解释见同名 .md）。manifest.json 记录协议、生成器、模板、tokenizer 和各 JSONL 的哈希。validation.json 记录本次 tokenizer/结构验证。

| 文件 | 数量 | 用途 |
|---|---:|---|
| engineering.jsonl | 8 对 | 未来工程检查 |
| development.jsonl | 32 对 | 未来开发与方差估计 |
| confirmation.jsonl | 64 对 | 未来独立复核 |
| confirmation_reserve.jsonl | 64 对 | 仅按冻结样本量规则整体启用 |
| unrelated.jsonl | 16 个 | development 父 case 的关联探针，非独立样本 |

每条记录有 conditions.C/K、input_ids、patch_position、other_position、question_subject_token_positions、gold/foil 单 token ID，以及完整结构化事实表。gold_city 在 C/K 不变，只改三条干扰事实。候选回答没有追加到输入；正确城市作为事实出现在上下文中是任务的必要部分。

所有输入都包含相同 system 规范、thinking=False 和共同的 Answer: assistant prefill；两条件总 token 数、问题主体位置和修补位置相同。确认实体及问题模板与开发分离，候选角色平衡。

C/K 不是“正确/幻觉答案”的标签。不能直接把此数据接到现有 correct/hallucinated teacher-forcing 分类入口；未来分区 runner 应读取 input_ids 并在主位置比较两个候选的概率。

确认封存是哈希和使用纪律，不是文件访问隔离。当前仅完成 tokenizer 验证，无模型预测、GPU 前向或可解释性实证结果。已保存的候选、实体和模板不能根据未来模型表现筛选或修改。

同一协议可重跑构建命令验证复用；哈希或内容不符会拒绝覆盖，后续修改需要新版本。
