# 计划第 3 项：分区修补接口实现与 CPU 验证

对应上一轮方案的三类接口：分区输出贡献、固定坐标双向修补、gate/up 分支修补。科学假设与数据仍以 `partition_causal_v1.json` 及数据 manifest 为准，未修改冻结内容。

## 已实现接口

实现位于 `src/grm/partition_patch.py`。

| 接口 | 行为 |
|---|---|
| PatchSite | 明确从 0 开始的层号和绝对 token 位置；拒绝负位置 |
| PartitionCapture | 一次真实完整 forward 捕获多个层/位置的 gate、up、down 输入、MLP 输出；不重新执行投影 |
| SiteSnapshot | 原生 dtype 的 CPU 激活副本，包含 case、C/K、协议、完整 input_ids 与校验和 |
| FrozenPartition | 仅从未经本接口干预的 K 基线冻结 pp/pn/np/nn mask；双向复用同一个 mask |
| decompose_snapshot | 按 W_down(z⊙mask) 做 float32 线性分解；bias 单独加一次；报告 native bf16 与 float32 的差别 |
| PartitionPatch(product) | 在实际 down_proj 输入替换固定坐标；不改变其他坐标、token 或模型权重 |
| PartitionPatch(gate_only/up_only/gate_and_up_joint) | 在实际 gate/up 输出处分别或联合替换同一组坐标 |
| candidate_score / bidirectional_effects | 单 token 候选分数与修复/反向效应约定；不自动计算或宣称随机对照特异性 |

alpha=0 返回原对象；alpha=1 直接复制 donor 坐标，避免 bf16 减加舍入；中间剂量先做 float32 混合再恢复原生 dtype。联合 gate/up 与直接乘积替换的一致性只要求在完整替换和零剂量端点成立，不把分支的半剂量误当成乘积的半剂量。

## 调用约束

- 显式提供完整 input_ids、全 1 attention_mask、use_cache=False；当前不接受 padding、自定义位置或 KV cache。
- donor/recipient 必须来自同一 case、site、协议和未改变的模型运行实例，原生 dtype 与长度一致。
- 每个 capture/patch 上下文只允许一次 forward；空 mask、嵌套 patch、缺失 forward、重复调用和输入错配明确失败。
- patch 必须观察到与 recipient 基线完全一致的原生目标激活，否则停止，不自动放宽重现性要求。
- 在异常、错误输入或嵌套失败后清理 hook 与活动标记。
- 被干预的快照不能重新定义主 mask，直接乘积修补也不被解释为自然的 g/v 区制切换或 do(rho)。

运行实例指纹绑定模型对象、配置与参数版本，不是可移植的权重哈希。快照目前只在同一未改变的运行实例中使用，不允许跨进程静默复用。未来实验 runner 应用冻结协议、数据与模型身份另行检查；本模块不是开放确认集或运行真实模型的入口。

第三方未知 hook 的修改不在当前快照来源保证内。创建科学基线时不得启用其他干预。

## 使用示例（示意，不加载模型）

```python
site = PatchSite(20, patch_position)

with torch.inference_mode(), PartitionCapture(
    model, ids_K, [site], case_id, "K", protocol_sha256
) as capture:
    out_K = model(input_ids=ids_K, attention_mask=torch.ones_like(ids_K), use_cache=False)
snapshot_K = capture.snapshots[site]
# C 条件按相同方式单独捕获，得到 snapshot_C。
partition = FrozenPartition(snapshot_K, "np")

with torch.inference_mode(), PartitionPatch(
    model, snapshot_K, snapshot_C, partition, mode="product", alpha=1
):
    patched = model(input_ids=ids_K, attention_mask=torch.ones_like(ids_K), use_cache=False)
# 反向交换 donor/recipient，partition 仍为同一个对象。
```

## 验证范围

新增 `tests/test_partition_patch.py` 24 项，涵盖真实运算路径、bias、固定 mask、位置隔离、原生 bf16、双向复制、零剂量、自修补、分支语义、完整替换一致性、hook 安装顺序与清理、快照变更和模型/输入身份拒绝。

全部 unittest 回归为 58 项通过，另有 5 项原始区制核心测试通过。日志位于 `repairs/partition_interfaces_v1/`。

可审阅的 CPU 预检入口：

```bash
CUDA_VISIBLE_DEVICES='' USE_TF=0 HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/wyj/miniconda3/envs/iti/bin/python scripts/s27_check_partition_patch.py
```

该入口仅构造随机初始化的 2 层小型 Qwen3，在 CPU 上测试 float32 与 bf16，共 28 次合成前向。测试层 L0 不替换科学主假设的 L20；任意候选 token 的分数只验证接口约定，不是事实性或可解释性实证结果。

输出为 `experiments/partition_interfaces_cpu_v1/results/preflight.json` 和同目录 manifest/status；冻结数据前向=0，预训练权重加载=0，GPU 前向=0。

## 尚未执行的下一项

随机集合数量/输出范数匹配、其他区制/位置/无关事实对照的实验编排属于计划第 4 项，尚未补齐或运行。真实 Qwen3-8B 工程检查、开发及独立复核仍未开始。本次结果只证明接口的 CPU 工程正确性。

原 JSON 中 `future_intervention_specification.implementation_status` 记录第 1、2 项冻结当时的状态；为保持协议哈希不变，不回写该历史字段。当前实现进度另见 `partition_causal_v1.implementation.json`。
