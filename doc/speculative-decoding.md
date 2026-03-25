# 推测解码（Speculative Decoding）

## 概述

推测解码是 CPL 框架中用于降低解码延迟的核心优化技术。其核心思想是：**使用一个小型"草稿"模型快速生成 K 个候选 Token，然后用完整的目标模型一次性验证**，从而减少网络往返次数，在高延迟链路上显著提升吞吐量。

> 参考文献：*Fast Inference from Transformers via Speculative Decoding* (Leviathan et al., 2023)

## 工作原理

```
                    ┌─────────────────────────┐
                    │ 标准解码：每个 Token 需要 │
                    │ 1 次完整 Pipeline 出              │
                    │ （包含 gRPC 网络往返）    │
                    └─────────────────────────┘

                    ┌─────────────────────────┐
                    │ 推测解码：Draft 模型本地  │
                    │ 生成 K 个候选，Target 模  │
                    │ 型逐一验证，命中时跳过    │
                    │ 额外 Pipeline 开销       │
                    └─────────────────────────┘
```

### 详细流程

1. **Draft 阶段**：Draft 模型（如 Qwen3-0.6B）在 Master 节点本地贪心生成 K 个候选 Token
2. **Verify 阶段**：逐个将候选 Token 送入 Target Pipeline，对比 Draft 和 Target 概率分布
3. **接受/拒绝**：
   - 若 `p_target(token) >= p_draft(token)`：**确定性接受**
   - 若 `p_target(token) < p_draft(token)`：以 `p_target / p_draft` 概率**随机接受**
   - 在第一个拒绝点停止，从 Target 分布重新采样
4. **结果**：一次推测步可接受 1 至 K+1 个 Token

### 概率保证

随机接受机制确保最终输出的 Token 分布与纯 Target 模型解码**完全一致**，推测解码不会改变模型的输出质量。

## 配置

### YAML 配置

```yaml
speculative:
  enabled: true                    # 开启推测解码
  draft_model: "Qwen/Qwen3-0.6B"  # Draft 模型路径
  draft_dtype: "float32"           # Draft 模型数据类型
  num_speculative_tokens: 5        # 每步候选 Token 数 K
  draft_device: "cpu"              # Draft 模型推理设备
```

### CLI 开关

```bash
# 在启动时通过命令行开启
cpl master --config configs/qwen2_5_1_5b.yaml --enable-speculative

cpl serve --config configs/qwen2_5_1_5b.yaml --enable-speculative
```

### 配置参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | `false` | 是否启用推测解码 |
| `draft_model` | str | `""` | Draft 模型的 HuggingFace 路径或本地路径 |
| `draft_dtype` | str | `"float32"` | Draft 模型的数据类型 |
| `num_speculative_tokens` | int | `5` | 每步生成的候选 Token 数（K 值） |
| `draft_device` | str | `"cpu"` | Draft 模型推理设备 |

## 实现细节

### 核心类

#### `DraftModel`

位于 `src/cpl/pipeline/speculative.py`，负责管理 Draft 模型的生命周期：

- `load()` — 从 HuggingFace 加载 Draft 模型，记录参数量和设备信息
- `unload()` — 释放模型内存
- `speculate(input_ids, num_tokens, gen_config)` — 执行贪心采样，返回 `(draft_ids, draft_probs)`
  - `draft_ids`: `Tensor [1, K]`，K 个候选 Token ID
  - `draft_probs`: `Tensor [1, K, vocab_size]`，每个位置的概率分布

#### `SpeculativeEngine`

封装推测验证逻辑，由 `PipelineEngine` 调用：

- `speculate_and_verify(request_id, context_ids, gen_config)` — 执行完整的推测解码循环
  - 调用 Draft 模型生成 K 个候选
  - 逐个通过 Target Pipeline 验证
  - 返回接受的 Token 列表（1 ≤ len ≤ K+1）

### 与 PipelineEngine 的集成

`PipelineEngine` 在生成循环中检查 `speculative.enabled`：

- **启用时**：调用 `SpeculativeEngine.speculate_and_verify()`，一次可生成多个 Token
- **禁用时**：走标准的单 Token 自回归路径

## 使用建议

1. **Draft 模型选择**：选择与 Target 模型同系列但规模小得多的模型（如 Qwen3-0.6B 配合 Qwen2.5-1.5B）
2. **K 值调优**：K 越大潜在加速越多，但验证成本也随之增加。建议从 K=5 开始，根据接受率调整
3. **高延迟场景**：推测解码在跨互联网部署（高 RTT）时效果最显著，因为每次网络往返的开销被均摊
4. **接受率监控**：通过 `/metrics` 端点查看 `speculative_acceptance_rate`，理想值 > 0.7
