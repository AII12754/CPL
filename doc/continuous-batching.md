# 连续批处理（Continuous Batching）

## 概述

连续批处理（Continuous Batching）是一种迭代级（iteration-level）的请求调度策略。与传统的静态批处理不同，新请求可以在**任意解码迭代之间**加入正在执行的批次，从而最大化 GPU/CPU 利用率并降低首 Token 延迟（TTFT）。

## 核心概念

### 静态批处理 vs 连续批处理

```
静态批处理：
  Request 1: [████████████████████████]
  Request 2:                            [████████████████]   ← 等待 R1 完成
  Request 3:                            [████████████████████████████████]

连续批处理：
  Request 1: [████████████████████████]
  Request 2:     [████████████████]       ← R2 在 R1 解码过程中加入
  Request 3:          [████████████████████████████████]   ← R3 也动态加入
```

### 关键组件

- **等待队列（Waiting Queue）**：新到达的请求先进入等待队列
- **运行集合（Running Set）**：当前正在解码的请求集合
- **预算控制**：运行集合最大为 `max_batch_size`，超出部分在等待队列排队

## 工作流程

每个解码迭代执行以下步骤：

1. **准入（Admit）**：检查等待队列，将新请求移入运行集合（不超过预算）
2. **预填充（Prefill）**：为新准入的请求执行 Prefill（处理完整输入 Token）
3. **解码（Decode）**：为所有运行中的请求执行一步解码
4. **退出（Retire）**：移除已完成的请求（遇到 EOS 或达到 `max_new_tokens`）

```
┌──────────────────────────────────────────────────────┐
│                   Iteration Loop                      │
│                                                      │
│  ┌─────────┐   ┌─────────┐   ┌──────┐   ┌────────┐ │
│  │ Admit   │──▶│ Prefill │──▶│Decode│──▶│ Retire │ │
│  │ waiting │   │ new     │   │ all  │   │ done   │ │
│  │ reqs    │   │ reqs    │   │ reqs │   │ reqs   │ │
│  └─────────┘   └─────────┘   └──────┘   └────────┘ │
│       ▲                                       │      │
│       └───────────────────────────────────────┘      │
└──────────────────────────────────────────────────────┘
```

## 配置

连续批处理在 `PipelineEngine` 中通过 `ContinuousBatcher` 实现，`max_batch_size` 控制并发上限。

当前通过 `ServingConfig` 的 `max_concurrent_requests` 间接控制：

```yaml
serving:
  max_concurrent_requests: 32    # 最大并发请求数
```

## 实现细节

### 核心类

#### `BatchRequest`

追踪单个请求在批处理生命周期中的状态：

| 字段 | 类型 | 说明 |
|------|------|------|
| `request_id` | str | 唯一请求 ID |
| `input_ids` | Tensor | 输入 Token [1, seq_len] |
| `gen_config` | GenerationConfig | 生成参数 |
| `state` | _ReqState | WAITING / RUNNING / FINISHED / CANCELLED |
| `generated_ids` | List[int] | 已生成的 Token 列表 |
| `token_callback` | Callable | 流式输出回调 |
| `finished_event` | Event | 完成信号 |

#### `ContinuousBatcher`

迭代级批处理调度器，位于 `src/cpl/pipeline/batching.py`：

```python
batcher = ContinuousBatcher(
    max_batch_size=8,       # 最大批大小
    prefill_fn=...,         # 预填充函数
    decode_fn=...,          # 解码函数
    sample_fn=...,          # 采样函数
    eos_token_id=0,         # 结束 Token ID
)
```

**主要方法：**

- `enqueue(req: BatchRequest)` — 将新请求加入等待队列
- `run_loop()` — 阻塞式运行批处理主循环（在独立线程中调用）
- `stop()` — 优雅停止主循环

### 请求生命周期

```
WAITING ──[admit]──▶ RUNNING ──[eos/max_tokens]──▶ FINISHED
   │                    │
   └──[error]──▶ FINISHED   └──[error]──▶ FINISHED
```

### 线程安全

- 等待队列和运行集合使用 `threading.Lock` 保护
- `_has_work` 事件用于高效的工作通知（避免忙等待）
- 每个请求的 `finished_event` 允许调用者阻塞等待完成

## 性能特性

| 指标 | 说明 |
|------|------|
| 首 Token 延迟 | 新请求无需等待当前批次完成即可加入 |
| 吞吐量 | 多个请求共享 Pipeline，提升整体效率 |
| 资源利用率 | 完成的请求立即释放位置给新请求 |
| 公平性 | FIFO 顺序准入 |
