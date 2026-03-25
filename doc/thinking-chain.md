# 思维链可视化（Thinking Chain）

## 概述

思维链可视化是针对 Qwen3 等推理模型的特性。这些模型在生成答案前，会先在 `<think>...</think>` 标签内输出推理过程。CPL 的 Thinking Chain 模块能够：

1. **流式检测** `<think>` 块 — 实时区分推理内容和最终答案
2. **分离展示** — API 可以分别返回思考内容和答案内容
3. **自动过滤** — 非流式响应自动剥离 `<think>` 块，仅返回最终答案

## 工作原理

### 模型输出示例

```
<think>
用户问的是分布式推理的概念。我需要解释什么是分布式推理，以及它的优势。
首先，分布式推理是指将模型的推理过程分散到多台机器上...
</think>

分布式推理是一种将大型AI模型的推理计算分散到多台机器上的技术...
```

### 流式检测状态机

```
                ┌─────────────────┐
                │   ANSWERING     │ ◄── 初始状态
                │ (输出答案内容)   │
                └───────┬─────────┘
                        │ 检测到 <think>
                        ▼
                ┌─────────────────┐
                │   THINKING      │
                │ (缓冲推理内容)   │
                └───────┬─────────┘
                        │ 检测到 </think>
                        ▼
                ┌─────────────────┐
                │   ANSWERING     │
                │ (继续输出答案)   │
                └─────────────────┘
```

检测器使用滑动缓冲区匹配标签，避免跨 Token 边界的标签丢失。

## 配置

思维链检测是内置特性，无需额外配置。当模型输出包含 `<think>` 标签时自动启用。

## API 行为

### 流式响应（stream=true）

流式模式下，思维链内容在 SSE 事件中通过不同方式传输：

```json
// 推理阶段的 Token（可选择不展示给用户）
data: {"choices":[{"delta":{"content":"用户问的是..."}}]}

// 答案阶段的 Token
data: {"choices":[{"delta":{"content":"分布式推理是..."}}]}
```

### 非流式响应（stream=false）

非流式模式下，`<think>` 块被自动剥离：

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "分布式推理是一种将大型AI模型的推理计算分散到多台机器上的技术..."
    }
  }]
}
```

## 实现细节

### 核心类

位于 `src/cpl/pipeline/thinking.py`：

#### `ThinkingChainDetector`

流式 `<think>` 块检测器：

```python
detector = ThinkingChainDetector(
    on_phase_change=lambda phase: print(f"Phase: {phase}"),
    on_thinking_token=lambda token: print(f"[Think] {token}"),
    on_answer_token=lambda token: print(f"[Answer] {token}"),
    on_thinking_complete=lambda block: print(f"Block: {block.content}"),
)
```

**回调：**

| 回调 | 触发时机 | 参数 |
|------|---------|------|
| `on_phase_change` | 在 THINKING ↔ ANSWERING 切换时 | `StreamPhase` |
| `on_thinking_token` | 收到推理阶段的 Token | `str` |
| `on_answer_token` | 收到答案阶段的 Token | `str` |
| `on_thinking_complete` | 一个 `<think>` 块关闭时 | `ThinkingBlock` |

**方法：**

| 方法 | 说明 |
|------|------|
| `feed(token)` | 处理一个 Token，返回分类结果 |
| `finalize()` | 流结束时刷新剩余缓冲区 |
| `reset()` | 重置状态，准备下一次检测 |

#### `StreamState`

检测器的可变状态：

| 字段 | 类型 | 说明 |
|------|------|------|
| `phase` | StreamPhase | 当前阶段（THINKING / ANSWERING）|
| `buffer` | str | 待处理的标签缓冲区 |
| `thinking_blocks` | List[ThinkingBlock] | 已完成的思维块列表 |
| `current_think_content` | str | 当前正在构建的思维内容 |
| `answer_content` | str | 累积的答案内容 |

#### `ThinkingBlock`

已提取的思维块：

| 字段 | 类型 | 说明 |
|------|------|------|
| `content` | str | 思维块文本内容 |
| `start_pos` | int | 在完整文本中的起始偏移 |
| `end_pos` | int | 在完整文本中的结束偏移 |

### 工具函数

| 函数 | 说明 |
|------|------|
| `extract_thinking_blocks(text)` | 从完整文本中提取所有 `<think>` 块（正则匹配）|
| `strip_thinking(text)` | 移除所有 `<think>` 块，仅保留答案文本 |

### 与 API Server 的集成

在 `serving/api_server.py` 中：

- **非流式 Chat Completion**：调用 `strip_thinking(text)` 剥离思维块后返回
- **流式 SSE**：可通过 `ThinkingChainDetector` 对流式 Token 进行分类

## 支持的模型

任何在输出中使用 `<think>...</think>` 标签的模型均支持，包括但不限于：

- Qwen3 系列（Qwen3-0.6B、Qwen3-1.7B 等）
- 其他支持思维链输出的推理模型
