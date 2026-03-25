# REST API 参考

## 概述

CPL 提供与 OpenAI API 兼容的 REST 接口，支持 Chat Completion 和 Text Completion，均支持流式（SSE）和非流式响应。

**基础地址**：`http://<host>:8080`

---

## 端点列表

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/metrics` | GET | 性能指标 |
| `/v1/chat/completions` | POST | Chat Completion（OpenAI 兼容）|
| `/v1/completions` | POST | Text Completion（OpenAI 兼容）|

---

## GET /health

返回服务健康状态。

### 响应

```json
{
  "status": "ok",
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "active_requests": 3
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `status` | string | 服务状态 |
| `model` | string | 当前加载的模型 |
| `active_requests` | int | 活跃请求数 |

---

## GET /metrics

返回性能指标快照。

### 响应

```json
{
  "uptime_s": 3600.5,
  "total_requests": 1234,
  "total_prompt_tokens": 56789,
  "total_generated_tokens": 12345,
  "avg_prefill_tok_per_s": 456.7,
  "avg_decode_tok_per_s": 23.4,
  "latency_p50_s": 0.5,
  "latency_p99_s": 2.1,
  "speculative_acceptance_rate": 0.75
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `uptime_s` | float | 服务运行时间（秒）|
| `total_requests` | int | 累计请求数 |
| `total_prompt_tokens` | int | 累计处理的输入 Token 数 |
| `total_generated_tokens` | int | 累计生成的输出 Token 数 |
| `avg_prefill_tok_per_s` | float | 平均预填充吞吐量（tok/s）|
| `avg_decode_tok_per_s` | float | 平均解码吞吐量（tok/s）|
| `latency_p50_s` | float | 延迟中位数（秒）|
| `latency_p99_s` | float | 延迟 P99（秒）|
| `speculative_acceptance_rate` | float | 推测解码接受率 |

---

## POST /v1/chat/completions

OpenAI 兼容的 Chat Completion 接口。

### 请求体

```json
{
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "messages": [
    {"role": "system", "content": "你是一个有用的AI助手。"},
    {"role": "user", "content": "什么是分布式推理？"}
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 50,
  "stream": false,
  "repetition_penalty": 1.0
}
```

| 参数 | 类型 | 必须 | 默认值 | 说明 |
|------|------|------|--------|------|
| `model` | string | 否 | `""` | 模型名称（仅用于响应元数据）|
| `messages` | array | **是** | — | 对话消息列表 |
| `max_tokens` | int | 否 | 512 | 最大生成 Token 数 |
| `temperature` | float | 否 | 0.7 | 采样温度（0=贪心，>1=更随机）|
| `top_p` | float | 否 | 0.9 | Nucleus 采样阈值 |
| `top_k` | int | 否 | 50 | Top-K 采样 |
| `stream` | bool | 否 | false | 是否启用 SSE 流式输出 |
| `repetition_penalty` | float | 否 | 1.0 | 重复惩罚系数 |

### 非流式响应

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1700000000,
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "分布式推理是一种将大型AI模型的推理计算分散到多台机器上的技术..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 25,
    "completion_tokens": 128,
    "total_tokens": 153
  }
}
```

> 注意：非流式响应中，`<think>...</think>` 思维链内容会被自动剥离。

### 流式响应（SSE）

当 `stream: true` 时，返回 Server-Sent Events 流：

```
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"分布式"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"推理"},"finish_reason":null}]}

...

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

---

## POST /v1/completions

文本补全接口。

### 请求体

```json
{
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "prompt": "分布式推理是指",
  "max_tokens": 256,
  "temperature": 0.7,
  "stream": false
}
```

| 参数 | 类型 | 必须 | 默认值 | 说明 |
|------|------|------|--------|------|
| `model` | string | 否 | `""` | 模型名称 |
| `prompt` | string | **是** | — | 输入文本 |
| `max_tokens` | int | 否 | 512 | 最大生成 Token 数 |
| `temperature` | float | 否 | 0.7 | 采样温度 |
| `top_p` | float | 否 | 0.9 | Nucleus 采样 |
| `top_k` | int | 否 | 50 | Top-K 采样 |
| `stream` | bool | 否 | false | 流式输出 |
| `repetition_penalty` | float | 否 | 1.0 | 重复惩罚 |

### 非流式响应

```json
{
  "id": "cmpl-abc123",
  "object": "text_completion",
  "created": 1700000000,
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "choices": [
    {
      "index": 0,
      "text": "将大型AI模型的推理计算分散到多台机器上的技术...",
      "finish_reason": "stop"
    }
  ]
}
```

---

## 使用示例

### curl

```bash
# Chat Completion（非流式）
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 256
  }'

# Chat Completion（流式）
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "写一首诗"}],
    "stream": true
  }'

# Text Completion
curl -X POST http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "人工智能的未来",
    "max_tokens": 512
  }'

# 健康检查
curl http://localhost:8080/health

# 性能指标
curl http://localhost:8080/metrics
```

### Python (requests)

```python
import requests

response = requests.post("http://localhost:8080/v1/chat/completions", json={
    "messages": [
        {"role": "system", "content": "你是一个有用的AI助手。"},
        {"role": "user", "content": "什么是流水线并行？"},
    ],
    "max_tokens": 256,
    "temperature": 0.7,
})
print(response.json()["choices"][0]["message"]["content"])
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=256,
)
print(response.choices[0].message.content)
```

---

## 错误处理

| HTTP 状态码 | 说明 |
|------------|------|
| 200 | 成功 |
| 504 | 生成超时（超过 `request_timeout`）|
| 500 | 内部错误（生成异常）|

### CORS

API Server 默认允许所有来源（`allow_origins=["*"]`），适合开发和内部部署。生产环境建议配置具体的允许域名。
