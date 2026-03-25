# 自适应聊天模板（Chat Template）

## 概述

CPL 的聊天模板渲染器能够自动选择合适的对话格式。不同模型使用不同的特殊标记和格式约定（如 ChatML、Llama-3 格式），模板渲染器会根据以下优先级选择模板：

1. **用户覆盖** — 指定模板名或自定义 Jinja2 模板
2. **Tokenizer 内置** — 使用 `tokenizer.chat_template`
3. **模型类型推断** — 根据模型名自动匹配
4. **ChatML 默认** — 兜底使用 ChatML 格式

## 支持的模板格式

### ChatML（默认）

用于 Qwen 系列等模型：

```
<|im_start|>system
你是一个有用的AI助手。<|im_end|>
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
```

### Llama-3

用于 LLaMA-3 系列模型：

```
<|start_header_id|>system<|end_header_id|>

你是一个有用的AI助手。<|eot_id|><|start_header_id|>user<|end_header_id|>

你好<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

### 自定义 Jinja2

支持通过 `override` 参数传入任意 Jinja2 模板字符串。

## 配置

聊天模板在 API Server 中自动配置，通常无需手动设置。当 Tokenizer 内置模板不理想时，可通过代码覆盖：

```python
from cpl.models.chat_template import ChatTemplateRenderer

renderer = ChatTemplateRenderer(
    tokenizer,
    model_type="qwen2.5",          # 模型类型推断
    override="chatml",             # 或 "llama3"，或自定义 Jinja2 模板
)

prompt = renderer.render([
    {"role": "system", "content": "你是一个有用的AI助手。"},
    {"role": "user", "content": "你好"},
])
```

## 实现细节

### `ChatTemplateRenderer` 类

位于 `src/cpl/models/chat_template.py`：

#### 构造函数

```python
ChatTemplateRenderer(tokenizer, model_type="", override="")
```

| 参数 | 说明 |
|------|------|
| `tokenizer` | HuggingFace Tokenizer 实例 |
| `model_type` | 模型类型字符串（用于自动推断模板）|
| `override` | 强制使用的模板名或 Jinja2 模板 |

#### 模板选择逻辑

```python
if override:
    if override in _FALLBACKS:    # "chatml" / "llama3"
        use fallback template
    else:
        use as raw Jinja2 template
elif tokenizer.chat_template:
    use tokenizer.apply_chat_template()
else:
    infer from model_type:
        "qwen"/"chatml" → ChatML
        "llama"          → Llama-3
        default          → ChatML
```

#### 渲染方法

`render(messages)` 方法有三级降级策略：

1. **Tokenizer 内置**：调用 `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`
2. **Jinja2 渲染**：使用 `jinja2.Environment` 渲染模板
3. **简单拼接**：若 Jinja2 未安装，使用字符串拼接的 ChatML 格式

### 与 API Server 的集成

在 `serving/api_server.py` 的 `create_app()` 中：

1. 惰性初始化 `ChatTemplateRenderer`（首次请求时创建）
2. 从 `PipelineEngine` 获取 Tokenizer
3. 每次 Chat Completion 请求时调用 `renderer.render(messages)` 生成 Prompt
4. 生成的 Prompt 传入 `RequestScheduler` 进行推理

## 模型兼容性

| 模型系列 | 自动选择的模板 |
|---------|--------------|
| Qwen / Qwen2 / Qwen2.5 / Qwen3 | ChatML |
| LLaMA-3 | Llama-3 |
| Mistral | ChatML（Tokenizer 内置优先）|
| 其他 | ChatML（默认兜底）|
