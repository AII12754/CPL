# CPL — CPU Pipeline-parallel LLM Inference Framework

面向多CPU主机的分布式大模型流水线并行推理框架。

基于 PyTorch 构建，支持将大语言模型按层拆分到多台主机上进行流水线并行推理，通过 gRPC 实现跨互联网的高效张量传输。

## 特性

- **流水线并行**：将 Transformer 层均匀分配到多台主机，每台主机仅加载所属层的参数
- **跨互联网部署**：基于 gRPC 通信，支持 TLS 加密，适用于跨公网主机部署
- **OpenAI 兼容 API**：提供 `/v1/chat/completions` 和 `/v1/completions` 接口，支持 SSE 流式输出
- **模型支持**：内置 Qwen2.5-1.5B-Instruct、Qwen3-0.6B 适配器，可扩展至 LLaMA/Mistral 等架构
- **生产级特性**：请求调度、并发控制、超时管理、结构化日志、健康检查、KV-cache 生命周期管理
- **易于扩展**：通过模型注册器机制添加新模型、通过配置文件灵活调整分片策略

## 架构概览

```
┌────────────────────────────────────────────────────────────────┐
│                     Master Node (Host A)                       │
│  ┌──────────┐  ┌───────────┐  ┌────────────┐  ┌────────────┐ │
│  │ FastAPI   │→ │ Scheduler │→ │  Pipeline   │→ │ Local      │ │
│  │ Server    │  │           │  │  Engine     │  │ Stage 0    │ │
│  │ (REST)    │  │ Concurrency│  │ (Generation│  │ Embedding  │ │
│  │           │  │ + Timeout │  │  Loop)      │  │ + Layers   │ │
│  └──────────┘  └───────────┘  └─────┬──────┘  │ [0, k)     │ │
│                                      │         └────────────┘ │
└──────────────────────────────────────┼────────────────────────┘
                                       │ gRPC (hidden states)
                                       ▼
┌────────────────────────────────────────────────────────────────┐
│                     Worker Node (Host B)                       │
│  ┌────────────────────────────────────────┐                    │
│  │ gRPC Server                            │                    │
│  │  ┌──────────────────────────────────┐  │                    │
│  │  │ Stage 1                          │  │                    │
│  │  │ Layers [k, N) + Norm + LM Head  │  │                    │
│  │  │ KV Cache Management              │  │                    │
│  │  └──────────────────────────────────┘  │                    │
│  └────────────────────────────────────────┘                    │
└────────────────────────────────────────────────────────────────┘
```

**生成流程（每个 token）：**

1. Master：`embed(token) → Layers[0:k] → hidden_states`
2. Master：通过 gRPC 发送 hidden_states 到 Worker
3. Worker：`Layers[k:N] → Norm → LM Head → logits`
4. Worker：返回 logits 到 Master
5. Master：采样 → 下一个 token

## 快速开始

### 安装

```bash
# 克隆项目
git clone <repo-url> CPL && cd CPL

# 安装（推荐使用虚拟环境）
pip install -e .

# 生成 gRPC 协议文件
make proto
```

### 单机模式（快速测试）

```bash
# 交互式生成
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml -i

# 一次性生成
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml \
    --prompt "请解释什么是流水线并行"
```

### 多主机部署（2 台主机）

**Step 1：编辑配置文件**

修改 `configs/qwen2_5_1_5b.yaml` 中的 `workers` 字段：

```yaml
workers:
  - address: "192.168.1.100:50051"   # Worker 的实际地址
    stage_id: 1
```

**Step 2：启动 Worker（Host B）**

```bash
# 在 Worker 主机上
cpl worker --config configs/qwen2_5_1_5b.yaml --stage-id 1 --port 50051
```

**Step 3：启动 Master（Host A）**

```bash
# 在 Master 主机上
cpl master --config configs/qwen2_5_1_5b.yaml
```

**Step 4：发送推理请求**

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "什么是分布式推理？"}
    ],
    "max_tokens": 256,
    "temperature": 0.7,
    "stream": false
  }'
```

流式输出：

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "写一首关于AI的诗"}],
    "stream": true
  }'
```

### 自动部署 Worker

```bash
bash scripts/deploy.sh worker-host.example.com 1 50051 configs/qwen2_5_1_5b.yaml
```

## 配置说明

| 配置项 | 说明 |
|--------|------|
| `model.model_name_or_path` | HuggingFace 模型名或本地路径 |
| `model.dtype` | 数据类型：`float32`, `float16`, `bfloat16` |
| `pipeline.num_stages` | 流水线阶段数（= 主机数量） |
| `pipeline.stages` | 每个阶段的层范围（可自动分配） |
| `grpc.tls_cert_path` | TLS 证书路径（跨公网部署必须配置） |
| `serving.max_concurrent_requests` | 最大并发请求数 |
| `generation.*` | 默认生成参数（可被请求覆盖） |

## 扩展新模型

1. 确保模型遵循 `model.model.embed_tokens / layers / norm` + `model.lm_head` 结构
2. 在 `src/cpl/models/registry.py` 中注册适配器：

```python
from cpl.models.registry import register_adapter, _generic_causal_lm_adapter

register_adapter("my_model_type", _generic_causal_lm_adapter)
```

3. 对于非标准结构，实现自定义适配器函数：

```python
def my_adapter(model) -> ModelParts:
    return ModelParts(
        embed_tokens=model.encoder.embed,
        layers=model.encoder.blocks,
        norm=model.encoder.final_norm,
        lm_head=model.output_proj,
        num_layers=len(model.encoder.blocks),
        hidden_size=model.config.d_model,
        vocab_size=model.config.vocab_size,
    )

register_adapter("my_model", my_adapter)
```

## 项目结构

```
CPL/
├── pyproject.toml              # 项目元数据与依赖
├── Makefile                    # 常用命令
├── proto/
│   └── pipeline.proto          # gRPC 服务定义
├── configs/                    # 模型配置文件
│   ├── qwen2_5_1_5b.yaml
│   ├── qwen2_5_1_5b_standalone.yaml
│   └── qwen3_0_6b.yaml
├── scripts/
│   ├── generate_proto.sh       # Protobuf 代码生成
│   └── deploy.sh               # 远程部署脚本
└── src/cpl/
    ├── config.py               # Pydantic 配置模型
    ├── models/
    │   ├── registry.py         # 模型适配器注册
    │   └── loader.py           # 模型加载与层分割
    ├── pipeline/
    │   ├── stage.py            # 流水线阶段（层 + KV Cache）
    │   ├── engine.py           # 生成引擎（Master 端）
    │   └── scheduler.py        # 请求调度与并发控制
    ├── communication/
    │   ├── codegen.py          # Protobuf 自动编译
    │   ├── serialization.py    # Tensor ↔ Protobuf 序列化
    │   ├── grpc_server.py      # Worker gRPC 服务端
    │   └── grpc_client.py      # Master gRPC 客户端
    ├── serving/
    │   └── api_server.py       # FastAPI REST 服务
    ├── utils/
    │   ├── logging.py          # 结构化日志
    │   └── metrics.py          # 性能指标收集
    └── cli/
        └── main.py             # CLI 入口 (click)
```

## 安全注意事项

- **跨公网部署时务必启用 TLS**：在配置文件中设置 `grpc.tls_cert_path`、`grpc.tls_key_path`
- 建议使用防火墙限制 gRPC 端口访问
- 生产环境建议在 API 层添加认证中间件

## 技术栈

| 组件 | 技术 |
|------|------|
| 深度学习框架 | PyTorch ≥ 2.1 (CPU) |
| 模型加载 | HuggingFace Transformers ≥ 4.37 |
| 跨主机通信 | gRPC + Protocol Buffers |
| REST API | FastAPI + Uvicorn |
| 配置管理 | Pydantic + YAML |
| CLI | Click |

## License

Apache-2.0
