# CPL 架构概览

本文档详细描述 CPL（CPU Pipeline-parallel LLM Inference Framework）的整体架构设计。

## 设计理念

CPL 的核心目标是**将大语言模型推理从 GPU 领域拓展到多 CPU 主机环境**。通过流水线并行（Pipeline Parallelism），将 Transformer 模型按层拆分到多台主机上，每台主机仅加载和执行所属层的参数，从而在普通服务器集群上运行超出单机内存容量的大模型。

## 系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Client (curl / SDK)                            │
│                    POST /v1/chat/completions                           │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ HTTP / SSE
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       Master Node (Host A)                             │
│                                                                         │
│  ┌───────────┐   ┌────────────┐   ┌──────────────┐   ┌──────────────┐ │
│  │ FastAPI    │──▶│ Request    │──▶│  Pipeline    │──▶│ Local        │ │
│  │ Server     │   │ Scheduler  │   │  Engine      │   │ Stage 0      │ │
│  │ (OpenAI    │   │ (并发/超时) │   │ (生成循环)   │   │ Embed+Layers │ │
│  │  API)      │   │            │   │              │   │ [0, k)       │ │
│  └───────────┘   └────────────┘   └──────┬───────┘   └──────────────┘ │
│       │                                   │                             │
│  ┌────▼──────┐   ┌────────────┐          │                             │
│  │ Dashboard  │   │ Metrics    │          │                             │
│  │ :8081      │   │ Collector  │          │                             │
│  └───────────┘   └────────────┘          │                             │
└──────────────────────────────────────────┼─────────────────────────────┘
                                           │ gRPC (TensorData)
                                           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       Worker Node (Host B)                              │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ gRPC Server (PipelineWorkerServicer)                            │   │
│  │  ┌───────────────────────────────────────────────────────────┐  │   │
│  │  │ Stage 1                                                    │  │   │
│  │  │ Layers [k, N) + LayerNorm + LM Head                      │  │   │
│  │  │ KV Cache (可选 INT8 量化 / 滑动窗口 / H2O 驱逐)          │  │   │
│  │  └───────────────────────────────────────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

## 核心组件

### 1. 配置管理 (`config.py`)

所有配置通过 Pydantic v2 模型定义，支持 YAML 文件加载和编程式构造。顶级配置类 `CPLConfig` 聚合了所有子配置：

| 子配置 | 类名 | 用途 |
|--------|------|------|
| `model` | `ModelConfig` | 模型路径、数据类型、量化方式 |
| `pipeline` | `PipelineConfig` | 流水线阶段数和层分配 |
| `grpc` | `GRPCConfig` | gRPC 传输参数、TLS |
| `serving` | `ServingConfig` | REST API 主机、端口、并发限制 |
| `generation` | `GenerationConfig` | 默认生成参数 |
| `speculative` | `SpeculativeConfig` | 推测解码配置 |
| `kv_cache` | `KVCacheConfig` | KV 缓存压缩策略 |
| `prefix_cache` | `PrefixCacheConfig` | 前缀缓存共享 |
| `p2p` | `P2PConfig` | P2P 节点发现 |
| `tuner` | `TunerConfig` | 自动调优参数 |

详细配置参考：[configuration.md](configuration.md)

### 2. 模型加载 (`models/`)

- **`loader.py`**：加载 HuggingFace 模型并按层拆分到指定 Stage
  - 支持 INT8 动态量化（通过 `torch.ao.quantization`）
  - 自动适配多种模型架构
- **`registry.py`**：模型适配器注册中心，将不同架构模型统一映射为 `ModelParts` 接口
  - 内置适配器：qwen2, qwen2_5, qwen3, llama, mistral
- **`quantization.py`**：INT8 动态量化实现
- **`chat_template.py`**：自适应聊天模板渲染

### 3. 流水线引擎 (`pipeline/`)

- **`stage.py`** — 单一流水线阶段，持有若干 Transformer 层和 KV Cache
- **`engine.py`** — Pipeline Engine，运行在 Master 节点，协调整个生成循环
- **`scheduler.py`** — 请求调度器，管理并发和超时
- **`speculative.py`** — 推测解码引擎（DraftModel + SpeculativeEngine）
- **`kv_cache.py`** — KV 缓存 INT8 量化、滑动窗口、H2O 驱逐策略
- **`prefix_cache.py`** — 前缀 KV 缓存 LRU 共享
- **`batching.py`** — 连续批处理（Continuous Batching）
- **`thinking.py`** — 思维链检测与流式可视化
- **`tuner.py`** — 自动性能调优（线程数 + 层分配）

### 4. 通信层 (`communication/`)

- **`grpc_server.py`** — Worker 端 gRPC 服务实现（Forward、BatchForward、HealthCheck 等 7 个 RPC）
- **`grpc_client.py`** — Master 端 gRPC 客户端（类型化异步调用）
- **`serialization.py`** — 张量序列化/反序列化（支持 bfloat16 透明转换）
- **`p2p.py`** — UDP P2P 节点发现（PeerAnnouncer + PeerDiscoveryListener）
- **`codegen.py`** — gRPC Protobuf 桩代码自动生成

### 5. 服务层 (`serving/`)

- **`api_server.py`** — FastAPI 实现的 OpenAI 兼容 REST API
- **`dashboard.py`** — 嵌入式 Web 监控仪表盘

### 6. 工具 (`utils/`)

- **`metrics.py`** — 线程安全的性能指标收集（延迟百分位、吞吐量、推测接受率）
- **`logging.py`** — 结构化日志（支持 JSON 格式输出）

## Token 生成流程

```
                        ┌──────────────┐
                        │  输入 Prompt  │
                        └──────┬───────┘
                               ▼
                    ┌─────────────────────┐
                    │ ChatTemplateRenderer │
                    │   (消息格式化)        │
                    └──────────┬──────────┘
                               ▼
                    ┌─────────────────────┐
              ┌─────│  推测解码已启用？     │─────┐
              │ 否  └─────────────────────┘ 是  │
              ▼                                  ▼
     ┌────────────────┐               ┌──────────────────┐
     │ 标准自回归生成   │               │ SpeculativeEngine │
     │                │               │ draft K tokens    │
     │ for each token:│               │ verify each       │
     │  embed → stage │               │ accept/reject     │
     │  → gRPC → next │               └──────────────────┘
     │  → sample      │
     └────────────────┘
              │                                  │
              ▼                                  ▼
     ┌─────────────────────────────────────────────┐
     │           输出 Token 序列                    │
     │   (流式 SSE 或一次性返回)                    │
     └─────────────────────────────────────────────┘
```

**标准生成流程（每个 Token）：**

1. Master 节点：`embed(token)` → 本地 Layers `[0:k]` → `hidden_states`
2. Master 节点：通过 gRPC 将 `hidden_states` 发送至 Worker
3. Worker 节点：`Layers[k:N]` → `LayerNorm` → `LM Head` → `logits`
4. Worker 节点：返回 `logits` 至 Master
5. Master 节点：温度采样 / Top-K / Top-P → 下一个 Token

**推测解码流程（开启时）：**

1. Draft 模型一次性生成 K 个候选 Token
2. Target 模型并行验证所有候选 Token
3. 依次对比，接受一致的 Token，在第一个分歧点停止
4. 使用随机接受概率处理概率差异（保证分布无偏）

## 项目文件结构

```
CPL/
├── pyproject.toml                     # 项目元数据与依赖
├── Makefile                           # 常用命令入口
├── README.md                          # 项目总览
├── doc/                               # 详细文档
│   ├── architecture.md                # 本文件 — 架构概览
│   ├── speculative-decoding.md        # 推测解码
│   ├── kv-cache.md                    # KV 缓存压缩与前缀缓存
│   ├── continuous-batching.md         # 连续批处理
│   ├── quantization.md               # INT8 模型量化
│   ├── communication.md              # gRPC 通信与 P2P 发现
│   ├── auto-tuner.md                  # 自动性能调优
│   ├── thinking-chain.md             # 思维链可视化
│   ├── dashboard.md                   # Web 监控仪表盘
│   ├── chat-template.md              # 自适应聊天模板
│   ├── deployment.md                  # 部署与运维指南
│   ├── api-reference.md              # REST API 参考
│   └── configuration.md              # 完整配置参考
├── proto/
│   └── pipeline.proto                 # gRPC 服务与消息定义
├── configs/
│   ├── qwen2_5_1_5b.yaml             # Qwen2.5-1.5B 双机配置
│   ├── qwen2_5_1_5b_standalone.yaml   # Qwen2.5-1.5B 单机配置
│   └── qwen3_0_6b.yaml               # Qwen3-0.6B 配置
├── scripts/
│   ├── generate_proto.sh              # Protobuf 代码生成
│   └── deploy.sh                      # 远程部署脚本
└── src/cpl/
    ├── __init__.py
    ├── config.py                      # Pydantic 配置模型（11 个子配置）
    ├── models/
    │   ├── __init__.py
    │   ├── registry.py                # 模型适配器注册
    │   ├── loader.py                  # 模型加载与层拆分
    │   ├── quantization.py            # INT8 动态量化
    │   └── chat_template.py           # 聊天模板渲染
    ├── pipeline/
    │   ├── __init__.py
    │   ├── stage.py                   # 流水线阶段
    │   ├── engine.py                  # 生成引擎（Master）
    │   ├── scheduler.py               # 请求调度器
    │   ├── speculative.py             # 推测解码引擎
    │   ├── kv_cache.py                # KV 缓存压缩
    │   ├── prefix_cache.py            # 前缀缓存
    │   ├── batching.py                # 连续批处理
    │   ├── thinking.py                # 思维链检测
    │   └── tuner.py                   # 自动调优器
    ├── communication/
    │   ├── __init__.py
    │   ├── grpc_server.py             # gRPC 服务端
    │   ├── grpc_client.py             # gRPC 客户端
    │   ├── serialization.py           # 张量序列化
    │   ├── p2p.py                     # P2P 发现
    │   └── codegen.py                 # Protobuf 桩代码生成
    ├── serving/
    │   ├── __init__.py
    │   ├── api_server.py              # FastAPI REST API
    │   └── dashboard.py               # 监控仪表盘
    ├── utils/
    │   ├── __init__.py
    │   ├── metrics.py                 # 性能指标收集
    │   └── logging.py                 # 结构化日志
    └── cli/
        ├── __init__.py
        └── main.py                    # CLI 入口 (master/worker/standalone/serve/tune)
```

## 技术栈

| 组件 | 技术选型 |
|------|---------|
| 推理引擎 | PyTorch ≥ 2.1（CPU 推理） |
| 模型加载 | HuggingFace Transformers ≥ 4.37 |
| 配置管理 | Pydantic v2 + PyYAML |
| 进程间通信 | gRPC + Protocol Buffers |
| REST API | FastAPI + Uvicorn |
| CLI | Click |
| 量化 | torch.ao.quantization (INT8) |
| 可视化 | 嵌入式 HTML/JS 仪表盘 |
