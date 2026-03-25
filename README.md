# CPL — CPU/GPU Pipeline-parallel LLM Inference Framework

面向异构硬件的分布式大模型流水线并行推理框架。

基于 PyTorch 构建，支持将大语言模型按层拆分到多台主机上进行流水线并行推理，通过 gRPC 实现跨互联网的高效张量传输。支持 CPU、NVIDIA GPU (CUDA)、Apple Silicon (MPS) 等异构硬件，可自由配置 PP（Pipeline Parallelism）大小。

## 特性

### 核心能力

- **流水线并行**：将 Transformer 层均匀分配到多台主机，每台主机仅加载所属层的参数
- **自由配置 PP size**：支持任意流水线阶段数（1 ~ 模型层数），可通过 YAML 或 CLI `--pp-size N` 动态指定
- **异构硬件支持**：CPU、CUDA GPU（多卡）、Apple MPS 混合部署，每个 stage 可分配到不同设备
- **跨互联网部署**：基于 gRPC 通信，支持 TLS 加密，适用于跨公网主机部署
- **OpenAI 兼容 API**：提供 `/v1/chat/completions` 和 `/v1/completions` 接口，支持 SSE 流式输出
- **模型支持**：内置 Qwen2.5-1.5B-Instruct、Qwen3-0.6B 适配器，可扩展至 LLaMA/Mistral 等架构
- **生产级特性**：请求调度、并发控制、超时管理、结构化日志、健康检查、KV-cache 生命周期管理
- **易于扩展**：通过模型注册器机制添加新模型、通过配置文件灵活调整分片策略

### 高级特性

- **[推测解码](doc/speculative-decoding.md)**：小模型快速草拟 + 大模型验证，减少网络往返，显著降低高延迟链路上的解码延迟
- **[KV 缓存压缩](doc/kv-cache.md)**：INT8 量化 KV 缓存（~4x 内存节省）+ 滑动窗口 / H2O 智能驱逐策略
- **[前缀缓存共享](doc/kv-cache.md)**：LRU 缓存相同前缀（系统提示词）的 KV 状态，跳过重复 Prefill
- **[连续批处理](doc/continuous-batching.md)**：迭代级请求调度，新请求无需等待当前批次完成即可加入
- **[INT8 模型量化](doc/quantization.md)**：通过 `torch.ao` 动态量化 Linear 层，~4x 权重内存压缩
- **[自适应聊天模板](doc/chat-template.md)**：自动选择 ChatML / Llama-3 等对话格式，支持自定义 Jinja2 模板
- **[P2P 节点发现](doc/communication.md)**：UDP 广播自动发现 Worker，告别手动配置地址
- **[自动性能调优](doc/auto-tuner.md)**：自动基准测试最优线程数和层分配方案
- **[思维链可视化](doc/thinking-chain.md)**：实时检测 `<think>` 块，分离推理过程与最终答案
- **[Web 监控仪表盘](doc/dashboard.md)**：内置实时监控面板，展示吞吐量、延迟、Worker 状态、缓存命中率等

## 架构概览

```
┌─────────────────────────────────────────────────────────────────────┐
│                       Master Node (Host A)                          │
│                                                                     │
│  ┌───────────┐  ┌────────────┐  ┌──────────────┐  ┌─────────────┐ │
│  │ FastAPI    │→ │ Request    │→ │  Pipeline     │→ │ Local       │ │
│  │ Server     │  │ Scheduler  │  │  Engine       │  │ Stage 0     │ │
│  │ :8080      │  │ (并发/超时) │  │ + Speculative │  │ Embed+Layers│ │
│  └───────────┘  └────────────┘  └──────┬────────┘  │ [0, k)      │ │
│       │                                │            └─────────────┘ │
│  ┌────▼──────┐  ┌────────────┐        │                            │
│  │ Dashboard  │  │ Metrics    │        │  ┌─────────────────┐      │
│  │ :8081      │  │ Collector  │        │  │ DraftModel      │      │
│  └───────────┘  └────────────┘        │  │ (推测解码, 可选) │      │
│                                       │  └─────────────────┘      │
└───────────────────────────────────────┼───────────────────────────┘
                                        │ gRPC (TensorData, TLS)
                                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       Worker Node (Host B)                          │
│  ┌───────────────────────────────────────────────────────────┐     │
│  │ gRPC Server (7 RPCs: Forward, Batch, Health, Reset, ...) │     │
│  │  ┌─────────────────────────────────────────────────────┐  │     │
│  │  │ Stage 1                                              │  │     │
│  │  │ Layers [k, N) + LayerNorm + LM Head                │  │     │
│  │  │ KV Cache (INT8量化 / 滑动窗口 / H2O驱逐)           │  │     │
│  │  └─────────────────────────────────────────────────────┘  │     │
│  └───────────────────────────────────────────────────────────┘     │
│  ┌────────────────┐                                                │
│  │ P2P Announcer  │ ── UDP广播 ──▶ Master 自动发现                 │
│  └────────────────┘                                                │
└─────────────────────────────────────────────────────────────────────┘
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

# 启用 INT8 量化以节省内存
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml -i --quantize int8

# GPU 推理（自动选择最佳设备）
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml -i --device auto

# 指定 CUDA GPU
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml -i --device cuda:0

# 单机多阶段流水线（PP size = 4，无需 gRPC）
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml -i --pp-size 4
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

# 或启用推测解码 + INT8 量化
cpl master --config configs/qwen2_5_1_5b.yaml \
    --enable-speculative --quantize int8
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

### GPU / 异构硬件部署

```bash
# 单机 GPU 推理
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml --device cuda -i

# 多 GPU 分片（每个 stage 放不同 GPU）
cpl standalone --config configs/qwen2_5_1_5b_gpu.yaml -i

# 异构多机：Master on GPU, Worker on CPU
cpl worker --config configs/qwen2_5_1_5b.yaml --stage-id 1 --device cpu
cpl master --config configs/qwen2_5_1_5b.yaml --device cuda:0
```

### 自由配置 PP Size

```bash
# 4 阶段流水线（自动均分层）
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml --pp-size 4 -i

# 使用预定义的 4 阶段配置
cpl standalone --config configs/qwen2_5_1_5b_pp4.yaml -i

# 7 阶段流水线
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml --pp-size 7 -i

# 分布式 4 阶段
cpl master --config configs/qwen2_5_1_5b.yaml --pp-size 4
```

### 自动性能调优

```bash
# 自动寻找最优线程数和层分配方案
cpl tune --config configs/qwen2_5_1_5b.yaml --num-stages 2

# 4 阶段调优并保存
cpl tune --config configs/qwen2_5_1_5b.yaml --num-stages 4 \
    --save-config configs/qwen2_5_1_5b_tuned.yaml
```

### 监控仪表盘

Master 启动后自动在 `http://localhost:8081` 提供 Web 监控面板，展示实时吞吐量、延迟、Worker 状态等。

## 配置说明

| 配置项 | 说明 |
|--------|------|
| `model.model_name_or_path` | HuggingFace 模型名或本地路径 |
| `model.dtype` | 数据类型：`float32`, `float16`, `bfloat16` |
| `model.quantization` | 权重量化：`"int8"` 或 `null` |
| `model.device` | 推理设备：`"cpu"`, `"cuda"`, `"cuda:N"`, `"mps"`, `"auto"` |
| `pipeline.num_stages` | 流水线阶段数（PP size），1 ~ 模型层数，CLI `--pp-size` 可覆盖 |
| `pipeline.stages` | 每个阶段的层范围和设备（可自动分配） |
| `grpc.tls_cert_path` | TLS 证书路径（跨公网部署必须配置） |
| `serving.max_concurrent_requests` | 最大并发请求数 |
| `serving.monitor_port` | Web 监控仪表盘端口（默认 8081） |
| `generation.*` | 默认生成参数（可被请求覆盖） |
| `speculative.enabled` | 启用推测解码（可通过 CLI `--enable-speculative`） |
| `speculative.draft_model` | Draft 模型路径 |
| `kv_cache.quantize` | 启用 INT8 KV 缓存量化 |
| `kv_cache.eviction_policy` | 驱逐策略：`"lru"` 或 `"heavy_hitter"` |
| `prefix_cache.enabled` | 启用前缀 KV 缓存共享 |
| `p2p.enabled` | 启用 P2P 节点自动发现 |
| `tuner.enabled` | 启用自动性能调优 |

> 完整配置参考：[doc/configuration.md](doc/configuration.md)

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
├── README.md                   # 本文件
├── doc/                        # 详细文档
│   ├── architecture.md         # 架构概览
│   ├── speculative-decoding.md # 推测解码
│   ├── kv-cache.md             # KV 缓存压缩与前缀缓存
│   ├── continuous-batching.md  # 连续批处理
│   ├── quantization.md         # INT8 模型量化
│   ├── communication.md        # gRPC 通信与 P2P 发现
│   ├── auto-tuner.md           # 自动性能调优
│   ├── thinking-chain.md       # 思维链可视化
│   ├── dashboard.md            # Web 监控仪表盘
│   ├── chat-template.md        # 自适应聊天模板
│   ├── deployment.md           # 部署与运维指南
│   ├── api-reference.md        # REST API 参考
│   └── configuration.md        # 完整配置参考
├── proto/
│   └── pipeline.proto          # gRPC 服务定义
├── configs/                    # 模型配置文件
│   ├── qwen2_5_1_5b.yaml              # 双机 CPU 配置
│   ├── qwen2_5_1_5b_standalone.yaml   # 单机配置
│   ├── qwen2_5_1_5b_gpu.yaml          # GPU 异构配置
│   ├── qwen2_5_1_5b_pp4.yaml          # 4 阶段流水线配置
│   └── qwen3_0_6b.yaml
├── scripts/
│   ├── generate_proto.sh       # Protobuf 代码生成
│   └── deploy.sh               # 远程部署脚本
└── src/cpl/
    ├── config.py               # Pydantic 配置模型（11 个子配置）
    ├── models/
    │   ├── registry.py         # 模型适配器注册
    │   ├── loader.py           # 模型加载与层分割
    │   ├── quantization.py     # INT8 动态量化
    │   └── chat_template.py    # 聊天模板渲染
    ├── pipeline/
    │   ├── stage.py            # 流水线阶段（层 + KV Cache）
    │   ├── engine.py           # 生成引擎（Master 端）
    │   ├── scheduler.py        # 请求调度与并发控制
    │   ├── speculative.py      # 推测解码引擎
    │   ├── kv_cache.py         # KV 缓存 INT8 量化与驱逐
    │   ├── prefix_cache.py     # 前缀 KV 缓存共享
    │   ├── batching.py         # 连续批处理调度器
    │   ├── thinking.py         # 思维链检测与可视化
    │   └── tuner.py            # 自动性能调优器
    ├── utils/
    │   ├── device.py           # 硬件抽象层（设备检测/迁移）
    │   ├── metrics.py          # 性能指标收集
    │   └── logging.py          # 结构化日志
    ├── communication/
    │   ├── grpc_server.py      # gRPC 服务端（7 个 RPC）
    │   ├── grpc_client.py      # gRPC 客户端
    │   ├── serialization.py    # 张量序列化 / 反序列化
    │   ├── p2p.py              # P2P 节点发现（UDP）
    │   └── codegen.py          # Protobuf 桩代码自动生成
    ├── serving/
    │   ├── api_server.py       # FastAPI OpenAI 兼容 API
    │   └── dashboard.py        # Web 监控仪表盘
    └── cli/
        └── main.py             # CLI 入口 (master/worker/standalone/serve/tune)
```

## 安全注意事项

- **跨公网部署时务必启用 TLS**：在配置文件中设置 `grpc.tls_cert_path`、`grpc.tls_key_path`
- 建议使用防火墙限制 gRPC 端口访问
- 生产环境建议在 API 层添加认证中间件

## 技术栈

| 组件 | 技术 |
|------|------|
| 深度学习框架 | PyTorch ≥ 2.1 (CPU / CUDA / MPS) |
| 模型加载 | HuggingFace Transformers ≥ 4.37 |
| 跨主机通信 | gRPC + Protocol Buffers |
| REST API | FastAPI + Uvicorn |
| 配置管理 | Pydantic v2 + YAML |
| CLI | Click |
| 权重量化 | torch.ao.quantization (INT8) |
| 聊天模板 | Jinja2 (可选) |
| 监控仪表盘 | 嵌入式 HTML/CSS/JS |

## 文档

详细文档位于 [`doc/`](doc/) 目录：

| 文档 | 说明 |
|------|------|
| [架构概览](doc/architecture.md) | 系统架构、组件关系、生成流程 |
| [推测解码](doc/speculative-decoding.md) | Draft-then-Verify 加速解码 |
| [KV 缓存压缩](doc/kv-cache.md) | INT8 量化、滑动窗口、H2O 驱逐、前缀缓存 |
| [连续批处理](doc/continuous-batching.md) | 迭代级请求调度 |
| [INT8 量化](doc/quantization.md) | 模型权重 INT8 动态量化 |
| [通信与 P2P](doc/communication.md) | gRPC 传输、TLS、UDP P2P 发现 |
| [自动调优](doc/auto-tuner.md) | 线程数和层分配自动优化 |
| [思维链](doc/thinking-chain.md) | `<think>` 块检测与可视化 |
| [监控仪表盘](doc/dashboard.md) | Web 实时监控面板 |
| [聊天模板](doc/chat-template.md) | 自适应对话格式渲染 |
| [部署指南](doc/deployment.md) | 安装、多主机部署、故障排查 |
| [API 参考](doc/api-reference.md) | OpenAI 兼容 REST API |
| [配置参考](doc/configuration.md) | 所有配置项详细说明 |

## License

Apache-2.0
