# 部署与运维指南

## 部署模式

CPL 支持三种部署模式：

### 1. 单机模式（Standalone）

所有层在一台主机上运行，无 gRPC 通信开销。适合开发测试。

```bash
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml -i
```

### 2. 双机模式（Master + Worker）

模型按层拆分到两台主机。最常见的部署方式。

```bash
# Host B: 启动 Worker
cpl worker --config configs/qwen2_5_1_5b.yaml --stage-id 1 --port 50051

# Host A: 启动 Master
cpl master --config configs/qwen2_5_1_5b.yaml
```

### 3. 多机模式（Master + N Workers）

支持 2+ 台主机。增加 `pipeline.num_stages` 和对应的 `workers` 配置。

### 4. GPU / 异构硬件模式

支持在 GPU 上运行推理，或混合使用 CPU + GPU。

```bash
# 单机 GPU 推理
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml --device cuda -i

# 自动选择最佳设备
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml --device auto -i

# 异构多机：Master on GPU, Worker on CPU
cpl worker --config configs/qwen2_5_1_5b.yaml --stage-id 1 --device cpu
cpl master --config configs/qwen2_5_1_5b.yaml --device cuda:0

# 多 GPU 分片（使用 GPU 配置文件）
cpl standalone --config configs/qwen2_5_1_5b_gpu.yaml -i
```

每个阶段可以分配到不同设备，张量在阶段之间自动迁移。

---

## 快速开始

### 环境要求

| 组件 | 最低版本 |
|------|---------|
| Python | 3.10+ |
| PyTorch | ≥ 2.1 |
| Transformers | ≥ 4.37 |
| 内存 | 每台主机至少 4GB（取决于模型和分片） |
| GPU（可选） | NVIDIA CUDA 11.8+ 或 Apple MPS（macOS 12.3+） |

### 安装

```bash
# 克隆项目
git clone <repo-url> CPL && cd CPL

# 安装（推荐使用虚拟环境）
python -m venv venv && source venv/bin/activate
pip install -e .

# 生成 gRPC 协议文件（首次运行自动生成，也可手动执行）
make proto
```

### 依赖列表

核心依赖在 `pyproject.toml` 中定义：

- `torch >= 2.1`
- `transformers >= 4.37`
- `grpcio`, `grpcio-tools`, `protobuf`
- `fastapi`, `uvicorn`
- `pydantic >= 2.0`
- `click`
- `pyyaml`
- `jinja2`（可选，聊天模板 Jinja2 渲染）

---

## 配置文件

### 预置配置

| 文件 | 说明 |
|------|------|
| `configs/qwen2_5_1_5b.yaml` | Qwen2.5-1.5B 双机配置（CPU）|
| `configs/qwen2_5_1_5b_standalone.yaml` | Qwen2.5-1.5B 单机配置（CPU）|
| `configs/qwen2_5_1_5b_gpu.yaml` | Qwen2.5-1.5B GPU 异构配置 |
| `configs/qwen2_5_1_5b_pp4.yaml` | Qwen2.5-1.5B 4 阶段流水线配置 |
| `configs/qwen3_0_6b.yaml` | Qwen3-0.6B 配置 |

### 配置示例（双机部署）

```yaml
model:
  model_name_or_path: "Qwen/Qwen2.5-1.5B-Instruct"
  dtype: "float32"

pipeline:
  num_stages: 2
  stages:
    - stage_id: 0
      layer_start: 0
      layer_end: 14
      is_first: true
      is_last: false
    - stage_id: 1
      layer_start: 14
      layer_end: 28
      is_first: false
      is_last: true

grpc:
  host: "0.0.0.0"
  port: 50051
  max_message_size: 268435456
  timeout_seconds: 300

serving:
  host: "0.0.0.0"
  port: 8080
  max_concurrent_requests: 32
  monitor_port: 8081

workers:
  - address: "192.168.1.100:50051"
    stage_id: 1

role: "master"
stage_id: 0
```

---

## CLI 命令参考

### `cpl master`

启动 Master 节点（Stage 0 + API Server）。

```bash
cpl master --config <yaml> [--log-level DEBUG] [--enable-speculative] [--quantize int8] [--device cuda] [--pp-size 4]
```

| 参数 | 说明 |
|------|------|
| `--config, -c` | YAML 配置文件路径（必须） |
| `--log-level` | 日志级别覆盖 |
| `--enable-speculative` | 启用推测解码 |
| `--quantize int8` | 启用 INT8 权重量化 |
| `--device` | 设备覆盖：`cpu`, `cuda`, `cuda:N`, `mps`, `auto` |
| `--pp-size` | 覆盖流水线并行阶段数，自动重新分区 |

### `cpl worker`

启动 Worker 节点。

```bash
cpl worker --config <yaml> --stage-id <n> [--port 50051] [--log-level INFO] [--device cuda:1]
```

| 参数 | 说明 |
|------|------|
| `--config, -c` | YAML 配置文件路径（必须） |
| `--stage-id` | 流水线阶段 ID（必须） |
| `--port` | gRPC 端口覆盖 |
| `--log-level` | 日志级别覆盖 |
| `--device` | 设备覆盖：`cpu`, `cuda`, `cuda:N`, `mps`, `auto` |

### `cpl standalone`

单机模式运行，支持任意 PP size。

```bash
cpl standalone --config <yaml> [-i] [-p "prompt"] [--quantize int8] [--device auto] [--pp-size 4]
```

| 参数 | 说明 |
|------|------|
| `--config, -c` | YAML 配置文件路径（必须） |
| `--prompt, -p` | 一次性生成的 Prompt |
| `--interactive, -i` | 交互式 REPL 模式 |
| `--quantize int8` | 启用 INT8 权重量化 |
| `--device` | 设备覆盖：`cpu`, `cuda`, `cuda:N`, `mps`, `auto` |
| `--pp-size` | 流水线阶段数，支持多阶段本地执行（无需 gRPC）|

### `cpl serve`

快速启动完整服务栈（Master + API）。

```bash
cpl serve --config <yaml> [--host 0.0.0.0] [--port 8080] [--enable-speculative] [--quantize int8]
```

### `cpl tune`

自动性能调优。

```bash
cpl tune --config <yaml> [--num-stages 2] [--save-config tuned.yaml]
```

---

## 部署步骤

### 多主机部署流程

```
1. 准备配置文件
   └─ 修改 workers 地址为实际 IP
   
2. 启动所有 Worker（从最后一个 Stage 开始）
   └─ Host C: cpl worker --stage-id 2
   └─ Host B: cpl worker --stage-id 1

3. 启动 Master
   └─ Host A: cpl master --config ...

4. 验证
   └─ curl http://Host-A:8080/health
   └─ 打开 http://Host-A:8081 查看仪表盘
```

### 使用部署脚本

```bash
# 自动在远程主机部署 Worker
bash scripts/deploy.sh <worker-host> <stage-id> <grpc-port> <config-file>
```

---

## 网络配置

### 防火墙规则

| 端口 | 协议 | 用途 | 谁需要访问 |
|------|------|------|-----------|
| 8080 | TCP | REST API | 客户端 |
| 8081 | TCP | 监控仪表盘 | 管理员 |
| 50051 | TCP | gRPC 通信 | Master ↔ Worker |
| 50060 | UDP | P2P 发现 | Worker ↔ Master |

### TLS 配置（跨公网必须）

```yaml
grpc:
  tls_cert_path: "/path/to/server.crt"
  tls_key_path: "/path/to/server.key"
  tls_ca_path: "/path/to/ca.crt"
```

---

## 日志

### 日志格式

CPL 支持两种日志格式：

**纯文本格式（默认）：**

```
2024-01-01 12:00:00 | INFO    | cpl.pipeline.engine | Pipeline engine started
```

**JSON 格式（适合日志收集系统）：**

```json
{"ts":"2024-01-01T12:00:00","level":"INFO","logger":"cpl.pipeline.engine","msg":"Pipeline engine started"}
```

### 日志级别

通过 CLI `--log-level` 或配置文件 `log_level` 设置：
- `DEBUG` — 详细调试信息
- `INFO` — 正常运行信息（默认）
- `WARNING` — 警告信息
- `ERROR` — 错误信息

### 被静默的库

以下第三方库的日志默认设为 WARNING 级别：
- urllib3, httpx, httpcore, grpc, asyncio

---

## 监控

### 健康检查

```bash
# API Server 健康检查
curl http://localhost:8080/health

# Worker gRPC 健康检查（通过 Dashboard API）
curl http://localhost:8081/api/workers
```

### 性能指标

```bash
# 获取性能指标
curl http://localhost:8080/metrics

# 指标字段说明
{
  "uptime_s": 3600,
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

### Web 仪表盘

浏览器访问 `http://<master-host>:8081` 查看实时监控面板。

详见 [dashboard.md](dashboard.md)。

---

## 故障排查

### 常见问题

| 问题 | 可能原因 | 解决方案 |
|------|---------|---------|
| Worker 连接失败 | 防火墙/地址配置错误 | 检查防火墙规则和 workers 地址 |
| 内存不足 | 模型过大 | 增加 num_stages 或启用 INT8 量化 |
| 推理速度慢 | 线程数不优 | 运行 `cpl tune` 自动调优 |
| 模型加载失败 | 路径错误或磁盘空间不足 | 检查 model_name_or_path |
| gRPC 超时 | 网络延迟过高 | 增大 timeout_seconds |
