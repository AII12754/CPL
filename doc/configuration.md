# 完整配置参考

## 概述

CPL 使用 YAML 配置文件管理所有运行参数。所有配置通过 Pydantic v2 模型校验，支持编程式构造和 YAML 文件加载。

## 顶级配置结构

```yaml
model:            # 模型配置
pipeline:         # 流水线配置
grpc:             # gRPC 传输配置
serving:          # REST API 配置
generation:       # 默认生成参数
speculative:      # 推测解码配置
kv_cache:         # KV 缓存压缩配置
prefix_cache:     # 前缀缓存配置
p2p:              # P2P 发现配置
tuner:            # 自动调优配置
workers:          # Worker 连接信息列表
role:             # 节点角色
stage_id:         # 当前阶段 ID
log_level:        # 日志级别
```

---

## `model` — 模型配置

```yaml
model:
  model_name_or_path: "Qwen/Qwen2.5-1.5B-Instruct"
  dtype: "float32"
  max_seq_length: 4096
  trust_remote_code: true
  quantization: null
  device: "cpu"
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_name_or_path` | str | **必填** | HuggingFace 模型名或本地路径 |
| `dtype` | str | `"float32"` | 数据类型：`float32`, `float16`, `bfloat16` |
| `max_seq_length` | int | `4096` | 最大序列长度 |
| `trust_remote_code` | bool | `true` | 是否信任远程代码 |
| `quantization` | str\|null | `null` | 量化方式：`"int8"` 或 `null` |
| `device` | str | `"cpu"` | 推理设备：`"cpu"`, `"cuda"`, `"cuda:N"`, `"mps"`, `"auto"` |

> **设备说明**：
> - `"cpu"` — 纯 CPU 推理（默认）
> - `"cuda"` 或 `"cuda:0"` — 使用第一块 NVIDIA GPU
> - `"cuda:N"` — 使用第 N 块 GPU（多卡场景）
> - `"mps"` — Apple Silicon GPU 加速（macOS 12.3+）
> - `"auto"` — 自动检测并使用最佳可用设备（CUDA > MPS > CPU）
>
> GPU 推理建议搭配 `dtype: "float16"` 或 `"bfloat16"` 以节省显存。

---

## `pipeline` — 流水线配置

```yaml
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
```

### PipelineConfig

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `num_stages` | int | `1` | 流水线阶段总数（PP size），范围 1 – 模型层数 |
| `stages` | List[StageConfig] | `[]` | 各阶段配置（为空时自动均分）|

> **PP size 自由配置**：
> - `num_stages = 1` — 单阶段（standalone）
> - `num_stages = 2` — 双阶段（最常见）
> - `num_stages = 4, 7, 14, 28` — 任意分段，只要每阶段至少 1 层
> - 可通过 CLI `--pp-size N` 动态覆盖
> - 省略 `stages` 时自动均分层数，也可手动指定每阶段的层范围
>
> **验证规则**：
> - `stage_id` 必须从 0 开始连续编号
> - 层范围不得有间隙或重叠
> - 总层数必须覆盖模型所有层

### StageConfig

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `stage_id` | int | **必填** | 阶段 ID |
| `layer_start` | int | **必填** | 起始层（包含）|
| `layer_end` | int | **必填** | 终止层（不包含）|
| `is_first` | bool | `false` | 是否为第一阶段（需要 Embedding）|
| `is_last` | bool | `false` | 是否为最后阶段（需要 Norm + LM Head）|
| `device` | str | `""` | 该阶段的设备覆盖，为空则继承 `model.device` |

> **异构部署**：不同阶段可以放在不同设备上，例如 Stage 0 在 `cuda:0`、Stage 1 在 `cuda:1`，
> 或 Stage 0 在 GPU、Stage 1 在 CPU。输入张量会自动在设备间迁移。

### 自动分区

若 `stages` 为空，调用 `PipelineConfig.auto_partition(num_layers)` 自动均分：

```python
config.pipeline.num_stages = 4
config.pipeline.auto_partition(num_layers=28)
# Stage 0: [0, 7), Stage 1: [7, 14), Stage 2: [14, 21), Stage 3: [21, 28)
```

或用 CLI 动态指定 PP size：

```bash
# 自动 4 阶段均分
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml --pp-size 4 -i

# 自动 7 阶段均分
cpl standalone --config configs/qwen2_5_1_5b_standalone.yaml --pp-size 7 -i
```

---

## `grpc` — gRPC 传输配置

```yaml
grpc:
  host: "0.0.0.0"
  port: 50051
  max_message_size: 268435456
  tls_cert_path: null
  tls_key_path: null
  tls_ca_path: null
  keepalive_time_ms: 30000
  keepalive_timeout_ms: 10000
  timeout_seconds: 300.0
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `host` | str | `"0.0.0.0"` | gRPC 监听地址 |
| `port` | int | `50051` | gRPC 监听端口 |
| `max_message_size` | int | `268435456` | 最大消息大小（256 MiB）|
| `tls_cert_path` | str\|null | `null` | TLS 证书路径 |
| `tls_key_path` | str\|null | `null` | TLS 私钥路径 |
| `tls_ca_path` | str\|null | `null` | CA 证书路径 |
| `keepalive_time_ms` | int | `30000` | Keepalive 发送间隔（ms）|
| `keepalive_timeout_ms` | int | `10000` | Keepalive 超时（ms）|
| `timeout_seconds` | float | `300.0` | 单次 RPC 超时（秒）|

---

## `serving` — REST API 配置

```yaml
serving:
  host: "0.0.0.0"
  port: 8080
  max_concurrent_requests: 64
  request_timeout: 300.0
  monitor_port: 8081
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `host` | str | `"0.0.0.0"` | API 监听地址 |
| `port` | int | `8080` | API 监听端口 |
| `max_concurrent_requests` | int | `64` | 最大并发请求数 |
| `request_timeout` | float | `300.0` | 请求超时时间（秒）|
| `monitor_port` | int | `8081` | Web 监控仪表盘端口 |

---

## `generation` — 默认生成参数

```yaml
generation:
  max_new_tokens: 512
  temperature: 0.7
  top_p: 0.9
  top_k: 50
  repetition_penalty: 1.0
  do_sample: true
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_new_tokens` | int | `512` | 默认最大生成 Token 数 |
| `temperature` | float | `0.7` | 采样温度 |
| `top_p` | float | `0.9` | Nucleus 采样阈值 |
| `top_k` | int | `50` | Top-K 采样 |
| `repetition_penalty` | float | `1.0` | 重复惩罚系数 |
| `do_sample` | bool | `true` | 是否采样（false = 贪心解码）|

> 这些值可被单次 API 请求中的参数覆盖。

---

## `speculative` — 推测解码配置

```yaml
speculative:
  enabled: false
  draft_model: "Qwen/Qwen3-0.6B"
  draft_dtype: "float32"
  num_speculative_tokens: 5
  draft_device: "cpu"
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | `false` | 是否启用推测解码 |
| `draft_model` | str | `""` | Draft 模型路径 |
| `draft_dtype` | str | `"float32"` | Draft 模型数据类型 |
| `num_speculative_tokens` | int | `5` | 每步候选 Token 数 (K) |
| `draft_device` | str | `"cpu"` | Draft 模型运行设备 |

详见 [speculative-decoding.md](speculative-decoding.md)

---

## `kv_cache` — KV 缓存配置

```yaml
kv_cache:
  quantize: false
  max_cache_tokens: 0
  eviction_policy: "lru"
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `quantize` | bool | `false` | 是否启用 INT8 KV 缓存量化 |
| `max_cache_tokens` | int | `0` | 滑动窗口大小（0 = 不限）|
| `eviction_policy` | str | `"lru"` | 驱逐策略：`"lru"` 或 `"heavy_hitter"` |

详见 [kv-cache.md](kv-cache.md)

---

## `prefix_cache` — 前缀缓存配置

```yaml
prefix_cache:
  enabled: true
  max_entries: 128
  min_prefix_length: 16
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | `true` | 是否启用前缀缓存 |
| `max_entries` | int | `128` | 最大缓存条目数 |
| `min_prefix_length` | int | `16` | 最小匹配前缀长度（Token 数）|

详见 [kv-cache.md](kv-cache.md)

---

## `p2p` — P2P 发现配置

```yaml
p2p:
  enabled: false
  discovery_port: 50060
  announce_interval: 10
  bootstrap_peers: []
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | `false` | 是否启用 P2P 发现 |
| `discovery_port` | int | `50060` | UDP 发现端口 |
| `announce_interval` | int | `10` | 心跳公告间隔（秒）|
| `bootstrap_peers` | List[str] | `[]` | 引导 Peer 地址列表 |

详见 [communication.md](communication.md)

---

## `tuner` — 自动调优配置

```yaml
tuner:
  enabled: false
  benchmark_samples: 3
  auto_threads: true
  auto_partition: true
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | `false` | 是否启用自动调优 |
| `benchmark_samples` | int | `3` | 基准测试采样次数 |
| `auto_threads` | bool | `true` | 启用线程数调优 |
| `auto_partition` | bool | `true` | 启用层分配调优 |

详见 [auto-tuner.md](auto-tuner.md)

---

## `workers` — Worker 连接列表

```yaml
workers:
  - address: "192.168.1.100:50051"
    stage_id: 1
  - address: "192.168.1.101:50051"
    stage_id: 2
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `address` | str | Worker 的 gRPC 地址（host:port）|
| `stage_id` | int | Worker 负责的流水线阶段 ID |

---

## 顶级参数

```yaml
role: "master"       # "master" 或 "worker"
stage_id: 0          # 当前节点的阶段 ID
log_level: "INFO"    # 日志级别
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `role` | str | `"master"` | 节点角色 |
| `stage_id` | int | `0` | 当前阶段 ID |
| `log_level` | str | `"INFO"` | 日志级别 |

---

## 校验规则

- 当 `role == "master"` 且 `pipeline.num_stages > 1` 时，必须配置 `workers` 或启用 `p2p.enabled`
- Stage 的 `layer_start` 和 `layer_end` 需要覆盖模型的所有层且不重叠

---

## I/O 方法

```python
from cpl.config import CPLConfig

# 从 YAML 加载
config = CPLConfig.from_yaml("configs/qwen2_5_1_5b.yaml")

# 保存到 YAML
config.to_yaml("configs/output.yaml")

# 编程式构造
config = CPLConfig(
    model=ModelConfig(model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct"),
    pipeline=PipelineConfig(num_stages=2),
)
```
