# gRPC 通信与 P2P 节点发现

## 概述

CPL 的通信层负责在分布式 Pipeline 的各阶段之间传输张量数据。包含两个主要子系统：

1. **gRPC 传输** — 基于 gRPC + Protocol Buffers 的可靠张量传输，支持 TLS 加密
2. **P2P 节点发现** — 基于 UDP 广播的自动节点发现，简化多主机部署

---

## gRPC 传输

### 架构

```
Master Node                              Worker Node
┌──────────────────┐                    ┌────────────────────┐
│  WorkerClient    │ ── gRPC channel ──▶│ PipelineWorkerServicer │
│  (grpc_client.py)│    (TLS optional)  │ (grpc_server.py)       │
│                  │◀── response ───────│                        │
└──────────────────┘                    └────────────────────┘
```

### RPC 服务定义

`PipelineWorker` 服务提供 7 个 RPC 方法：

| RPC | 用途 | 调用方 |
|-----|------|--------|
| `Forward` | 单次前向传播 | Master → Worker |
| `BatchForward` | 批量前向传播 | Master → Worker |
| `HealthCheck` | 健康检查 | Master → Worker |
| `ResetCache` | 清除指定请求的 KV 缓存 | Master → Worker |
| `RollbackCache` | 推测解码拒绝后回滚 KV 缓存 | Master → Worker |
| `RebalanceLayers` | 动态调整层分配 | Master → Worker |
| `Shutdown` | 优雅关机 | Master → Worker |

### 张量序列化

`communication/serialization.py` 提供高效的张量序列化：

```
torch.Tensor ──▶ numpy ──▶ bytes ──▶ TensorData (protobuf)
                                         ├── data: bytes
                                         ├── shape: [int64]
                                         └── dtype: str
```

特殊处理：
- `bfloat16` 在序列化时转为 `float32`（NumPy 不原生支持 bf16），反序列化时恢复

### 配置

```yaml
grpc:
  host: "0.0.0.0"
  port: 50051
  max_message_size: 268435456   # 256 MiB
  timeout_seconds: 300
  keepalive_time_ms: 30000
  keepalive_timeout_ms: 10000

  # TLS 加密（跨公网部署必须配置）
  tls_cert_path: "/path/to/server.crt"
  tls_key_path: "/path/to/server.key"
  tls_ca_path: "/path/to/ca.crt"
```

### TLS 安全

跨公网部署时**强烈建议**启用 TLS：

1. 生成 CA 证书和服务器证书
2. 在 YAML 配置中填写证书路径
3. Master 和 Worker 使用相同的 CA 证书

```bash
# 生成自签名证书（测试用）
openssl req -x509 -newkey rsa:4096 -keyout server.key -out server.crt -days 365 -nodes
```

### gRPC 客户端

`WorkerClient`（`communication/grpc_client.py`）提供类型化的客户端 API：

| 方法 | 说明 |
|------|------|
| `connect()` | 打开 gRPC 通道（幂等） |
| `close()` | 关闭通道 |
| `wait_for_ready(timeout)` | 阻塞直到 Worker 就绪 |
| `forward(request_id, hidden_states, is_prefill)` | 单次前向 |
| `batch_forward(...)` | 批量前向 |
| `health_check()` | 获取 Worker 健康状态 |
| `reset_cache(request_id)` | 清除 KV 缓存 |
| `rollback_cache(request_id, position)` | 回滚 KV 缓存 |
| `shutdown()` | 优雅关机 |

### Protobuf 桩代码自动生成

`communication/codegen.py` 提供了按需生成功能：

- 首次导入时自动检查 `_generated/pipeline_pb2.py` 是否存在
- 缺失时自动运行 `grpc_tools.protoc` 编译 `proto/pipeline.proto`
- 修复生成代码中的相对导入
- 也可手动生成：`make proto` 或 `bash scripts/generate_proto.sh`

---

## P2P 节点发现

### 概述

手动配置 Worker 地址在动态环境中不够灵活。P2P 发现允许 Worker 节点**自动注册**到 Master，无需在配置文件中预先声明。

### 协议

```
Worker                                    Master
┌────────────┐                           ┌────────────────────┐
│ PeerAnnouncer│                          │ PeerDiscoveryListener│
│            │ ── UDP broadcast ──────▶  │                    │
│            │    {"addr":"host:50051",  │   更新 peer table  │
│            │     "stage":1,            │                    │
│            │     "device":"cpu"}       │                    │
│            │                           │                    │
│            │ ── 每 10s 重发 ──────────▶ │ 30s 未收到 → stale │
└────────────┘                           └────────────────────┘
```

**协议细节：**

- **魔术前缀**：`b"CPL-P2P-V1"` + JSON 负载
- **传输**：UDP 数据报（最大 1024 bytes）
- **广播**：LAN 广播 + 显式 Bootstrap Peer
- **失活检测**：30 秒未收到心跳则标记为 stale 并移除

### 配置

```yaml
p2p:
  enabled: true               # 启用 P2P 发现
  discovery_port: 50060        # UDP 发现端口
  announce_interval: 10        # 心跳间隔（秒）
  bootstrap_peers:             # 跨子网引导节点
    - "192.168.1.100:50060"
```

### 组件

#### `PeerAnnouncer`

在 Worker 节点上运行，定期发送 UDP 心跳：

- `start()` / `stop()` — 启动/停止后台线程
- 向 `<broadcast>` 和所有 bootstrap peers 发送公告

#### `PeerDiscoveryListener`

在 Master 节点上运行，监听 Worker 心跳：

- `start()` / `stop()` — 启动/停止监听线程
- `get_peers()` — 获取所有活跃（非 stale）Peer
- `get_peers_by_stage()` — 按 Stage ID 分组获取 Peer

#### `PeerInfo`

描述一个已发现的 Peer 节点：

| 字段 | 类型 | 说明 |
|------|------|------|
| `address` | str | gRPC 地址（host:port）|
| `stage_id` | int | 流水线阶段 ID |
| `device` | str | 设备类型（"cpu"）|
| `last_seen` | float | 最后心跳时间 |
| `is_stale` | bool | 超过 30s 未心跳 |

### 与手动配置的关系

- P2P 发现和手动 `workers` 配置可以共存
- 若 `workers` 为空且 `p2p.enabled = true`，Master 仅通过发现获取 Worker
- 若两者都配置，手动配置的 Worker 优先使用
