# Web 监控仪表盘（Dashboard）

## 概述

CPL 内置了一个自包含的 Web 监控仪表盘，提供实时的推理集群状态可视化。仪表盘以嵌入式 HTML/JS 形式部署，无需额外的前端构建工具。

## 访问

仪表盘默认运行在 `http://<host>:8081`，Master 节点启动时自动启动。

```yaml
serving:
  monitor_port: 8081    # 仪表盘端口
```

## 功能面板

### 1. 吞吐量卡片

显示实时推理性能指标：

- **Decode tok/s** — 解码阶段每秒生成的 Token 数
- **Prefill tok/s** — 预填充阶段每秒处理的 Token 数

### 2. 请求统计

- **Total Requests** — 累计处理的请求总数
- **Prompt Tokens** — 累计处理的输入 Token 数
- **Generated Tokens** — 累计生成的输出 Token 数
- **Uptime** — 服务运行时间

### 3. 延迟分布

- **P50 Latency** — 延迟中位数
- **P99 Latency** — 延迟 99th 百分位

### 4. Pipeline 可视化

展示流水线各阶段的状态：

```
┌─────────┐  ┌─────────┐
│ Stage 0 │──│ Stage 1 │
│ L0-L13  │  │ L14-L27 │
│  ████   │  │  ████   │
└─────────┘  └─────────┘
```

每个 Stage 块显示：
- 阶段 ID
- 层范围
- 颜色编码表示负载状态

### 5. 批处理统计

- **Waiting** — 等待队列中的请求数
- **Running** — 正在运行的请求数
- **Max Batch Size** — 最大批大小

### 6. 前缀缓存统计

- **Entries** — 缓存条目数
- **Hit Rate** — 缓存命中率
- **Hits / Misses** — 命中/未命中计数

### 7. Worker 健康状态

逐 Worker 展示：

- 连接状态（绿色/红色指示灯）
- Stage ID 和层范围
- 内存使用量（GB）
- 活跃请求数

### 8. 配置展示

显示当前运行的关键配置：

- 模型名称
- Pipeline 阶段数
- 推测解码是否启用
- KV 缓存量化是否启用
- 前缀缓存是否启用
- P2P 发现是否启用

### 9. 推测解码统计

当推测解码启用时：

- **Acceptance Rate** — 候选 Token 接受率

## API 端点

仪表盘提供 JSON API，供第三方工具集成：

| 端点 | 方法 | 返回 |
|------|------|------|
| `/` | GET | 仪表盘 HTML 页面 |
| `/api/metrics` | GET | 性能指标快照 |
| `/api/workers` | GET | Worker 健康状态列表 |
| `/api/batch` | GET | 批处理统计 |
| `/api/cache` | GET | 前缀缓存统计 |
| `/api/config` | GET | 当前配置摘要 |

### 示例

```bash
# 获取性能指标
curl http://localhost:8081/api/metrics

# 获取 Worker 状态
curl http://localhost:8081/api/workers

# 获取缓存统计
curl http://localhost:8081/api/cache
```

## 技术实现

### 架构

- **后端**：FastAPI 应用，独立于主 API Server
- **前端**：嵌入在 Python 源码中的 HTML/CSS/JS
- **运行方式**：在守护线程中通过 Uvicorn 启动
- **自动刷新**：前端 JavaScript 每 3 秒轮询 API 更新数据

### 核心函数

位于 `src/cpl/serving/dashboard.py`：

| 函数/类 | 说明 |
|---------|------|
| `create_dashboard_app(config, ...)` | 创建 FastAPI 仪表盘应用 |
| `run_dashboard(config, get_metrics, ...)` | 在守护线程中启动仪表盘 |

### 启动流程

1. API Server (`api_server.py`) 启动时调用 `run_dashboard()`
2. `run_dashboard()` 创建 FastAPI 应用并在新线程中启动 Uvicorn
3. 仪表盘监听 `monitor_port`（默认 8081）
4. 主 API Server 监听 `port`（默认 8080）

```
Port 8080: FastAPI API Server (/v1/chat/completions, /health, ...)
Port 8081: FastAPI Dashboard  (/, /api/metrics, /api/workers, ...)
```

## UI 设计

仪表盘采用暗色主题设计，使用 CSS Grid 自适应布局：

- **配色方案**：深蓝背景 + 浅蓝强调色
- **状态指示**：绿色（正常）、黄色（警告）、红色（错误）
- **响应式布局**：自动适配不同屏幕尺寸
- **等宽字体**：数字和技术信息使用等宽字体显示
