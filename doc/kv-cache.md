# KV 缓存压缩与前缀缓存

## 概述

CPL 提供两层 KV 缓存优化策略：

1. **KV Cache 压缩** — 将 FP32 KV 张量量化为 INT8，减少约 4 倍内存占用
2. **前缀缓存共享** — 对相同前缀（如系统提示词）的 KV 状态进行缓存复用，跳过重复 Prefill

这两个特性可以独立使用，也可以组合启用。

---

## KV Cache INT8 量化

### 原理

Transformer 模型在推理时需要缓存每层的 Key 和 Value 张量。对于长序列，KV Cache 会占据大量内存。CPL 的 `QuantizedKVCache` 将 FP32 KV 张量实时压缩为 INT8：

- **量化方式**：对称的逐通道量化（Per-channel symmetric quantization）
- **量化公式**：`scale = amax / 127`，`q = round(tensor / scale).clamp(-128, 127)`
- **反量化**：`tensor = q.float() * scale`
- **精度代价**：反量化引入微小误差，但对最终生成质量影响极小

### 内存节省

| 数据类型 | 每个元素字节 | 相对大小 |
|---------|------------|---------|
| FP32 | 4 bytes | 100% |
| INT8 + Scale | ~1.25 bytes | ~31% |

### 配置

```yaml
kv_cache:
  quantize: true          # 启用 INT8 KV 缓存
  max_cache_tokens: 0     # 滑动窗口大小（0 = 不限）
  eviction_policy: "lru"  # 驱逐策略
```

---

## 缓存驱逐策略

当 `max_cache_tokens` 设置为非零值时，KV 缓存会在达到限制后触发驱逐。CPL 支持两种驱逐策略：

### 1. 滑动窗口（LRU）

```yaml
kv_cache:
  max_cache_tokens: 2048
  eviction_policy: "lru"
```

仅保留最近的 `max_cache_tokens` 个 Token 的 KV 状态。超出窗口的早期 Token 被丢弃。

**适用场景**：长对话历史中，早期 Token 对当前生成影响较小。

### 2. Heavy-Hitter Oracle（H2O）

```yaml
kv_cache:
  max_cache_tokens: 2048
  eviction_policy: "heavy_hitter"
```

基于注意力分数的智能驱逐策略：

- **保留两类 Token**：
  1. 累积注意力分数最高的 `budget` 个 Token（"重击者"）
  2. 最近 `recent_window`（默认 64）个 Token（保证局部上下文）
- **驱逐**其余注意力分数低的 Token

> 参考文献：*H2O: Heavy-Hitter Oracle for Efficient Generative Inference* (Zhang et al., 2023)

**适用场景**：需要保留关键信息（如答案线索）同时限制缓存大小的长文本理解任务。

---

## 前缀缓存（Prefix Cache）

### 原理

在实际部署中，许多请求共享相同的系统提示词（System Prompt）。系统提示词的 KV 状态在模型参数不变时是确定性的。前缀缓存将这些 KV 状态保存在 LRU 缓存中，新请求只需匹配前缀并克隆缓存，跳过昂贵的 Prefill 计算。

```
请求 1: [system_prompt] + [user_msg_1]
          ^^^^^^^^^^^^^^
          首次计算 KV，存入缓存

请求 2: [system_prompt] + [user_msg_2]
          ^^^^^^^^^^^^^^
          命中缓存，直接克隆 KV ✓

请求 3: [system_prompt] + [user_msg_3]
          ^^^^^^^^^^^^^^
          命中缓存，直接克隆 KV ✓
```

### 匹配机制

- **逐 Token 前缀比较**：寻找缓存中最长匹配的 Token 前缀
- **最小前缀长度**：低于 `min_prefix_length` 的匹配不计为命中（避免噪声匹配）
- **线程安全**：使用 `threading.Lock` 保护并发访问

### 配置

```yaml
prefix_cache:
  enabled: true           # 启用前缀缓存
  max_entries: 128         # 最大缓存条目数
  min_prefix_length: 16    # 最小匹配前缀长度（Token 数）
```

### 配置参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | `true` | 是否启用前缀缓存 |
| `max_entries` | int | `128` | LRU 缓存最大条目数 |
| `min_prefix_length` | int | `16` | 匹配前缀最少 Token 数 |

### 监控

前缀缓存的命中率可通过以下方式查看：

- **Dashboard**：仪表盘的「Prefix Cache」面板展示命中/未命中计数和命中率
- **API**：`GET /metrics` 端点
- **Dashboard API**：`GET :8081/api/cache` 返回缓存统计

---

## 实现细节

### KV 缓存相关类

| 类名 | 位置 | 用途 |
|------|------|------|
| `QuantizedKVEntry` | `pipeline/kv_cache.py` | 单层 INT8 KV 存储 |
| `QuantizedKVCache` | `pipeline/kv_cache.py` | DynamicCache 替代品 |
| `SlidingWindowEviction` | `pipeline/kv_cache.py` | 滑动窗口驱逐 |
| `HeavyHitterEviction` | `pipeline/kv_cache.py` | H2O 注意力驱逐 |
| `PrefixCache` | `pipeline/prefix_cache.py` | LRU 前缀 KV 共享 |

### 关键方法

- `QuantizedKVCache.update(key, value, layer_idx)` — 追加新 KV 并返回完整反量化结果
- `QuantizedKVCache.get_seq_length(layer_idx)` — 获取缓存序列长度
- `PrefixCache.lookup(token_ids)` — 查找最长匹配前缀
- `PrefixCache.store(token_ids, kv_states)` — 存储 KV 状态
