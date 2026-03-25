# 自动性能调优（Auto-Tuner）

## 概述

Auto-Tuner 通过自动化基准测试，优化两个关键性能参数：

1. **线程数** — 寻找 `torch.set_num_threads()` 的最优值
2. **层分配** — 基于逐层延迟分析，建议均衡的 Pipeline 分区方案

## 工作原理

### 线程调优

CPU 推理的性能高度依赖线程数设置。线程过少无法充分利用多核，线程过多则引起争用开销。

Auto-Tuner 的线程调优流程：

1. 生成候选线程数列表：`[1, 2, 4, 8, ..., CPU 核心数]`
2. 对每个候选值，设置 `torch.set_num_threads(n)` 后用第一层做基准测试
3. 每个候选运行 `benchmark_samples` 次（默认 3 次），取平均延迟
4. 选择延迟最低的线程数

### 层分配优化

不同 Transformer 层的计算量可能不同（如注意力头数、FFN 尺寸）。均匀分层可能导致某些 Stage 成为瓶颈。

Auto-Tuner 的分区优化流程：

1. **逐层 Profiling**：对每一层执行前向传播基准测试，获得精确延迟
2. **贪心分区**：以总延迟 / 阶段数为目标延迟，贪心地分配层到各 Stage
3. **保证约束**：每个 Stage 至少一层
4. **报告不均衡度**：`(max_stage - min_stage) / max_stage × 100%`

```
均匀分配:
  Stage 0: [Layer 0-13]  ── 45ms
  Stage 1: [Layer 14-27] ── 55ms
  不均衡: 18.2%

Auto-Tuner 分配:
  Stage 0: [Layer 0-15]  ── 50ms
  Stage 1: [Layer 16-27] ── 50ms
  不均衡: 0.0%
```

## 使用方式

### CLI 命令

```bash
# 自动调优并输出建议
cpl tune --config configs/qwen2_5_1_5b.yaml --num-stages 2

# 调优并保存优化后的配置
cpl tune --config configs/qwen2_5_1_5b.yaml --num-stages 2 \
    --save-config configs/qwen2_5_1_5b_tuned.yaml
```

### YAML 配置

```yaml
tuner:
  enabled: true           # 启用调优器
  benchmark_samples: 3     # 每个测试点重复次数
  auto_threads: true       # 启用线程数调优
  auto_partition: true     # 启用分区调优
```

### 配置参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | `false` | 是否启用自动调优 |
| `benchmark_samples` | int | `3` | 基准测试采样次数 |
| `auto_threads` | bool | `true` | 是否调优线程数 |
| `auto_partition` | bool | `true` | 是否调优层分配 |

## 实现细节

### `AutoTuner` 类

位于 `src/cpl/pipeline/tuner.py`：

#### 方法

| 方法 | 说明 |
|------|------|
| `tune_threads(layers, hidden_size)` | 基准测试各线程数，返回最优值 |
| `profile_layers(layers, hidden_size)` | 测量逐层延迟，返回延迟列表 |
| `suggest_partition(num_stages, latencies)` | 基于延迟数据计算均衡分区 |
| `apply_partition(partitions)` | 将分区方案应用到配置的 `pipeline.stages` |

#### 线程候选生成

```python
# 自动生成候选线程数
candidates = [1, 2, 4, 8, 16, ...]  # 2 的幂次
# 加入 CPU 核心数作为额外候选
candidates.append(os.cpu_count())
```

### `cpl tune` 命令流程

1. 加载完整模型到内存
2. 通过模型适配器提取 `ModelParts`（layers + hidden_size）
3. 调用 `tune_threads()` 寻找最优线程数
4. 调用 `profile_layers()` 获取逐层延迟
5. 调用 `suggest_partition()` 计算均衡分区
6. 调用 `apply_partition()` 更新配置
7. 可选：`--save-config` 将优化后的配置写入 YAML

### 输出示例

```
Threads=1 → avg layer latency 12.345 ms
Threads=2 → avg layer latency 7.123 ms
Threads=4 → avg layer latency 5.678 ms
Threads=8 → avg layer latency 6.234 ms
Auto-tuned threads: 4 (5.678 ms/layer)

Layer latencies: min=4.56 ms, max=6.78 ms, total=156.34 ms
Suggested partition: [(0, 16), (16, 28)]
Stage latencies (ms): [78.2, 78.14]
Imbalance: 0.1%
```

## 使用建议

1. **首次部署时运行**：`cpl tune` 可以快速找到最优配置
2. **硬件变更后重新调优**：不同 CPU 架构的最优线程数和层延迟不同
3. **benchmark_samples**：增加采样次数可提高结果稳定性，但耗时更长
4. **多 Stage 场景**：阶段数越多，均衡分区的收益越大
