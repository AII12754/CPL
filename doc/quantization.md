# INT8 模型量化

## 概述

CPL 支持 INT8 动态量化（Dynamic Quantization），在模型加载时将 `nn.Linear` 层的权重从 FP32 压缩到 INT8，减少约 4 倍内存占用，代价是微小的精度损失。

> 注意：此处的"模型量化"指**权重量化**（加载时一次性应用），与 KV 缓存量化（运行时动态压缩）是独立的特性。

## 工作原理

### 动态量化

CPL 使用 PyTorch 的 `torch.ao.quantization.quantize_dynamic` API：

- **量化目标**：仅量化 `nn.Linear` 层（Transformer 中的最大参数来源）
- **权重**：INT8（qint8），4 倍压缩
- **激活值**：保持 FP32，在推理时动态量化/反量化
- **应用时机**：模型加载后、层拆分前

```
原始模型                     量化后
┌─────────────────┐         ┌─────────────────┐
│ Linear (FP32)   │   ──▶   │ Linear (INT8)   │
│ weight: 4 bytes │         │ weight: 1 byte  │
│ per element     │         │ per element     │
├─────────────────┤         ├─────────────────┤
│ LayerNorm (FP32)│   ──▶   │ LayerNorm (FP32)│  ← 不量化
│ Embedding (FP32)│   ──▶   │ Embedding (FP32)│  ← 不量化
└─────────────────┘         └─────────────────┘
```

### 内存节省

以 Qwen2.5-1.5B 为例（约 1.5B 参数，~6GB FP32）：

| 组件 | FP32 | INT8 |
|------|------|------|
| Linear 权重 | ~5.4 GB | ~1.35 GB |
| 其他参数 | ~0.6 GB | ~0.6 GB |
| **总计** | **~6.0 GB** | **~1.95 GB** |

> 实际压缩比约 3-4x，取决于模型架构。

## 配置

### YAML 配置

```yaml
model:
  model_name_or_path: "Qwen/Qwen2.5-1.5B-Instruct"
  quantization: "int8"    # 启用 INT8 量化
```

### CLI 参数

```bash
# Master 模式
cpl master --config config.yaml --quantize int8

# 单机模式
cpl standalone --config config.yaml --quantize int8

# 快速服务模式
cpl serve --config config.yaml --quantize int8
```

## 实现细节

### 核心函数

位于 `src/cpl/models/quantization.py`：

#### `quantize_model(model, method="int8")`

对模型执行动态 INT8 量化：

```python
from cpl.models.quantization import quantize_model

# 在层拆分之前调用
model = quantize_model(model, method="int8")
```

- 内部调用 `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`
- 日志记录原始大小、量化后大小和压缩比

#### `estimate_memory_savings(model, method="int8")`

在不实际量化的情况下估算内存节省：

```python
from cpl.models.quantization import estimate_memory_savings

stats = estimate_memory_savings(model, method="int8")
# {'original_mb': 6000.0, 'estimated_mb': 1950.0, 'reduction': 3.08}
```

### 与模型加载的集成

在 `models/loader.py` 的 `load_and_split()` 流程中：

1. 加载完整 HuggingFace 模型
2. **若 `model.quantization == "int8"`**：调用 `quantize_model()` 量化全模型
3. 获取模型适配器，提取 `ModelParts`
4. 按 Stage 配置拆分层

## 注意事项

1. **精度影响**：INT8 量化在大多数任务上精度损失可忽略，但在数学推理等高精度场景可能有轻微影响
2. **CPU 专用**：`torch.ao.quantization.quantize_dynamic` 目前主要针对 CPU 优化
3. **不可逆**：量化后的模型无法恢复为 FP32（如需切换，须重新加载原始模型）
4. **与 KV 缓存量化独立**：模型权重量化和 KV 缓存 INT8 压缩是两个独立特性，可以分别或同时启用
