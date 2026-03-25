"""Model downloading, loading, and layer-level splitting.

The :func:`load_and_split` function is the primary entry-point.  It:

1. Downloads / loads weights via HuggingFace ``transformers``.
2. Uses the registered :mod:`cpl.models.registry` adapter to decompose the
   model into embedding, layers, norm, and lm_head.
3. Builds a :class:`cpl.pipeline.stage.PipelineStage` for the requested
   ``stage_id``, keeping only the required parameters in memory.
"""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cpl.models.registry import get_adapter
from cpl.utils.device import resolve_device, move_module_to_device, log_device_info

if TYPE_CHECKING:
    from cpl.config import CPLConfig, StageConfig
    from cpl.pipeline.stage import PipelineStage

logger = logging.getLogger(__name__)

# ── Torch dtype mapping ─────────────────────────────────────────────────────

_DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _resolve_dtype(name: str) -> torch.dtype:
    key = name.lower().strip()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{name}'. Choose from {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


# ── Public helpers ───────────────────────────────────────────────────────────


def load_tokenizer(config: "CPLConfig") -> AutoTokenizer:
    """Load and return the tokenizer for the configured model."""
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_name_or_path,
        trust_remote_code=config.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_and_split(config: "CPLConfig") -> "PipelineStage":
    """Load model and return a :class:`PipelineStage` for this node's assigned layers.

    Only the parameters belonging to the assigned stage are kept; everything
    else is deleted to conserve memory.  The stage is then moved to the
    target device (CPU / CUDA / MPS) as specified in the configuration.
    """
    from cpl.pipeline.stage import PipelineStage

    stage_cfg = _find_stage_config(config)
    dtype = _resolve_dtype(config.model.dtype)

    # Resolve target device for this stage
    device_str = config.resolve_device_for_stage(stage_cfg.stage_id)
    if device_str == "auto":
        from cpl.utils.device import best_available_device
        target_device = best_available_device()
    else:
        target_device = resolve_device(device_str)

    log_device_info()

    logger.info(
        "Loading model '%s' (dtype=%s) for stage %d [layers %d–%d) → device %s ...",
        config.model.model_name_or_path,
        dtype,
        stage_cfg.stage_id,
        stage_cfg.layer_start,
        stage_cfg.layer_end,
        target_device,
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_name_or_path,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=config.model.trust_remote_code,
    )
    model.eval()

    # Apply INT8 quantization if configured
    if config.model.quantization == "int8":
        from cpl.models.quantization import quantize_model

        model = quantize_model(model, method="int8")

    # Detect model type and decompose
    model_type = getattr(model.config, "model_type", "").lower()
    adapter_fn = get_adapter(model_type)
    parts = adapter_fn(model)

    logger.info(
        "Model loaded: %d layers, hidden_size=%d, vocab_size=%d",
        parts.num_layers,
        parts.hidden_size,
        parts.vocab_size,
    )

    # Auto-partition if not configured
    if not config.pipeline.stages:
        config.pipeline.auto_partition(parts.num_layers)
        stage_cfg = _find_stage_config(config)
    else:
        config.pipeline.validate_stages(parts.num_layers)

    # Extract only the layers for this stage
    stage_layers = torch.nn.ModuleList(
        parts.layers[stage_cfg.layer_start : stage_cfg.layer_end]
    )
    embed = parts.embed_tokens if stage_cfg.is_first else None
    norm = parts.norm if stage_cfg.is_last else None
    lm_head = parts.lm_head if stage_cfg.is_last else None
    rotary_emb = parts.rotary_emb  # each stage may need this

    # Build the pipeline stage
    stage = PipelineStage(
        stage_id=stage_cfg.stage_id,
        layers=stage_layers,
        embed_tokens=embed,
        norm=norm,
        lm_head=lm_head,
        rotary_emb=rotary_emb,
        hidden_size=parts.hidden_size,
        is_first=stage_cfg.is_first,
        is_last=stage_cfg.is_last,
        device=target_device,
    )

    # Free memory from the full model before moving to device
    del model, parts
    gc.collect()

    # Move stage to target device
    if target_device.type != "cpu":
        logger.info("Moving stage %d to %s ...", stage_cfg.stage_id, target_device)
        move_module_to_device(stage, target_device)
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    n_params = sum(p.numel() for p in stage.parameters()) / 1e6
    logger.info(
        "Stage %d ready — %.1f M parameters on %s",
        stage_cfg.stage_id,
        n_params,
        target_device,
    )

    return stage


def load_all_stages(config: "CPLConfig") -> "List[PipelineStage]":
    """Load model and return **all** pipeline stages for local execution.

    Used by standalone multi-stage mode: all stages run in-process without
    gRPC.  Each stage is moved to its configured device independently,
    enabling heterogeneous single-host setups (e.g. stage 0 on ``cuda:0``,
    stage 1 on ``cuda:1``).
    """
    from typing import List as _List
    from cpl.pipeline.stage import PipelineStage

    dtype = _resolve_dtype(config.model.dtype)

    log_device_info()

    logger.info(
        "Loading model '%s' (dtype=%s) — building %d local stage(s) ...",
        config.model.model_name_or_path,
        dtype,
        config.pipeline.num_stages,
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_name_or_path,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=config.model.trust_remote_code,
    )
    model.eval()

    if config.model.quantization == "int8":
        from cpl.models.quantization import quantize_model
        model = quantize_model(model, method="int8")

    model_type = getattr(model.config, "model_type", "").lower()
    adapter_fn = get_adapter(model_type)
    parts = adapter_fn(model)

    logger.info(
        "Model loaded: %d layers, hidden_size=%d, vocab_size=%d",
        parts.num_layers,
        parts.hidden_size,
        parts.vocab_size,
    )

    # Auto-partition if stages not explicitly defined
    if not config.pipeline.stages:
        config.pipeline.auto_partition(parts.num_layers)
    else:
        config.pipeline.validate_stages(parts.num_layers)

    stages: _List[PipelineStage] = []
    for stage_cfg in sorted(config.pipeline.stages, key=lambda s: s.stage_id):
        device_str = config.resolve_device_for_stage(stage_cfg.stage_id)
        if device_str == "auto":
            from cpl.utils.device import best_available_device
            target_device = best_available_device()
        else:
            target_device = resolve_device(device_str)

        stage_layers = torch.nn.ModuleList(
            parts.layers[stage_cfg.layer_start : stage_cfg.layer_end]
        )
        embed = parts.embed_tokens if stage_cfg.is_first else None
        norm = parts.norm if stage_cfg.is_last else None
        lm_head = parts.lm_head if stage_cfg.is_last else None
        rotary_emb = parts.rotary_emb

        stage = PipelineStage(
            stage_id=stage_cfg.stage_id,
            layers=stage_layers,
            embed_tokens=embed,
            norm=norm,
            lm_head=lm_head,
            rotary_emb=rotary_emb,
            hidden_size=parts.hidden_size,
            is_first=stage_cfg.is_first,
            is_last=stage_cfg.is_last,
            device=target_device,
        )
        stages.append(stage)

    # Free the original model
    del model, parts
    gc.collect()

    # Move each stage to its target device
    for stage in stages:
        if stage.target_device.type != "cpu":
            logger.info("Moving stage %d to %s ...", stage.stage_id, stage.target_device)
            move_module_to_device(stage, stage.target_device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_params = sum(
        sum(p.numel() for p in s.parameters()) for s in stages
    ) / 1e6
    logger.info(
        "All %d stages ready — %.1f M parameters total",
        len(stages),
        total_params,
    )

    return stages


# ── Internals ────────────────────────────────────────────────────────────────


def _find_stage_config(config: "CPLConfig") -> "StageConfig":
    for s in config.pipeline.stages:
        if s.stage_id == config.stage_id:
            return s
    raise ValueError(
        f"Stage {config.stage_id} not found in pipeline config. "
        f"Available: {[s.stage_id for s in config.pipeline.stages]}"
    )
