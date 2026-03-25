"""INT8 dynamic quantization for model weights.

Applies ``torch.ao.quantization.quantize_dynamic`` to reduce the memory
footprint of ``nn.Linear`` layers by ~4x with minimal quality loss.  This
is applied **once** at model-load time (not per-inference).

Usage::

    from cpl.models.quantization import quantize_model
    model = quantize_model(model, method="int8")
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def quantize_model(model: nn.Module, method: str = "int8") -> nn.Module:
    """Apply post-training quantization to *model* in-place.

    Parameters
    ----------
    model : nn.Module
        The full HuggingFace model before layer splitting.
    method : str
        ``"int8"`` for dynamic INT8 quantization (default).

    Returns
    -------
    nn.Module
        The quantized model (same reference, modified in-place for dynamic).
    """
    if method not in ("int8",):
        raise ValueError(f"Unsupported quantization method: {method!r}")

    if method == "int8":
        return _dynamic_int8(model)

    return model  # unreachable, but keeps mypy happy


def _dynamic_int8(model: nn.Module) -> nn.Module:
    """Apply torch dynamic quantization (INT8 weights, FP32 activations)."""
    original_size = _param_bytes(model)

    model = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )

    quantized_size = _param_bytes(model)
    ratio = original_size / max(quantized_size, 1)

    logger.info(
        "INT8 dynamic quantization applied — %.1f MB → %.1f MB (%.1fx reduction)",
        original_size / 1e6,
        quantized_size / 1e6,
        ratio,
    )
    return model


def estimate_memory_savings(model: nn.Module, method: str = "int8") -> dict:
    """Estimate memory savings without actually quantizing.

    Returns a dict with ``original_mb``, ``estimated_mb``, ``reduction``.
    """
    original = _param_bytes(model)
    linear_bytes = sum(
        p.numel() * p.element_size()
        for m in model.modules()
        if isinstance(m, nn.Linear)
        for p in m.parameters()
    )
    non_linear = original - linear_bytes

    if method == "int8":
        # INT8 saves ~75% on linear layers (4 bytes -> 1 byte)
        estimated = non_linear + linear_bytes * 0.25
    else:
        estimated = original

    return {
        "original_mb": round(original / 1e6, 1),
        "estimated_mb": round(estimated / 1e6, 1),
        "reduction": round(original / max(estimated, 1), 2),
    }


def _param_bytes(model: nn.Module) -> int:
    """Total parameter memory in bytes."""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    # Also count buffers (quantized weights stored as buffers)
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total
