"""Model adapter registry.

Adapters know how to decompose a HuggingFace ``*ForCausalLM`` checkpoint into
embedding, transformer layers, final norm, and LM head — the four building
blocks required by :class:`cpl.pipeline.stage.PipelineStage`.

New model families can be supported by registering an adapter via
:func:`register_adapter`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch.nn as nn

logger = logging.getLogger(__name__)

# ── Adapter dataclass ────────────────────────────────────────────────────────


@dataclass
class ModelParts:
    """Decomposed model components required for pipeline stages."""

    embed_tokens: nn.Module
    layers: nn.ModuleList
    norm: nn.Module
    lm_head: nn.Module
    rotary_emb: Optional[nn.Module] = None
    num_layers: int = 0
    hidden_size: int = 0
    vocab_size: int = 0
    extra: Dict[str, object] = field(default_factory=dict)


# Adapter function signature:  (model) -> ModelParts
AdapterFn = Callable[[nn.Module], ModelParts]

_REGISTRY: Dict[str, AdapterFn] = {}


# ── Public API ───────────────────────────────────────────────────────────────


def register_adapter(model_type: str, adapter_fn: AdapterFn) -> None:
    """Register an adapter for *model_type* (e.g. ``"qwen2"``)."""
    _REGISTRY[model_type.lower()] = adapter_fn
    logger.debug("Registered model adapter for '%s'", model_type)


def get_adapter(model_type: str) -> AdapterFn:
    """Return the adapter for *model_type*, raising ``KeyError`` if missing."""
    key = model_type.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"No adapter registered for model type '{model_type}'. "
            f"Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key]


def list_adapters() -> List[str]:
    return sorted(_REGISTRY)


# ── Built-in generic adapter (covers Qwen2 / Qwen3 / LLaMA-like) ────────────


def _generic_causal_lm_adapter(model: nn.Module) -> ModelParts:
    """Extract parts from any ``*ForCausalLM`` model that follows the common
    ``model.model.embed_tokens / layers / norm`` + ``model.lm_head`` layout."""
    inner = model.model  # e.g. Qwen2Model, LlamaModel
    config = model.config

    rotary_emb = getattr(inner, "rotary_emb", None)

    return ModelParts(
        embed_tokens=inner.embed_tokens,
        layers=inner.layers,
        norm=inner.norm,
        lm_head=model.lm_head,
        rotary_emb=rotary_emb,
        num_layers=len(inner.layers),
        hidden_size=config.hidden_size,
        vocab_size=config.vocab_size,
    )


# Qwen2 / Qwen2.5 / Qwen3 all follow the generic layout.
for _name in ("qwen2", "qwen2_5", "qwen3", "llama", "mistral"):
    register_adapter(_name, _generic_causal_lm_adapter)
