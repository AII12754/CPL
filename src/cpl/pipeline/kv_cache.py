"""KV cache quantization and eviction policies.

Provides two optimization strategies for KV caches:

1. **INT8 Quantization** — compress FP32 KV tensors to INT8, reducing memory
   by ~4x per cached token.
2. **Eviction Policies** — limit cache size via sliding window (LRU) or
   Heavy-Hitter Oracle (H2O) attention-score-based eviction.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# ── INT8 KV Cache Quantization ───────────────────────────────────────────────


class QuantizedKVEntry:
    """Stores a single layer's key/value tensors in INT8 with per-channel scales."""

    __slots__ = ("key_int8", "key_scale", "val_int8", "val_scale")

    def __init__(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self.key_int8, self.key_scale = self._quantize(key)
        self.val_int8, self.val_scale = self._quantize(value)

    @staticmethod
    def _quantize(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Symmetric per-channel quantization to INT8."""
        amax = tensor.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / 127.0
        q = (tensor / scale).round().clamp(-128, 127).to(torch.int8)
        return q, scale

    def dequantize_key(self) -> torch.Tensor:
        return self.key_int8.float() * self.key_scale

    def dequantize_value(self) -> torch.Tensor:
        return self.val_int8.float() * self.val_scale

    @property
    def memory_bytes(self) -> int:
        """Approximate memory in bytes."""
        return (
            self.key_int8.nelement()
            + self.val_int8.nelement()
            + self.key_scale.nelement() * 4
            + self.val_scale.nelement() * 4
        )


class QuantizedKVCache:
    """Drop-in replacement for DynamicCache with INT8 compression.

    Layers can append new KV pairs that are immediately quantized.
    On read, values are dequantized back to float32.
    """

    def __init__(self) -> None:
        self._entries: Dict[int, QuantizedKVEntry] = {}  # layer_idx -> entry
        self._fp_buffer: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._seq_len: int = 0

    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new key/value and return full (dequantized) KV for attention.

        Compatible with HuggingFace ``DynamicCache.update()`` signature.
        """
        if layer_idx in self._entries:
            # Dequantize existing, concat new, re-quantize
            old_k = self._entries[layer_idx].dequantize_key()
            old_v = self._entries[layer_idx].dequantize_value()
            full_k = torch.cat([old_k, key], dim=-2)
            full_v = torch.cat([old_v, value], dim=-2)
        else:
            full_k = key
            full_v = value

        self._entries[layer_idx] = QuantizedKVEntry(full_k, full_v)
        return full_k, full_v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self._entries:
            return self._entries[layer_idx].key_int8.shape[-2]
        return 0

    def reset(self) -> None:
        self._entries.clear()

    @property
    def memory_bytes(self) -> int:
        return sum(e.memory_bytes for e in self._entries.values())


# ── Cache Eviction Policies ──────────────────────────────────────────────────


class SlidingWindowEviction:
    """Keep only the last *window_size* tokens in the KV cache.

    Implements a simple sliding window (LRU-like) eviction strategy.
    """

    def __init__(self, window_size: int) -> None:
        self.window_size = window_size

    def evict(self, key: torch.Tensor, value: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Trim KV tensors to at most ``window_size`` along the sequence dim."""
        seq_len = key.shape[-2]
        if seq_len <= self.window_size:
            return key, value
        start = seq_len - self.window_size
        return key[..., start:, :], value[..., start:, :]


class HeavyHitterEviction:
    """H2O: Heavy-Hitter Oracle eviction.

    Keeps the ``budget`` tokens with the highest accumulated attention scores,
    plus the most recent ``recent_window`` tokens.

    Reference: *H2O: Heavy-Hitter Oracle for Efficient Generative Inference*
               (Zhang et al., 2023)
    """

    def __init__(self, budget: int, recent_window: int = 64) -> None:
        self.budget = budget
        self.recent_window = recent_window
        self._attn_accum: Dict[str, torch.Tensor] = {}
        self._lock = threading.Lock()

    def update_scores(self, request_id: str, attn_weights: torch.Tensor) -> None:
        """Accumulate attention scores from the latest forward pass.

        Parameters
        ----------
        attn_weights : Tensor [batch, heads, q_len, kv_len]
        """
        scores = attn_weights.mean(dim=(0, 1, 2))  # [kv_len]
        with self._lock:
            if request_id in self._attn_accum:
                old = self._attn_accum[request_id]
                if old.shape[0] < scores.shape[0]:
                    padded = torch.zeros_like(scores)
                    padded[: old.shape[0]] = old
                    old = padded
                self._attn_accum[request_id] = old + scores
            else:
                self._attn_accum[request_id] = scores

    def evict(
        self,
        request_id: str,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evict low-importance positions, keeping budget + recent tokens."""
        seq_len = key.shape[-2]
        total_keep = self.budget + self.recent_window
        if seq_len <= total_keep:
            return key, value

        with self._lock:
            scores = self._attn_accum.get(request_id)

        if scores is None or scores.shape[0] != seq_len:
            # Fallback to sliding window
            start = seq_len - total_keep
            return key[..., start:, :], value[..., start:, :]

        # Mark recent tokens as always-keep
        keep_mask = torch.zeros(seq_len, dtype=torch.bool)
        keep_mask[-self.recent_window:] = True

        # From non-recent tokens, select top-budget by score
        non_recent_scores = scores.clone()
        non_recent_scores[-self.recent_window:] = -float("inf")
        _, top_idx = non_recent_scores.topk(self.budget)
        keep_mask[top_idx] = True

        key = key[..., keep_mask, :]
        value = value[..., keep_mask, :]
        return key, value

    def reset(self, request_id: str = "") -> None:
        with self._lock:
            if request_id:
                self._attn_accum.pop(request_id, None)
            else:
                self._attn_accum.clear()
