"""Pipeline stage — a contiguous shard of transformer layers.

A :class:`PipelineStage` owns:

* (optionally) the embedding layer (first stage only),
* a subset of decoder layers,
* (optionally) the final RMS-norm + LM head (last stage only),
* per-request KV caches.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache

logger = logging.getLogger(__name__)


class PipelineStage(nn.Module):
    """A pipeline stage that manages its own layers and KV caches."""

    def __init__(
        self,
        stage_id: int,
        layers: nn.ModuleList,
        embed_tokens: Optional[nn.Module],
        norm: Optional[nn.Module],
        lm_head: Optional[nn.Module],
        rotary_emb: Optional[nn.Module],
        hidden_size: int,
        is_first: bool = False,
        is_last: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.stage_id = stage_id
        self.layers = layers
        self.embed_tokens = embed_tokens
        self.norm = norm
        self.lm_head = lm_head
        self.rotary_emb = rotary_emb
        self.hidden_size = hidden_size
        self.is_first = is_first
        self.is_last = is_last
        self._device = device or torch.device("cpu")

        # Per-request KV caches and sequence-length trackers
        self._kv_caches: Dict[str, DynamicCache] = {}
        self._seq_lengths: Dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def target_device(self) -> torch.device:
        """The device this stage's parameters reside on."""
        return self._device

    # ── Public API ───────────────────────────────────────────────────────

    @torch.inference_mode()
    def forward(
        self,
        request_id: str,
        hidden_states: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        """Run a forward pass through this stage's layers.

        Parameters
        ----------
        request_id : str
            Unique identifier for the request (used to look up KV cache).
        hidden_states : Tensor, optional
            Hidden states from the previous stage. Must be provided for
            non-first stages.
        input_ids : Tensor, optional
            Token IDs. Only used by the first stage during prefill.
        is_prefill : bool
            ``True`` for the prompt pass, ``False`` for each decode step.

        Returns
        -------
        Tensor
            Hidden states (non-last stage) or logits (last stage).
        """
        # 1. Embedding (first stage only)
        if self.is_first:
            if input_ids is None:
                raise ValueError("First stage requires input_ids")
            # Move input_ids to stage device if needed
            if input_ids.device != self._device:
                input_ids = input_ids.to(self._device)
            hidden_states = self.embed_tokens(input_ids)
        elif hidden_states is None:
            raise ValueError("Non-first stage requires hidden_states")
        else:
            # Move hidden_states to stage device if needed (cross-device pipeline)
            if hidden_states.device != self._device:
                hidden_states = hidden_states.to(self._device)

        _, seq_len, _ = hidden_states.shape

        # 2. Resolve KV cache and position info
        cache, position_ids, _cache_pos = self._prepare_cache(
            request_id, seq_len, is_prefill, hidden_states.device
        )

        # 3. Pre-compute rotary embeddings if available at model level
        position_embeddings = None
        if self.rotary_emb is not None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # 4. Run through decoder layers
        for layer in self.layers:
            kwargs = dict(
                attention_mask=None,
                position_ids=position_ids,
                past_key_value=cache,
                use_cache=True,
                output_attentions=False,
            )
            # Pass position_embeddings if the layer accepts it
            if position_embeddings is not None:
                kwargs["position_embeddings"] = position_embeddings

            layer_outputs = layer(hidden_states, **kwargs)
            hidden_states = layer_outputs[0]

        # 5. Final projection (last stage only)
        if self.is_last:
            hidden_states = self.norm(hidden_states)
            # Only compute logits for the last token position
            logits = self.lm_head(hidden_states[:, -1:, :])
            return logits

        return hidden_states

    def reset_cache(self, request_id: str = "") -> None:
        """Delete KV cache for *request_id*, or all caches if empty string."""
        with self._lock:
            if request_id:
                self._kv_caches.pop(request_id, None)
                self._seq_lengths.pop(request_id, None)
            else:
                self._kv_caches.clear()
                self._seq_lengths.clear()

    @property
    def active_request_count(self) -> int:
        return len(self._kv_caches)

    # ── Internals ────────────────────────────────────────────────────────

    def _prepare_cache(
        self,
        request_id: str,
        seq_len: int,
        is_prefill: bool,
        device: torch.device,
    ) -> Tuple[DynamicCache, torch.Tensor, torch.Tensor]:
        with self._lock:
            if is_prefill:
                cache = DynamicCache()
                self._kv_caches[request_id] = cache
                self._seq_lengths[request_id] = seq_len
                past_len = 0
            else:
                cache = self._kv_caches.get(request_id)
                if cache is None:
                    raise RuntimeError(
                        f"KV cache not found for request '{request_id}'. "
                        "Was prefill performed?"
                    )
                past_len = self._seq_lengths[request_id]
                self._seq_lengths[request_id] = past_len + seq_len

        # position_ids: absolute positions of the current tokens
        positions = torch.arange(past_len, past_len + seq_len, device=device)
        position_ids = positions.unsqueeze(0)  # [1, seq_len]

        return cache, position_ids, positions
