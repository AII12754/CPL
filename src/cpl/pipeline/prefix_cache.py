"""Prefix KV cache sharing.

Caches the KV states of frequently seen prompt prefixes (e.g. system
prompts).  When a new request shares a prefix with a cached entry, the KV
tensors are cloned directly — skipping the expensive prefill computation
for those positions.

Design choices:

* LRU eviction keeps memory bounded.
* A trie-like token comparison identifies the longest matching prefix.
* Thread-safe for concurrent requests.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


@dataclass
class _CacheEntry:
    """Stored KV state for a specific token prefix."""

    token_ids: List[int]
    kv_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]]  # layer_idx -> (K, V)
    hit_count: int = 0


class PrefixCache:
    """LRU cache of KV states keyed by token-id prefixes.

    Parameters
    ----------
    max_entries : int
        Maximum number of cached prefixes.
    min_prefix_length : int
        Minimum number of matching tokens required to count as a hit.
    """

    def __init__(self, max_entries: int = 128, min_prefix_length: int = 16) -> None:
        self._max_entries = max_entries
        self._min_prefix = min_prefix_length
        self._cache: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._stats = {"hits": 0, "misses": 0}

    # ── Lookup ───────────────────────────────────────────────────────────

    def lookup(
        self, token_ids: List[int]
    ) -> Optional[Tuple[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]]:
        """Find the longest cached prefix matching *token_ids*.

        Returns
        -------
        (matched_length, kv_states) or ``None`` if no match ≥ ``min_prefix_length``.
        """
        with self._lock:
            best_key: Optional[str] = None
            best_len = 0

            for key, entry in self._cache.items():
                match_len = _common_prefix_length(entry.token_ids, token_ids)
                if match_len >= self._min_prefix and match_len > best_len:
                    best_len = match_len
                    best_key = key

            if best_key is None:
                self._stats["misses"] += 1
                return None

            # LRU: move to end
            self._cache.move_to_end(best_key)
            entry = self._cache[best_key]
            entry.hit_count += 1
            self._stats["hits"] += 1

            # Clone KV tensors so the caller owns them
            cloned_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for layer_idx, (k, v) in entry.kv_states.items():
                # Only return the first best_len positions
                cloned_kv[layer_idx] = (
                    k[..., :best_len, :].clone(),
                    v[..., :best_len, :].clone(),
                )

            logger.debug(
                "Prefix cache HIT: %d tokens matched (entry has %d)",
                best_len,
                len(entry.token_ids),
            )
            return best_len, cloned_kv

    # ── Store ────────────────────────────────────────────────────────────

    def store(
        self,
        token_ids: List[int],
        kv_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Cache the KV states for a given prefix.

        If an identical prefix already exists, it is updated.
        """
        if len(token_ids) < self._min_prefix:
            return

        key = _make_key(token_ids)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return

            # Evict oldest if at capacity
            while len(self._cache) >= self._max_entries:
                evicted_key, _ = self._cache.popitem(last=False)
                logger.debug("Prefix cache evicted entry (len=%d)", len(evicted_key.split(",")))

            # Detach and clone to avoid holding computation graph references
            stored_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for layer_idx, (k, v) in kv_states.items():
                stored_kv[layer_idx] = (k.detach().clone(), v.detach().clone())

            self._cache[key] = _CacheEntry(
                token_ids=list(token_ids),
                kv_states=stored_kv,
            )
            logger.debug("Prefix cache stored: %d tokens", len(token_ids))

    # ── Management ───────────────────────────────────────────────────────

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    @property
    def size(self) -> int:
        return len(self._cache)

    def stats(self) -> dict:
        with self._lock:
            total = self._stats["hits"] + self._stats["misses"]
            return {
                "entries": len(self._cache),
                "max_entries": self._max_entries,
                "hits": self._stats["hits"],
                "misses": self._stats["misses"],
                "hit_rate": round(self._stats["hits"] / total, 3) if total > 0 else 0.0,
            }


# ── Helpers ──────────────────────────────────────────────────────────────────


def _common_prefix_length(a: List[int], b: List[int]) -> int:
    """Return the number of leading elements that match."""
    length = min(len(a), len(b))
    for i in range(length):
        if a[i] != b[i]:
            return i
    return length


def _make_key(token_ids: List[int]) -> str:
    """Create a hashable key from token ids."""
    return ",".join(map(str, token_ids))
