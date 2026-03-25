"""Continuous batching scheduler.

Implements iteration-level scheduling where new requests can join an
in-flight batch between decode steps, maximising throughput while keeping
time-to-first-token low.

Key concepts:

* **Waiting queue** — newly arrived requests that need prefill.
* **Running set** — requests currently in the decode loop.
* Each decode iteration checks the waiting queue and slices in as many new
  requests as the ``max_batch_size`` budget allows.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional

import torch

from cpl.config import GenerationConfig

logger = logging.getLogger(__name__)


class _ReqState(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"


@dataclass
class BatchRequest:
    """Tracks a single request through the continuous-batching lifecycle."""

    request_id: str
    input_ids: torch.Tensor  # [1, seq_len]
    gen_config: GenerationConfig
    state: _ReqState = _ReqState.WAITING
    generated_ids: List[int] = field(default_factory=list)
    token_callback: Optional[Callable[[str], None]] = None
    created_at: float = field(default_factory=time.monotonic)
    finished_event: threading.Event = field(default_factory=threading.Event)
    output_text: str = ""
    error: Optional[Exception] = None

    @property
    def is_done(self) -> bool:
        return self.state in (_ReqState.FINISHED, _ReqState.CANCELLED)


class ContinuousBatcher:
    """Iteration-level batch scheduler for the pipeline engine.

    Usage::

        batcher = ContinuousBatcher(max_batch_size=8, ...)
        batcher.enqueue(request)  # from API handler
        batcher.run_loop()        # in a dedicated thread

    The ``run_loop`` method blocks and processes decode iterations. Each
    iteration:

    1. Move waiting requests into the running set (up to budget).
    2. Run prefill for newly added requests.
    3. Perform one decode step for all running requests.
    4. Retire finished requests.
    """

    def __init__(
        self,
        max_batch_size: int = 8,
        prefill_fn: Optional[Callable] = None,
        decode_fn: Optional[Callable] = None,
        sample_fn: Optional[Callable] = None,
        eos_token_id: int = 0,
    ) -> None:
        self.max_batch_size = max_batch_size
        self._prefill = prefill_fn   # (request_id, input_ids) -> logits
        self._decode = decode_fn     # (request_id, token_id) -> logits
        self._sample = sample_fn     # (logits, gen_config) -> token_id_tensor
        self._eos = eos_token_id

        self._waiting: List[BatchRequest] = []
        self._running: Dict[str, BatchRequest] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._has_work = threading.Event()

    # ── Enqueue ──────────────────────────────────────────────────────────

    def enqueue(self, req: BatchRequest) -> None:
        """Add a new request to the waiting queue."""
        with self._lock:
            self._waiting.append(req)
        self._has_work.set()
        logger.debug("Enqueued request %s (waiting=%d)", req.request_id, len(self._waiting))

    # ── Main loop ────────────────────────────────────────────────────────

    def run_loop(self) -> None:
        """Block and process batches until :meth:`stop` is called."""
        logger.info("Continuous batcher started (max_batch=%d)", self.max_batch_size)
        while not self._stop.is_set():
            self._has_work.wait(timeout=0.1)

            # 1. Admit new requests
            self._admit_waiting()

            if not self._running:
                self._has_work.clear()
                continue

            # 2. Run one decode step for every running request
            self._iteration_step()

            # 3. Retire finished
            self._retire_finished()

    def stop(self) -> None:
        self._stop.set()
        self._has_work.set()
        logger.info("Continuous batcher stopping.")

    # ── Internal ─────────────────────────────────────────────────────────

    def _admit_waiting(self) -> None:
        """Move waiting requests to running set, running prefill for each."""
        with self._lock:
            budget = self.max_batch_size - len(self._running)
            if budget <= 0 or not self._waiting:
                return
            to_admit = self._waiting[:budget]
            self._waiting = self._waiting[budget:]

        for req in to_admit:
            try:
                if self._prefill is not None:
                    logits = self._prefill(req.request_id, req.input_ids)
                    # Sample first token
                    token_id = self._sample(logits, req.gen_config).item()
                    if token_id == self._eos:
                        req.state = _ReqState.FINISHED
                        req.finished_event.set()
                        continue
                    req.generated_ids.append(token_id)
                    if req.token_callback:
                        req.token_callback(token_id)
                req.state = _ReqState.RUNNING
                with self._lock:
                    self._running[req.request_id] = req
            except Exception as e:
                logger.error("Prefill failed for %s: %s", req.request_id, e, exc_info=True)
                req.error = e
                req.state = _ReqState.FINISHED
                req.finished_event.set()

    def _iteration_step(self) -> None:
        """Run one decode step for all running requests."""
        with self._lock:
            snapshot = list(self._running.values())

        for req in snapshot:
            if req.is_done:
                continue

            max_new = req.gen_config.max_new_tokens
            if len(req.generated_ids) >= max_new:
                req.state = _ReqState.FINISHED
                continue

            try:
                last_token = req.generated_ids[-1] if req.generated_ids else 0
                if self._decode is not None:
                    logits = self._decode(req.request_id, last_token)
                    token_id = self._sample(logits, req.gen_config).item()
                    if token_id == self._eos:
                        req.state = _ReqState.FINISHED
                        continue
                    req.generated_ids.append(token_id)
                    if req.token_callback:
                        req.token_callback(token_id)
            except Exception as e:
                logger.error("Decode failed for %s: %s", req.request_id, e, exc_info=True)
                req.error = e
                req.state = _ReqState.FINISHED

    def _retire_finished(self) -> None:
        """Remove finished requests from the running set."""
        with self._lock:
            done_ids = [rid for rid, req in self._running.items() if req.is_done]
            for rid in done_ids:
                req = self._running.pop(rid)
                req.finished_event.set()
                logger.debug("Retired request %s (%d tokens)", rid, len(req.generated_ids))

    # ── Stats ────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        with self._lock:
            return {
                "waiting": len(self._waiting),
                "running": len(self._running),
                "max_batch_size": self.max_batch_size,
            }
