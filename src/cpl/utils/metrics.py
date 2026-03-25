"""Lightweight performance metrics collector.

Thread-safe counters and timers for throughput / latency tracking.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class _RequestMetrics:
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_time_s: float = 0.0
    decode_time_s: float = 0.0


class MetricsCollector:
    """Collects inference performance metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_requests: int = 0
        self._total_prompt_tokens: int = 0
        self._total_generated_tokens: int = 0
        self._total_prefill_time: float = 0.0
        self._total_decode_time: float = 0.0
        self._start_time: float = time.monotonic()

    def record_request(
        self,
        prompt_tokens: int,
        generated_tokens: int,
        prefill_time: float,
        decode_time: float,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._total_prompt_tokens += prompt_tokens
            self._total_generated_tokens += generated_tokens
            self._total_prefill_time += prefill_time
            self._total_decode_time += decode_time

    def snapshot(self) -> dict:
        with self._lock:
            uptime = time.monotonic() - self._start_time
            return {
                "uptime_s": round(uptime, 1),
                "total_requests": self._total_requests,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_generated_tokens": self._total_generated_tokens,
                "avg_prefill_tok_per_s": (
                    round(self._total_prompt_tokens / self._total_prefill_time, 1)
                    if self._total_prefill_time > 0
                    else 0.0
                ),
                "avg_decode_tok_per_s": (
                    round(self._total_generated_tokens / self._total_decode_time, 1)
                    if self._total_decode_time > 0
                    else 0.0
                ),
            }


# Global singleton
metrics = MetricsCollector()
