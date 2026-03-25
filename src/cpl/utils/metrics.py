"""Lightweight performance metrics collector.

Thread-safe counters and timers for throughput / latency tracking.
Includes per-request latency histograms and worker health aggregation.
"""

from __future__ import annotations

import collections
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
        # Recent latencies for percentile tracking (last 1000)
        self._recent_latencies: collections.deque = collections.deque(maxlen=1000)
        self._speculative_accepted: int = 0
        self._speculative_total: int = 0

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
            self._recent_latencies.append(prefill_time + decode_time)

    def record_speculative(self, accepted: int, total: int) -> None:
        """Record speculative decoding acceptance stats."""
        with self._lock:
            self._speculative_accepted += accepted
            self._speculative_total += total

    def snapshot(self) -> dict:
        with self._lock:
            uptime = time.monotonic() - self._start_time
            latencies = sorted(self._recent_latencies) if self._recent_latencies else []
            p50 = latencies[len(latencies) // 2] if latencies else 0.0
            p99 = latencies[int(len(latencies) * 0.99)] if latencies else 0.0

            spec_rate = (
                round(self._speculative_accepted / self._speculative_total, 3)
                if self._speculative_total > 0
                else 0.0
            )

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
                "latency_p50_s": round(p50, 3),
                "latency_p99_s": round(p99, 3),
                "speculative_acceptance_rate": spec_rate,
            }


# Global singleton
metrics = MetricsCollector()
