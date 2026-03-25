"""Auto performance tuner.

Benchmarks layer-level forward passes and optimises:

1. **Thread count** — sets ``torch.set_num_threads()`` to the optimal value.
2. **Layer partitioning** — computes per-layer latency and suggests a balanced
   partition that equalises total compute time across pipeline stages.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, List, Optional

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from cpl.config import CPLConfig, TunerConfig

logger = logging.getLogger(__name__)


class AutoTuner:
    """Benchmark and auto-tune the pipeline configuration."""

    def __init__(self, config: "CPLConfig") -> None:
        self._config = config
        self._tuner_cfg: "TunerConfig" = config.tuner
        self._layer_latencies: List[float] = []

    # ── Device resolution ────────────────────────────────────────────────

    def _resolve_profiling_device(self) -> torch.device:
        """Return the device to use for profiling.

        Respects model.device config.  Falls back to CPU.
        """
        from cpl.utils.device import resolve_device, best_available_device

        device_str = self._config.model.device
        if device_str == "auto":
            return best_available_device()
        return resolve_device(device_str)

    # ── Thread tuning ────────────────────────────────────────────────────

    def tune_threads(self, layers: nn.ModuleList, hidden_size: int) -> int:
        """Find the optimal ``torch.num_threads`` by benchmarking.

        Returns the chosen thread count.  Only meaningful for CPU inference;
        returns the current thread count immediately when GPU/MPS is in use.
        """
        if not self._tuner_cfg.auto_threads:
            return torch.get_num_threads()

        device = self._resolve_profiling_device()
        if device.type != "cpu":
            logger.info("Thread tuning skipped (device=%s, not CPU)", device)
            return torch.get_num_threads()

        candidates = self._thread_candidates()
        best_threads = torch.get_num_threads()
        best_time = float("inf")

        dummy = torch.randn(1, 1, hidden_size)

        for n in candidates:
            torch.set_num_threads(n)
            # Warm up
            for _ in range(2):
                with torch.inference_mode():
                    _ = layers[0](dummy, attention_mask=None, position_ids=torch.zeros(1, 1, dtype=torch.long))

            t0 = time.perf_counter()
            for _ in range(self._tuner_cfg.benchmark_samples):
                with torch.inference_mode():
                    _ = layers[0](dummy, attention_mask=None, position_ids=torch.zeros(1, 1, dtype=torch.long))
            elapsed = time.perf_counter() - t0

            avg = elapsed / self._tuner_cfg.benchmark_samples
            logger.info("Threads=%d → avg layer latency %.3f ms", n, avg * 1000)
            if avg < best_time:
                best_time = avg
                best_threads = n

        torch.set_num_threads(best_threads)
        logger.info("Auto-tuned threads: %d (%.3f ms/layer)", best_threads, best_time * 1000)
        return best_threads

    # ── Layer latency profiling ──────────────────────────────────────────

    def profile_layers(self, layers: nn.ModuleList, hidden_size: int) -> List[float]:
        """Measure per-layer forward latency (in seconds).

        Returns a list of average latencies, one per layer.
        Supports CPU, CUDA, and MPS profiling with proper synchronization.
        """
        n_samples = self._tuner_cfg.benchmark_samples
        latencies = []
        device = self._resolve_profiling_device()
        use_sync = device.type in ("cuda", "mps")
        dummy = torch.randn(1, 1, hidden_size, device=device)

        for i, layer in enumerate(layers):
            layer_on_device = layer.to(device)
            # Warm up
            with torch.inference_mode():
                _ = layer_on_device(dummy, attention_mask=None, position_ids=torch.zeros(1, 1, dtype=torch.long, device=device))
            if use_sync:
                from cpl.utils.device import synchronize_device
                synchronize_device(device)

            t0 = time.perf_counter()
            for _ in range(n_samples):
                with torch.inference_mode():
                    _ = layer_on_device(dummy, attention_mask=None, position_ids=torch.zeros(1, 1, dtype=torch.long, device=device))
            if use_sync:
                from cpl.utils.device import synchronize_device
                synchronize_device(device)
            avg = (time.perf_counter() - t0) / n_samples
            latencies.append(avg)

        self._layer_latencies = latencies
        logger.info(
            "Layer latencies: min=%.2f ms, max=%.2f ms, total=%.2f ms",
            min(latencies) * 1000,
            max(latencies) * 1000,
            sum(latencies) * 1000,
        )
        return latencies

    # ── Partition suggestion ─────────────────────────────────────────────

    def suggest_partition(
        self,
        num_stages: int,
        latencies: Optional[List[float]] = None,
    ) -> List[tuple]:
        """Compute a balanced partition based on per-layer latencies.

        Returns a list of ``(layer_start, layer_end)`` tuples, one per stage.
        The partition minimises the maximum stage latency.
        """
        latencies = latencies or self._layer_latencies
        if not latencies:
            raise ValueError("No latency data — call profile_layers() first")

        n = len(latencies)
        if num_stages < 1:
            raise ValueError(f"num_stages must be ≥ 1, got {num_stages}")
        if num_stages > n:
            raise ValueError(
                f"num_stages ({num_stages}) exceeds layer count ({n}). "
                "Each stage needs at least one layer."
            )
        total = sum(latencies)
        target = total / num_stages

        partitions: List[tuple] = []
        start = 0
        cumulative = 0.0

        for stage_idx in range(num_stages - 1):
            end = start
            while end < n and cumulative + latencies[end] < target * (stage_idx + 1):
                cumulative += latencies[end]
                end += 1
            # Ensure at least one layer per stage
            if end == start:
                end = start + 1
            partitions.append((start, end))
            start = end

        # Last stage gets the rest
        partitions.append((start, n))

        stage_latencies = []
        for s, e in partitions:
            stage_latencies.append(sum(latencies[s:e]) * 1000)

        logger.info("Suggested partition: %s", partitions)
        logger.info("Stage latencies (ms): %s", [round(x, 2) for x in stage_latencies])
        logger.info(
            "Imbalance: %.1f%%",
            (max(stage_latencies) - min(stage_latencies)) / max(stage_latencies) * 100,
        )
        return partitions

    def apply_partition(self, partitions: List[tuple]) -> None:
        """Update config.pipeline.stages with a suggested partition."""
        from cpl.config import StageConfig

        self._config.pipeline.num_stages = len(partitions)
        self._config.pipeline.stages.clear()
        for i, (start, end) in enumerate(partitions):
            self._config.pipeline.stages.append(
                StageConfig(
                    stage_id=i,
                    layer_start=start,
                    layer_end=end,
                    is_first=(i == 0),
                    is_last=(i == len(partitions) - 1),
                )
            )
        logger.info("Applied %d-stage partition to config", len(partitions))

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _thread_candidates() -> List[int]:
        """Generate thread counts to test."""
        import os

        max_threads = os.cpu_count() or 4
        candidates = [1, 2, 4]
        # Add powers of 2 up to max
        t = 8
        while t <= max_threads:
            candidates.append(t)
            t *= 2
        # Also test max
        if max_threads not in candidates:
            candidates.append(max_threads)
        return sorted(set(c for c in candidates if c <= max_threads))
