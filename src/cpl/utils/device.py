"""Hardware abstraction layer for heterogeneous device support.

Provides utilities for detecting available hardware (CPU, CUDA GPUs, Apple MPS),
validating device specifications, and moving tensors/modules between devices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ── Device validation & resolution ──────────────────────────────────────────


def resolve_device(device_str: str) -> torch.device:
    """Parse a device string and return a validated :class:`torch.device`.

    Supports: ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"cuda:1"``, ``"mps"``.
    Raises :class:`ValueError` if the requested device is not available.
    """
    device_str = device_str.strip().lower()

    if device_str == "cpu":
        return torch.device("cpu")

    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(
                f"Requested device '{device_str}' but CUDA is not available. "
                "Install a CUDA-enabled PyTorch build or use device='cpu'."
            )
        dev = torch.device(device_str)
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ValueError(
                f"Requested device '{device_str}' but only "
                f"{torch.cuda.device_count()} CUDA device(s) found."
            )
        return dev

    if device_str == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError(
                "Requested device 'mps' but MPS is not available. "
                "Requires macOS 12.3+ with Apple Silicon."
            )
        return torch.device("mps")

    raise ValueError(
        f"Unsupported device '{device_str}'. "
        "Supported: 'cpu', 'cuda', 'cuda:N', 'mps'."
    )


def best_available_device() -> torch.device:
    """Return the best available device on this machine.

    Priority: CUDA (first GPU) > MPS > CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Device info ──────────────────────────────────────────────────────────────


@dataclass
class DeviceInfo:
    """Summary of a single compute device."""

    name: str  # e.g. "NVIDIA A100", "Apple M2", "cpu"
    device: torch.device
    total_memory_mb: int = 0  # 0 for CPU (not easily queryable)
    free_memory_mb: int = 0

    @property
    def device_type(self) -> str:
        return self.device.type


def detect_devices() -> List[DeviceInfo]:
    """Enumerate all available compute devices."""
    devices: List[DeviceInfo] = []

    # CPU is always available
    devices.append(DeviceInfo(name="cpu", device=torch.device("cpu")))

    # CUDA GPUs
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total = props.total_mem // (1024 * 1024)
            free = total  # approximation at startup
            try:
                free_bytes, _ = torch.cuda.mem_get_info(i)
                free = free_bytes // (1024 * 1024)
            except Exception:
                pass
            devices.append(
                DeviceInfo(
                    name=props.name,
                    device=torch.device(f"cuda:{i}"),
                    total_memory_mb=total,
                    free_memory_mb=free,
                )
            )

    # Apple MPS
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append(DeviceInfo(name="Apple MPS", device=torch.device("mps")))

    return devices


def log_device_info() -> None:
    """Log a summary of detected hardware."""
    devices = detect_devices()
    logger.info("Detected %d compute device(s):", len(devices))
    for d in devices:
        if d.total_memory_mb > 0:
            logger.info(
                "  %s — %s (%d MB total, %d MB free)",
                d.device,
                d.name,
                d.total_memory_mb,
                d.free_memory_mb,
            )
        else:
            logger.info("  %s — %s", d.device, d.name)


# ── Module / Tensor movement ────────────────────────────────────────────────


def move_module_to_device(
    module: nn.Module,
    device: torch.device,
    *,
    non_blocking: bool = True,
) -> nn.Module:
    """Move an ``nn.Module`` (and all sub-modules / parameters) to *device*.

    Uses ``non_blocking=True`` by default so that CPU→GPU copies can overlap
    with other work when pinned memory is available.
    """
    if _current_device(module) == device:
        return module

    logger.debug("Moving module %s → %s", type(module).__name__, device)
    return module.to(device, non_blocking=non_blocking)


def move_tensor_to_device(
    tensor: torch.Tensor,
    device: torch.device,
    *,
    non_blocking: bool = True,
) -> torch.Tensor:
    """Move a tensor to *device* if it is not already there."""
    if tensor.device == device:
        return tensor
    return tensor.to(device, non_blocking=non_blocking)


def _current_device(module: nn.Module) -> Optional[torch.device]:
    """Return the device of the first parameter, or ``None``."""
    p = next(module.parameters(), None)
    return p.device if p is not None else None


# ── Memory helpers ───────────────────────────────────────────────────────────


def cuda_memory_summary(device_index: int = 0) -> str:
    """Return a human-readable CUDA memory summary."""
    if not torch.cuda.is_available():
        return "CUDA not available"
    return torch.cuda.memory_summary(device=device_index, abbreviated=True)


def synchronize_device(device: torch.device) -> None:
    """Block until all work on *device* has completed."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
