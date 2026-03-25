"""Tensor ↔ protobuf serialization utilities."""

from __future__ import annotations

import numpy as np
import torch

from cpl.communication.codegen import get_proto_modules


class _LazyPb2:
    """Lazy loader for protobuf module."""
    _module = None

    @classmethod
    def get(cls):
        if cls._module is None:
            cls._module, _ = get_proto_modules()
        return cls._module


# ── Torch → Protobuf ────────────────────────────────────────────────────────

_TORCH_DTYPE_TO_STR = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int64: "int64",
    torch.int32: "int32",
}

_STR_TO_NP_DTYPE = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16": np.float32,  # bfloat16 has no native numpy dtype; convert via float32
    "int64": np.int64,
    "int32": np.int32,
}

_STR_TO_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
}


def tensor_to_proto(tensor: torch.Tensor):
    """Serialize a :class:`torch.Tensor` into a ``TensorData`` protobuf message."""
    pb2 = _LazyPb2.get()

    dtype_str = _TORCH_DTYPE_TO_STR.get(tensor.dtype)
    if dtype_str is None:
        raise ValueError(f"Unsupported tensor dtype: {tensor.dtype}")

    # bfloat16 → float32 for serialization (numpy has no bf16)
    if tensor.dtype == torch.bfloat16:
        raw = tensor.float().contiguous().numpy().tobytes()
    else:
        raw = tensor.contiguous().numpy().tobytes()

    return pb2.TensorData(
        data=raw,
        shape=list(tensor.shape),
        dtype=dtype_str,
    )


def proto_to_tensor(proto_tensor) -> torch.Tensor:
    """Deserialize a ``TensorData`` protobuf message into a :class:`torch.Tensor`."""
    np_dtype = _STR_TO_NP_DTYPE.get(proto_tensor.dtype)
    torch_dtype = _STR_TO_TORCH_DTYPE.get(proto_tensor.dtype)
    if np_dtype is None or torch_dtype is None:
        raise ValueError(f"Unsupported dtype in proto: {proto_tensor.dtype}")

    shape = tuple(proto_tensor.shape)
    arr = np.frombuffer(proto_tensor.data, dtype=np_dtype).reshape(shape).copy()
    tensor = torch.from_numpy(arr)

    # Restore bfloat16 if needed
    if proto_tensor.dtype == "bfloat16":
        tensor = tensor.to(torch.bfloat16)

    return tensor
