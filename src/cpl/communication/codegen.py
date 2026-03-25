"""Compile protobuf stubs on demand if they have not been generated yet."""

from __future__ import annotations

import importlib
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_GEN_DIR = Path(__file__).parent / "_generated"
_PROTO_DIR = Path(__file__).resolve().parent.parent.parent.parent / "proto"
_PROTO_FILE = _PROTO_DIR / "pipeline.proto"


def ensure_proto_stubs() -> None:
    """Generate gRPC stubs when ``_generated/pipeline_pb2.py`` is missing."""
    pb2_path = _GEN_DIR / "pipeline_pb2.py"
    if pb2_path.exists():
        return

    if not _PROTO_FILE.exists():
        raise FileNotFoundError(
            f"Proto source not found at {_PROTO_FILE}. "
            "Please make sure the 'proto/' directory is present in the project root."
        )

    _GEN_DIR.mkdir(parents=True, exist_ok=True)
    (_GEN_DIR / "__init__.py").touch(exist_ok=True)

    logger.info("Generating gRPC stubs from %s ...", _PROTO_FILE)

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"-I{_PROTO_DIR}",
            f"--python_out={_GEN_DIR}",
            f"--grpc_python_out={_GEN_DIR}",
            str(_PROTO_FILE),
        ]
    )

    # Fix relative import in the generated grpc stub
    grpc_stub = _GEN_DIR / "pipeline_pb2_grpc.py"
    if grpc_stub.exists():
        text = grpc_stub.read_text()
        text = text.replace(
            "import pipeline_pb2 as pipeline__pb2",
            "from . import pipeline_pb2 as pipeline__pb2",
        )
        grpc_stub.write_text(text)

    logger.info("gRPC stubs generated in %s", _GEN_DIR)


def get_proto_modules():
    """Return ``(pipeline_pb2, pipeline_pb2_grpc)`` modules."""
    ensure_proto_stubs()
    pb2 = importlib.import_module("cpl.communication._generated.pipeline_pb2")
    pb2_grpc = importlib.import_module("cpl.communication._generated.pipeline_pb2_grpc")
    return pb2, pb2_grpc
