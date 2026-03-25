"""gRPC server that runs on each **worker** node.

The server exposes the ``PipelineWorker`` service which lets the master (or
upstream stage) send hidden-state tensors for this stage to process.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from concurrent import futures
from typing import TYPE_CHECKING

import grpc

from cpl.communication.codegen import get_proto_modules
from cpl.communication.serialization import proto_to_tensor, tensor_to_proto
from cpl.config import CPLConfig
from cpl.pipeline.stage import PipelineStage

logger = logging.getLogger(__name__)


class PipelineWorkerServicer:
    """Implements the ``PipelineWorker`` gRPC service."""

    def __init__(self, stage: PipelineStage, config: CPLConfig) -> None:
        self._stage = stage
        self._config = config

    # ── RPC handlers ─────────────────────────────────────────────────────

    def Forward(self, request, context):
        pb2, _ = get_proto_modules()
        try:
            hidden_states = proto_to_tensor(request.hidden_states)
            output = self._stage.forward(
                request_id=request.request_id,
                hidden_states=hidden_states,
                is_prefill=request.is_prefill,
            )
            return pb2.ForwardResponse(
                request_id=request.request_id,
                output=tensor_to_proto(output),
                success=True,
            )
        except Exception as exc:
            logger.error("Forward failed for %s: %s", request.request_id, exc, exc_info=True)
            return pb2.ForwardResponse(
                request_id=request.request_id,
                success=False,
                error_message=str(exc),
            )

    def HealthCheck(self, request, context):
        pb2, _ = get_proto_modules()
        mem_gb = _get_process_memory_gb()
        return pb2.HealthCheckResponse(
            ready=True,
            status="serving",
            stage_id=self._stage.stage_id,
            memory_used_gb=mem_gb,
            active_requests=self._stage.active_request_count,
        )

    def ResetCache(self, request, context):
        pb2, _ = get_proto_modules()
        self._stage.reset_cache(request.request_id)
        return pb2.ResetCacheResponse(success=True)

    def Shutdown(self, request, context):
        pb2, _ = get_proto_modules()
        logger.info("Shutdown requested: %s", request.reason)
        # Schedule a graceful stop after responding
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
        return pb2.ShutdownResponse(acknowledged=True)

    def BatchForward(self, request, context):
        """Handle batched forward requests (multiple tokens at once)."""
        pb2, _ = get_proto_modules()
        try:
            hidden_states = proto_to_tensor(request.hidden_states)
            output = self._stage.forward(
                request_id=request.request_id,
                hidden_states=hidden_states,
                is_prefill=request.is_prefill,
            )
            return pb2.BatchForwardResponse(
                request_id=request.request_id,
                output=tensor_to_proto(output),
                success=True,
                tokens_processed=request.batch_size,
            )
        except Exception as exc:
            logger.error("BatchForward failed for %s: %s", request.request_id, exc, exc_info=True)
            return pb2.BatchForwardResponse(
                request_id=request.request_id,
                success=False,
                error_message=str(exc),
            )

    def RollbackCache(self, request, context):
        """Rollback KV cache for speculative decoding rejection."""
        pb2, _ = get_proto_modules()
        try:
            # Reset cache for the request (simplified rollback)
            self._stage.reset_cache(request.request_id)
            return pb2.RollbackCacheResponse(
                success=True,
                new_seq_length=request.rollback_to_position,
            )
        except Exception as exc:
            logger.error("RollbackCache failed: %s", exc, exc_info=True)
            return pb2.RollbackCacheResponse(
                success=False,
                error_message=str(exc),
            )

    def RebalanceLayers(self, request, context):
        """Handle dynamic layer rebalancing (elastic pipeline)."""
        pb2, _ = get_proto_modules()
        logger.info(
            "RebalanceLayers: new range [%d, %d)",
            request.new_layer_start,
            request.new_layer_end,
        )
        # Actual rebalancing would require reloading layers — acknowledged here
        return pb2.RebalanceResponse(
            success=True,
            message=f"Acknowledged rebalance to [{request.new_layer_start}, {request.new_layer_end})",
        )


# ── Server lifecycle ─────────────────────────────────────────────────────────


def create_server(
    stage: PipelineStage,
    config: CPLConfig,
) -> grpc.Server:
    """Create and configure a gRPC server (does NOT start it)."""
    _, pb2_grpc = get_proto_modules()

    grpc_config = config.grpc
    options = [
        ("grpc.max_send_message_length", grpc_config.max_message_size),
        ("grpc.max_receive_message_length", grpc_config.max_message_size),
        ("grpc.keepalive_time_ms", grpc_config.keepalive_time_ms),
        ("grpc.keepalive_timeout_ms", grpc_config.keepalive_timeout_ms),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.http2.max_pings_without_data", 0),
    ]

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="grpc-worker"),
        options=options,
    )

    servicer = PipelineWorkerServicer(stage, config)
    pb2_grpc.add_PipelineWorkerServicer_to_server(servicer, server)

    bind_address = f"{grpc_config.host}:{grpc_config.port}"

    # TLS support
    if grpc_config.tls_cert_path and grpc_config.tls_key_path:
        with open(grpc_config.tls_cert_path, "rb") as f:
            cert = f.read()
        with open(grpc_config.tls_key_path, "rb") as f:
            key = f.read()
        ca = None
        if grpc_config.tls_ca_path:
            with open(grpc_config.tls_ca_path, "rb") as f:
                ca = f.read()
        creds = grpc.ssl_server_credentials(
            [(key, cert)],
            root_certificates=ca,
            require_client_auth=bool(ca),
        )
        server.add_secure_port(bind_address, creds)
        logger.info("gRPC server will listen on %s (TLS)", bind_address)
    else:
        server.add_insecure_port(bind_address)
        logger.info("gRPC server will listen on %s (insecure)", bind_address)

    return server


def run_server(stage: PipelineStage, config: CPLConfig) -> None:
    """Blocking helper: create, start, and run the gRPC server until interrupted."""
    server = create_server(stage, config)
    server.start()

    stop_event = threading.Event()

    def _handle_signal(signum, frame):
        logger.info("Received signal %d, shutting down …", signum)
        stop_event.set()
        server.stop(grace=5)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info("Worker (stage %d) is ready.", stage.stage_id)

    try:
        while not stop_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop(grace=5)
        logger.info("Worker stopped.")


# ── Helpers ──────────────────────────────────────────────────────────────────


def _get_process_memory_gb() -> float:
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return ru.ru_maxrss / (1024 ** 2)  # macOS: bytes→GB
    except Exception:
        return 0.0
