"""gRPC client used by the master to call downstream pipeline workers.

Each :class:`WorkerClient` manages a channel to one remote worker and provides
typed helpers that mirror :class:`~cpl.pipeline.stage.PipelineStage` methods.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import grpc
import torch

from cpl.communication.codegen import get_proto_modules
from cpl.communication.serialization import proto_to_tensor, tensor_to_proto
from cpl.config import GRPCConfig

logger = logging.getLogger(__name__)


class WorkerClient:
    """Typed wrapper around a ``PipelineWorker`` gRPC stub."""

    def __init__(
        self,
        address: str,
        stage_id: int,
        grpc_config: Optional[GRPCConfig] = None,
    ) -> None:
        self.address = address
        self.stage_id = stage_id
        self._grpc_config = grpc_config or GRPCConfig()
        self._channel: Optional[grpc.Channel] = None
        self._stub = None

    # ── Connection management ────────────────────────────────────────────

    def connect(self) -> None:
        """Open the gRPC channel."""
        if self._channel is not None:
            return

        cfg = self._grpc_config
        options = [
            ("grpc.max_send_message_length", cfg.max_message_size),
            ("grpc.max_receive_message_length", cfg.max_message_size),
            ("grpc.keepalive_time_ms", cfg.keepalive_time_ms),
            ("grpc.keepalive_timeout_ms", cfg.keepalive_timeout_ms),
            ("grpc.keepalive_permit_without_calls", 1),
        ]

        if cfg.tls_cert_path and cfg.tls_key_path:
            with open(cfg.tls_cert_path, "rb") as f:
                cert = f.read()
            with open(cfg.tls_key_path, "rb") as f:
                key = f.read()
            ca = None
            if cfg.tls_ca_path:
                with open(cfg.tls_ca_path, "rb") as f:
                    ca = f.read()
            creds = grpc.ssl_channel_credentials(
                root_certificates=ca,
                private_key=key,
                certificate_chain=cert,
            )
            self._channel = grpc.secure_channel(self.address, creds, options=options)
        else:
            self._channel = grpc.insecure_channel(self.address, options=options)

        _, pb2_grpc = get_proto_modules()
        self._stub = pb2_grpc.PipelineWorkerStub(self._channel)

        logger.info("Connected to worker stage %d at %s", self.stage_id, self.address)

    def close(self) -> None:
        if self._channel is not None:
            self._channel.close()
            self._channel = None
            self._stub = None

    def wait_for_ready(self, timeout: float = 60.0, interval: float = 2.0) -> None:
        """Block until the worker responds to health-check or *timeout* expires."""
        self.connect()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                resp = self.health_check()
                if resp.ready:
                    logger.info(
                        "Worker stage %d at %s is ready (mem=%.1f GB)",
                        self.stage_id,
                        self.address,
                        resp.memory_used_gb,
                    )
                    return
            except grpc.RpcError:
                pass
            time.sleep(interval)
        raise TimeoutError(
            f"Worker stage {self.stage_id} at {self.address} not ready after {timeout}s"
        )

    # ── RPC wrappers ─────────────────────────────────────────────────────

    def forward(
        self,
        request_id: str,
        hidden_states: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Send hidden states to the worker and return its output tensor."""
        self.connect()
        pb2, _ = get_proto_modules()

        request = pb2.ForwardRequest(
            request_id=request_id,
            hidden_states=tensor_to_proto(hidden_states),
            is_prefill=is_prefill,
            seq_length=hidden_states.shape[1],
        )

        response = self._stub.Forward(
            request,
            timeout=self._grpc_config.timeout_seconds,
        )

        if not response.success:
            raise RuntimeError(
                f"Worker stage {self.stage_id} forward failed: {response.error_message}"
            )

        return proto_to_tensor(response.output)

    def health_check(self):
        self.connect()
        pb2, _ = get_proto_modules()
        return self._stub.HealthCheck(pb2.HealthCheckRequest(), timeout=10)

    def reset_cache(self, request_id: str = "") -> None:
        self.connect()
        pb2, _ = get_proto_modules()
        self._stub.ResetCache(pb2.ResetCacheRequest(request_id=request_id), timeout=10)

    def shutdown(self) -> None:
        if self._stub is None:
            return
        pb2, _ = get_proto_modules()
        try:
            self._stub.Shutdown(pb2.ShutdownRequest(reason="master shutdown"), timeout=5)
        except grpc.RpcError:
            pass
        self.close()

    # ── Extended RPCs ────────────────────────────────────────────────────

    def batch_forward(
        self,
        request_id: str,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Send a batched forward request to the worker."""
        self.connect()
        pb2, _ = get_proto_modules()
        request = pb2.BatchForwardRequest(
            request_id=request_id,
            hidden_states=tensor_to_proto(hidden_states),
            is_prefill=is_prefill,
            batch_size=batch_size,
        )
        response = self._stub.BatchForward(
            request, timeout=self._grpc_config.timeout_seconds,
        )
        if not response.success:
            raise RuntimeError(
                f"Worker stage {self.stage_id} batch_forward failed: {response.error_message}"
            )
        return proto_to_tensor(response.output)

    def rollback_cache(
        self,
        request_id: str,
        rollback_to_position: int,
    ) -> None:
        """Rollback KV cache on the worker (for speculative decoding)."""
        self.connect()
        pb2, _ = get_proto_modules()
        response = self._stub.RollbackCache(
            pb2.RollbackCacheRequest(
                request_id=request_id,
                rollback_to_position=rollback_to_position,
            ),
            timeout=10,
        )
        if not response.success:
            logger.warning(
                "RollbackCache failed on stage %d: %s",
                self.stage_id,
                response.error_message,
            )

    def rebalance_layers(
        self,
        new_layer_start: int,
        new_layer_end: int,
    ) -> None:
        """Request the worker to rebalance its layer range."""
        self.connect()
        pb2, _ = get_proto_modules()
        response = self._stub.RebalanceLayers(
            pb2.RebalanceRequest(
                new_layer_start=new_layer_start,
                new_layer_end=new_layer_end,
            ),
            timeout=30,
        )
        if not response.success:
            raise RuntimeError(
                f"Rebalance failed on stage {self.stage_id}: {response.message}"
            )
        logger.info(
            "Worker stage %d rebalanced to [%d, %d)",
            self.stage_id, new_layer_start, new_layer_end,
        )
