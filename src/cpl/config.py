"""Configuration management for the CPL framework.

All configuration is defined via Pydantic models and can be loaded from YAML files
or constructed programmatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelConfig(BaseModel):
    """Model-specific configuration."""

    model_name_or_path: str
    dtype: str = "float32"
    max_seq_length: int = 4096
    trust_remote_code: bool = True
    quantization: Optional[str] = None  # "int8", "int4", or None
    device: str = "cpu"  # "cpu", "cuda", "cuda:N", "mps", or "auto"


class StageConfig(BaseModel):
    """Configuration for a single pipeline stage."""

    stage_id: int
    layer_start: int  # inclusive
    layer_end: int  # exclusive
    is_first: bool = False
    is_last: bool = False
    device: str = ""  # per-stage device override; empty = inherit from model.device


class PipelineConfig(BaseModel):
    """Pipeline parallelism configuration."""

    num_stages: int = 1
    stages: List[StageConfig] = Field(default_factory=list)

    def auto_partition(self, num_layers: int) -> None:
        """Evenly partition *num_layers* across ``num_stages``.

        Raises :class:`ValueError` if ``num_stages`` exceeds *num_layers*.
        """
        if self.num_stages < 1:
            raise ValueError(f"num_stages must be ≥ 1, got {self.num_stages}")
        if self.num_stages > num_layers:
            raise ValueError(
                f"num_stages ({self.num_stages}) exceeds model layer count "
                f"({num_layers}). Each stage needs at least one layer."
            )

        per_stage = num_layers // self.num_stages
        remainder = num_layers % self.num_stages

        self.stages.clear()
        start = 0
        for i in range(self.num_stages):
            extra = 1 if i < remainder else 0
            end = start + per_stage + extra
            self.stages.append(
                StageConfig(
                    stage_id=i,
                    layer_start=start,
                    layer_end=end,
                    is_first=(i == 0),
                    is_last=(i == self.num_stages - 1),
                )
            )
            start = end

    def validate_stages(self, num_layers: int) -> None:
        """Validate that configured stages are consistent.

        Checks: correct count, no gaps / overlaps, full layer coverage.
        """
        if not self.stages:
            return  # will be auto-partitioned later

        if len(self.stages) != self.num_stages:
            raise ValueError(
                f"num_stages={self.num_stages} but {len(self.stages)} stage(s) defined"
            )

        sorted_stages = sorted(self.stages, key=lambda s: s.stage_id)

        # Check sequential IDs
        for i, s in enumerate(sorted_stages):
            if s.stage_id != i:
                raise ValueError(
                    f"Stage IDs must be sequential starting from 0. "
                    f"Expected {i}, got {s.stage_id}"
                )

        # Check layer coverage: no gaps or overlaps
        expected_start = 0
        for s in sorted_stages:
            if s.layer_start != expected_start:
                raise ValueError(
                    f"Stage {s.stage_id}: layer_start={s.layer_start} but "
                    f"expected {expected_start} (gap or overlap detected)"
                )
            if s.layer_end <= s.layer_start:
                raise ValueError(
                    f"Stage {s.stage_id}: layer_end ({s.layer_end}) must be "
                    f"> layer_start ({s.layer_start})"
                )
            expected_start = s.layer_end

        if expected_start != num_layers:
            raise ValueError(
                f"Stages cover layers [0, {expected_start}) but model has "
                f"{num_layers} layers"
            )


class GRPCConfig(BaseModel):
    """gRPC transport configuration."""

    host: str = "0.0.0.0"
    port: int = 50051
    max_message_size: int = 256 * 1024 * 1024  # 256 MiB
    tls_cert_path: Optional[str] = None
    tls_key_path: Optional[str] = None
    tls_ca_path: Optional[str] = None
    keepalive_time_ms: int = 30_000
    keepalive_timeout_ms: int = 10_000
    timeout_seconds: float = 300.0


class WorkerInfo(BaseModel):
    """Connection info for a downstream pipeline worker."""

    address: str  # host:port
    stage_id: int


class ServingConfig(BaseModel):
    """REST API serving configuration."""

    host: str = "0.0.0.0"
    port: int = 8080
    max_concurrent_requests: int = 64
    request_timeout: float = 300.0
    monitor_port: int = 8081  # web dashboard port


class GenerationConfig(BaseModel):
    """Default text-generation parameters."""

    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    do_sample: bool = True


class SpeculativeConfig(BaseModel):
    """Speculative decoding configuration."""

    enabled: bool = False
    draft_model: str = ""  # e.g. "Qwen/Qwen3-0.6B"
    draft_dtype: str = "float32"
    num_speculative_tokens: int = 5  # K candidates per step
    draft_device: str = "cpu"


class KVCacheConfig(BaseModel):
    """KV cache compression configuration."""

    quantize: bool = False  # quantize KV cache to int8
    max_cache_tokens: int = 0  # sliding window size, 0 = unlimited
    eviction_policy: str = "lru"  # "lru" or "heavy_hitter"


class PrefixCacheConfig(BaseModel):
    """Prefix cache sharing configuration."""

    enabled: bool = True
    max_entries: int = 128
    min_prefix_length: int = 16  # minimum shared prefix token count


class P2PConfig(BaseModel):
    """Peer-to-peer discovery configuration."""

    enabled: bool = False
    discovery_port: int = 50060
    announce_interval: int = 10  # seconds
    bootstrap_peers: List[str] = Field(default_factory=list)


class TunerConfig(BaseModel):
    """Auto performance tuner configuration."""

    enabled: bool = False
    benchmark_samples: int = 3
    auto_threads: bool = True
    auto_partition: bool = True


class CPLConfig(BaseModel):
    """Top-level configuration for the CPL framework."""

    model: ModelConfig
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    grpc: GRPCConfig = Field(default_factory=GRPCConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    speculative: SpeculativeConfig = Field(default_factory=SpeculativeConfig)
    kv_cache: KVCacheConfig = Field(default_factory=KVCacheConfig)
    prefix_cache: PrefixCacheConfig = Field(default_factory=PrefixCacheConfig)
    p2p: P2PConfig = Field(default_factory=P2PConfig)
    tuner: TunerConfig = Field(default_factory=TunerConfig)
    workers: List[WorkerInfo] = Field(default_factory=list)
    role: str = "master"  # "master" | "worker"
    stage_id: int = 0
    log_level: str = "INFO"

    standalone: bool = False  # set by CLI standalone command

    @model_validator(mode="after")
    def _validate_workers(self) -> "CPLConfig":
        if (
            self.role == "master"
            and self.pipeline.num_stages > 1
            and not self.workers
            and not self.standalone
        ):
            if not self.p2p.enabled:
                raise ValueError(
                    "Master node must specify workers when num_stages > 1 "
                    "(or enable P2P discovery, or use standalone mode)."
                )
        return self

    # ── Device helpers ───────────────────────────────────────────────────

    def resolve_device_for_stage(self, stage_id: int) -> str:
        """Return the effective device string for a given stage.

        Priority: ``StageConfig.device`` (if set) > ``ModelConfig.device``.
        """
        for s in self.pipeline.stages:
            if s.stage_id == stage_id and s.device:
                return s.device
        return self.model.device

    # ── I/O helpers ──────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CPLConfig":
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.model_dump(), fh, default_flow_style=False, sort_keys=False)
