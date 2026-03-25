"""Configuration management for the CPL framework.

All configuration is defined via Pydantic models and can be loaded from YAML files
or constructed programmatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelConfig(BaseModel):
    """Model-specific configuration."""

    model_name_or_path: str
    dtype: str = "float32"
    max_seq_length: int = 4096
    trust_remote_code: bool = True


class StageConfig(BaseModel):
    """Configuration for a single pipeline stage."""

    stage_id: int
    layer_start: int  # inclusive
    layer_end: int  # exclusive
    is_first: bool = False
    is_last: bool = False


class PipelineConfig(BaseModel):
    """Pipeline parallelism configuration."""

    num_stages: int = 2
    stages: List[StageConfig] = Field(default_factory=list)

    def auto_partition(self, num_layers: int) -> None:
        """Evenly partition *num_layers* across ``num_stages``."""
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


class GenerationConfig(BaseModel):
    """Default text-generation parameters."""

    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    do_sample: bool = True


class CPLConfig(BaseModel):
    """Top-level configuration for the CPL framework."""

    model: ModelConfig
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    grpc: GRPCConfig = Field(default_factory=GRPCConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    workers: List[WorkerInfo] = Field(default_factory=list)
    role: str = "master"  # "master" | "worker"
    stage_id: int = 0
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _validate_workers(self) -> "CPLConfig":
        if self.role == "master" and self.pipeline.num_stages > 1 and not self.workers:
            raise ValueError(
                "Master node must specify at least one worker when num_stages > 1."
            )
        return self

    # ── I/O helpers ──────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CPLConfig":
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.model_dump(), fh, default_flow_style=False, sort_keys=False)
