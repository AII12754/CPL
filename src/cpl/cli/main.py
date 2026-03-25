"""CPL command-line interface.

Usage examples::

    # Start the master node (stage 0 + API server)
    cpl master --config configs/qwen2_5_1_5b.yaml

    # Start a worker node (stages 1+)
    cpl worker --config configs/qwen2_5_1_5b.yaml --stage-id 1

    # Quick single-host test (all stages local, no gRPC)
    cpl standalone --config configs/qwen3_0_6b.yaml --prompt "Hello"
"""

from __future__ import annotations

import logging
import sys

import click

logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="cpl")
def cli():
    """CPL — CPU Pipeline-parallel LLM Inference."""


# ── Master ───────────────────────────────────────────────────────────────────


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="YAML config file")
@click.option("--log-level", default=None, help="Override log level")
@click.option("--enable-speculative", is_flag=True, default=None, help="Enable speculative decoding")
@click.option("--quantize", type=click.Choice(["int8"]), default=None, help="Apply weight quantization")
@click.option("--device", default=None, help="Override device (cpu, cuda, cuda:N, mps, auto)")
@click.option("--pp-size", default=None, type=int, help="Override pipeline parallelism size (num_stages)")
def master(config: str, log_level: str | None, enable_speculative: bool | None,
          quantize: str | None, device: str | None, pp_size: int | None):
    """Start the master node (local stage 0 + API server)."""
    from cpl.config import CPLConfig
    from cpl.utils.logging import setup_logging

    cfg = CPLConfig.from_yaml(config)
    cfg.role = "master"
    cfg.stage_id = 0
    if log_level:
        cfg.log_level = log_level
    if enable_speculative is not None:
        cfg.speculative.enabled = enable_speculative
    if quantize:
        cfg.model.quantization = quantize
    if device:
        cfg.model.device = device
    if pp_size is not None:
        cfg.pipeline.num_stages = pp_size
        cfg.pipeline.stages = []  # force re-partition
    setup_logging(cfg.log_level)

    logger.info("CPL master starting (model=%s)", cfg.model.model_name_or_path)

    # 1. Load model & build local stage
    from cpl.models.loader import load_and_split, load_tokenizer

    tokenizer = load_tokenizer(cfg)
    stage = load_and_split(cfg)

    # 2. Connect to remote workers
    from cpl.communication.grpc_client import WorkerClient

    worker_clients = []
    for wi in cfg.workers:
        client = WorkerClient(wi.address, wi.stage_id, cfg.grpc)
        worker_clients.append(client)

    # 3. Build pipeline engine
    from cpl.pipeline.engine import PipelineEngine
    from cpl.pipeline.scheduler import RequestScheduler

    engine = PipelineEngine(cfg, stage, tokenizer, worker_clients)
    engine.start()

    scheduler = RequestScheduler(
        engine,
        max_concurrent=cfg.serving.max_concurrent_requests,
        request_timeout=cfg.serving.request_timeout,
    )

    # 4. Start API server (blocking)
    from cpl.serving.api_server import run_server

    try:
        run_server(cfg, scheduler)
    finally:
        engine.shutdown()
        scheduler.shutdown()


# ── Worker ───────────────────────────────────────────────────────────────────


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="YAML config file")
@click.option("--stage-id", required=True, type=int, help="Pipeline stage ID for this worker")
@click.option("--port", default=None, type=int, help="Override gRPC port")
@click.option("--log-level", default=None, help="Override log level")
@click.option("--device", default=None, help="Override device (cpu, cuda, cuda:N, mps, auto)")
def worker(config: str, stage_id: int, port: int | None, log_level: str | None, device: str | None):
    """Start a pipeline worker node."""
    from cpl.config import CPLConfig
    from cpl.utils.logging import setup_logging

    cfg = CPLConfig.from_yaml(config)
    cfg.role = "worker"
    cfg.stage_id = stage_id
    if port is not None:
        cfg.grpc.port = port
    if log_level:
        cfg.log_level = log_level
    if device:
        cfg.model.device = device
    setup_logging(cfg.log_level)

    logger.info("CPL worker starting (stage=%d, model=%s)", stage_id, cfg.model.model_name_or_path)

    from cpl.models.loader import load_and_split

    stage = load_and_split(cfg)

    from cpl.communication.grpc_server import run_server

    run_server(stage, cfg)


# ── Standalone (single-host, all stages local) ──────────────────────────────


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="YAML config file")
@click.option("--prompt", "-p", default=None, help="Prompt for one-shot generation")
@click.option("--interactive", "-i", is_flag=True, help="Interactive REPL mode")
@click.option("--log-level", default="INFO", help="Log level")
@click.option("--quantize", type=click.Choice(["int8"]), default=None, help="Apply weight quantization")
@click.option("--device", default=None, help="Override device (cpu, cuda, cuda:N, mps, auto)")
@click.option("--pp-size", default=None, type=int, help="Override pipeline parallelism size (num_stages)")
def standalone(config: str, prompt: str | None, interactive: bool, log_level: str,
               quantize: str | None, device: str | None, pp_size: int | None):
    """Run all pipeline stages on a single host (no gRPC).

    Supports PP size > 1 for single-host multi-stage execution.
    All stages run in-process without gRPC overhead.
    """
    from cpl.config import CPLConfig
    from cpl.utils.logging import setup_logging

    cfg = CPLConfig.from_yaml(config)
    cfg.role = "master"
    cfg.log_level = log_level
    cfg.standalone = True
    if quantize:
        cfg.model.quantization = quantize
    if device:
        cfg.model.device = device

    # Set PP size: CLI override > config value
    if pp_size is not None:
        cfg.pipeline.num_stages = pp_size
        cfg.pipeline.stages = []  # force re-partition

    # Standalone mode: no remote workers
    cfg.workers = []
    cfg.stage_id = 0
    setup_logging(cfg.log_level)

    logger.info(
        "CPL standalone mode (model=%s, pp_size=%d)",
        cfg.model.model_name_or_path,
        cfg.pipeline.num_stages,
    )

    from cpl.models.loader import load_tokenizer

    tokenizer = load_tokenizer(cfg)

    from cpl.pipeline.engine import PipelineEngine

    if cfg.pipeline.num_stages == 1:
        # Single-stage: lightweight path
        from cpl.models.loader import load_and_split
        stage = load_and_split(cfg)
        engine = PipelineEngine(cfg, stage, tokenizer)
    else:
        # Multi-stage: load all stages locally
        from cpl.models.loader import load_all_stages
        stages = load_all_stages(cfg)
        engine = PipelineEngine(
            cfg, stages[0], tokenizer,
            extra_local_stages=stages[1:],
        )

    engine.start()

    if interactive or prompt is None:
        _interactive_loop(engine)
    else:
        output = engine.generate(prompt)
        click.echo(output)

    engine.shutdown()


def _interactive_loop(engine):
    """Simple REPL for interactive generation."""
    click.echo("CPL Interactive Mode (type 'exit' to quit)\n")
    while True:
        try:
            prompt = click.prompt(">>> ", prompt_suffix="")
        except (EOFError, KeyboardInterrupt):
            click.echo("\nBye!")
            break
        prompt = prompt.strip()
        if prompt.lower() in ("exit", "quit"):
            break
        if not prompt:
            continue
        click.echo()
        for token in engine.generate_stream(prompt):
            click.echo(token, nl=False)
        click.echo("\n")


# ── Serve (master with API, shorthand) ───────────────────────────────────────


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="YAML config file")
@click.option("--host", default=None, help="API server host")
@click.option("--port", default=None, type=int, help="API server port")
@click.option("--log-level", default=None, help="Log level")
@click.option("--enable-speculative", is_flag=True, default=None, help="Enable speculative decoding")
@click.option("--quantize", type=click.Choice(["int8"]), default=None, help="Apply weight quantization")
@click.option("--pp-size", default=None, type=int, help="Override pipeline parallelism size (num_stages)")
def serve(config: str, host: str | None, port: int | None, log_level: str | None,
          enable_speculative: bool | None, quantize: str | None, pp_size: int | None):
    """Start the full serving stack (master + API server)."""
    from cpl.config import CPLConfig
    from cpl.utils.logging import setup_logging

    cfg = CPLConfig.from_yaml(config)
    cfg.role = "master"
    cfg.stage_id = 0
    if host:
        cfg.serving.host = host
    if port:
        cfg.serving.port = port
    if log_level:
        cfg.log_level = log_level
    if enable_speculative is not None:
        cfg.speculative.enabled = enable_speculative
    if quantize:
        cfg.model.quantization = quantize
    if pp_size is not None:
        cfg.pipeline.num_stages = pp_size
        cfg.pipeline.stages = []  # force re-partition
    setup_logging(cfg.log_level)

    # Same as master command
    from cpl.models.loader import load_and_split, load_tokenizer
    from cpl.communication.grpc_client import WorkerClient
    from cpl.pipeline.engine import PipelineEngine
    from cpl.pipeline.scheduler import RequestScheduler
    from cpl.serving.api_server import run_server

    tokenizer = load_tokenizer(cfg)
    stage = load_and_split(cfg)

    worker_clients = [
        WorkerClient(wi.address, wi.stage_id, cfg.grpc) for wi in cfg.workers
    ]

    engine = PipelineEngine(cfg, stage, tokenizer, worker_clients)
    engine.start()

    scheduler = RequestScheduler(
        engine,
        max_concurrent=cfg.serving.max_concurrent_requests,
        request_timeout=cfg.serving.request_timeout,
    )

    try:
        run_server(cfg, scheduler)
    finally:
        engine.shutdown()
        scheduler.shutdown()


if __name__ == "__main__":
    cli()


# ── Tune ─────────────────────────────────────────────────────────────────────


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="YAML config file")
@click.option("--num-stages", default=2, type=int, help="Number of pipeline stages")
@click.option("--save-config", default=None, type=click.Path(), help="Save tuned config to YAML")
def tune(config: str, num_stages: int, save_config: str | None):
    """Auto-tune thread count and pipeline partition."""
    from cpl.config import CPLConfig
    from cpl.utils.logging import setup_logging

    cfg = CPLConfig.from_yaml(config)
    setup_logging(cfg.log_level)

    logger.info("Auto-tuner starting (model=%s)", cfg.model.model_name_or_path)

    from transformers import AutoModelForCausalLM
    import torch

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(cfg.model.dtype.lower(), torch.float32)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.model_name_or_path, torch_dtype=dtype, device_map="cpu",
        trust_remote_code=cfg.model.trust_remote_code,
    )
    model.eval()

    from cpl.models.registry import get_adapter
    model_type = getattr(model.config, "model_type", "").lower()
    parts = get_adapter(model_type)(model)

    from cpl.pipeline.tuner import AutoTuner
    tuner = AutoTuner(cfg)
    tuner.tune_threads(parts.layers, parts.hidden_size)
    latencies = tuner.profile_layers(parts.layers, parts.hidden_size)
    partitions = tuner.suggest_partition(num_stages, latencies)
    tuner.apply_partition(partitions)

    click.echo(f"\nSuggested partition for {num_stages} stages:")
    for i, (s, e) in enumerate(partitions):
        click.echo(f"  Stage {i}: layers [{s}, {e})")

    if save_config:
        cfg.to_yaml(save_config)
        click.echo(f"\nTuned config saved to {save_config}")
