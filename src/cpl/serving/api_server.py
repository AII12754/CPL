"""FastAPI REST server for the CPL inference framework.

Exposes OpenAI-compatible ``/v1/chat/completions`` and ``/v1/completions``
endpoints as well as health and metrics routes.

``create_app()`` returns a FastAPI application; ``run_server()`` starts it
with Uvicorn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from cpl.config import CPLConfig, GenerationConfig
from cpl.pipeline.scheduler import RequestScheduler

logger = logging.getLogger(__name__)

# ── Request / Response schemas ───────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: List[ChatMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stream: bool = False
    repetition_penalty: Optional[float] = None


class CompletionRequest(BaseModel):
    model: str = ""
    prompt: str
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stream: bool = False
    repetition_penalty: Optional[float] = None


class HealthResponse(BaseModel):
    status: str
    model: str
    active_requests: int


# ── App factory ──────────────────────────────────────────────────────────────


def create_app(config: CPLConfig, scheduler: RequestScheduler) -> FastAPI:
    app = FastAPI(title="CPL Inference Server", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Health ───────────────────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="ok",
            model=config.model.model_name_or_path,
            active_requests=scheduler.active_count,
        )

    # ── Chat Completions (OpenAI-compatible) ─────────────────────────────

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        prompt = _render_chat(req.messages)
        gen_cfg = _merge_gen_config(config.generation, req)
        request_id = uuid.uuid4().hex

        if req.stream:
            return StreamingResponse(
                _stream_sse(scheduler, prompt, gen_cfg, request_id, config.model.model_name_or_path),
                media_type="text/event-stream",
            )

        try:
            text = await scheduler.submit(prompt, gen_cfg, request_id)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Generation timed out")
        except Exception as exc:
            logger.error("Generation error: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail=str(exc))

        return _chat_response(text, config.model.model_name_or_path, request_id)

    # ── Text Completions ─────────────────────────────────────────────────

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        gen_cfg = _merge_gen_config(config.generation, req)
        request_id = uuid.uuid4().hex

        if req.stream:
            return StreamingResponse(
                _stream_sse_completion(
                    scheduler, req.prompt, gen_cfg, request_id, config.model.model_name_or_path
                ),
                media_type="text/event-stream",
            )

        try:
            text = await scheduler.submit(req.prompt, gen_cfg, request_id)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Generation timed out")
        except Exception as exc:
            logger.error("Generation error: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail=str(exc))

        return _completion_response(text, config.model.model_name_or_path, request_id)

    return app


# ── Helpers ──────────────────────────────────────────────────────────────────


def _render_chat(messages: List[ChatMessage]) -> str:
    """Convert chat messages into a single prompt string.

    Uses a simple ChatML-style format.  Override for model-specific templates.
    """
    parts: list[str] = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def _merge_gen_config(defaults: GenerationConfig, req) -> GenerationConfig:
    overrides: Dict[str, Any] = {}
    if req.max_tokens is not None:
        overrides["max_new_tokens"] = req.max_tokens
    if req.temperature is not None:
        overrides["temperature"] = req.temperature
    if req.top_p is not None:
        overrides["top_p"] = req.top_p
    if req.top_k is not None:
        overrides["top_k"] = req.top_k
    if req.repetition_penalty is not None:
        overrides["repetition_penalty"] = req.repetition_penalty
    return defaults.model_copy(update=overrides)


def _chat_response(text: str, model: str, request_id: str) -> dict:
    return {
        "id": f"chatcmpl-{request_id[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _completion_response(text: str, model: str, request_id: str) -> dict:
    return {
        "id": f"cmpl-{request_id[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
    }


async def _stream_sse(scheduler, prompt, gen_cfg, request_id, model):
    """Yield SSE events for streaming chat completions."""
    try:
        async for token in scheduler.submit_stream(prompt, gen_cfg, request_id):
            chunk = {
                "id": f"chatcmpl-{request_id[:12]}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": token}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    except asyncio.TimeoutError:
        yield 'data: {"error": "timeout"}\n\n'
    yield "data: [DONE]\n\n"


async def _stream_sse_completion(scheduler, prompt, gen_cfg, request_id, model):
    try:
        async for token in scheduler.submit_stream(prompt, gen_cfg, request_id):
            chunk = {
                "id": f"cmpl-{request_id[:12]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "text": token, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    except asyncio.TimeoutError:
        yield 'data: {"error": "timeout"}\n\n'
    yield "data: [DONE]\n\n"


# ── Server runner ────────────────────────────────────────────────────────────


def run_server(config: CPLConfig, scheduler: RequestScheduler) -> None:
    """Start the API server (blocking)."""
    import uvicorn

    app = create_app(config, scheduler)
    logger.info(
        "Starting API server on %s:%d", config.serving.host, config.serving.port
    )
    uvicorn.run(
        app,
        host=config.serving.host,
        port=config.serving.port,
        log_level=config.log_level.lower(),
        access_log=True,
    )
