"""Request scheduler with bounded concurrency and timeout management.

The :class:`RequestScheduler` sits in front of :class:`PipelineEngine` and
provides:

* Bounded concurrency (``max_concurrent_requests``).
* Per-request timeout enforcement.
* Async-to-sync bridging so that FastAPI ``async`` endpoints can drive the
  synchronous generation loop without blocking the event loop entirely.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import AsyncIterator, Optional

from cpl.config import GenerationConfig
from cpl.pipeline.engine import PipelineEngine

logger = logging.getLogger(__name__)


class RequestStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass
class RequestContext:
    request_id: str
    prompt: str
    gen_config: GenerationConfig
    status: RequestStatus = RequestStatus.QUEUED


class RequestScheduler:
    """Manages request lifecycle and concurrency control."""

    def __init__(
        self,
        engine: PipelineEngine,
        max_concurrent: int = 64,
        request_timeout: float = 300.0,
    ) -> None:
        self._engine = engine
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._timeout = request_timeout
        self._pool = ThreadPoolExecutor(max_workers=max_concurrent, thread_name_prefix="cpl-gen")
        self._active: dict[str, RequestContext] = {}

    async def submit(
        self,
        prompt: str,
        gen_config: Optional[GenerationConfig] = None,
        request_id: Optional[str] = None,
    ) -> str:
        """Submit a request and return the full generated text."""
        request_id = request_id or uuid.uuid4().hex
        gen_config = gen_config or self._engine.config.generation
        ctx = RequestContext(request_id=request_id, prompt=prompt, gen_config=gen_config)

        async with self._semaphore:
            ctx.status = RequestStatus.RUNNING
            self._active[request_id] = ctx
            try:
                loop = asyncio.get_running_loop()
                result = await asyncio.wait_for(
                    loop.run_in_executor(
                        self._pool,
                        self._engine.generate,
                        prompt,
                        gen_config,
                        request_id,
                    ),
                    timeout=self._timeout,
                )
                ctx.status = RequestStatus.COMPLETED
                return result
            except asyncio.TimeoutError:
                ctx.status = RequestStatus.TIMEOUT
                self._engine.reset_caches(request_id)
                raise
            except Exception:
                ctx.status = RequestStatus.FAILED
                self._engine.reset_caches(request_id)
                raise
            finally:
                self._active.pop(request_id, None)

    async def submit_stream(
        self,
        prompt: str,
        gen_config: Optional[GenerationConfig] = None,
        request_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Submit a request and yield tokens as they are generated."""
        request_id = request_id or uuid.uuid4().hex
        gen_config = gen_config or self._engine.config.generation
        ctx = RequestContext(request_id=request_id, prompt=prompt, gen_config=gen_config)

        async with self._semaphore:
            ctx.status = RequestStatus.RUNNING
            self._active[request_id] = ctx
            try:
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue = asyncio.Queue()

                def _produce():
                    try:
                        for tok in self._engine.generate_stream(
                            prompt, gen_config, request_id
                        ):
                            loop.call_soon_threadsafe(queue.put_nowait, tok)
                    except Exception as exc:  # noqa: BLE001
                        loop.call_soon_threadsafe(queue.put_nowait, exc)
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                self._pool.submit(_produce)

                while True:
                    item = await asyncio.wait_for(queue.get(), timeout=self._timeout)
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    yield item

                ctx.status = RequestStatus.COMPLETED
            except asyncio.TimeoutError:
                ctx.status = RequestStatus.TIMEOUT
                self._engine.reset_caches(request_id)
                raise
            except Exception:
                ctx.status = RequestStatus.FAILED
                raise
            finally:
                self._active.pop(request_id, None)

    @property
    def active_count(self) -> int:
        return len(self._active)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
