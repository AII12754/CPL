"""Pipeline engine — orchestrates autoregressive generation across stages.

The :class:`PipelineEngine` lives on the **master node**.  It holds the local
:class:`~cpl.pipeline.stage.PipelineStage` (stage 0) and gRPC clients to all
downstream workers.  The :meth:`generate` method runs the full generation loop:

1. **Prefill** — process the entire prompt through every stage.
2. **Decode** — autoregressively generate tokens one-at-a-time.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Iterator, List, Optional

import torch

from cpl.config import CPLConfig, GenerationConfig
from cpl.pipeline.stage import PipelineStage

logger = logging.getLogger(__name__)


class PipelineEngine:
    """Coordinates multi-host pipeline-parallel text generation."""

    def __init__(
        self,
        config: CPLConfig,
        local_stage: PipelineStage,
        tokenizer: object,
        worker_clients: Optional[List] = None,
    ) -> None:
        self.config = config
        self.local_stage = local_stage
        self.tokenizer = tokenizer
        self.worker_clients = worker_clients or []
        self._started = False

    # ── Lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._started:
            return
        for client in self.worker_clients:
            client.wait_for_ready()
        self._started = True
        logger.info(
            "Pipeline engine started with %d remote worker(s)", len(self.worker_clients)
        )

    def shutdown(self) -> None:
        for client in self.worker_clients:
            try:
                client.shutdown()
            except Exception:
                logger.warning("Failed to shutdown worker %s", client.address, exc_info=True)
        self._started = False

    # ── Generation ───────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        gen_config: Optional[GenerationConfig] = None,
        request_id: Optional[str] = None,
    ) -> str:
        """Synchronous text generation.  Returns the full output text."""
        tokens: list[str] = []
        for token_text in self.generate_stream(prompt, gen_config, request_id):
            tokens.append(token_text)
        return "".join(tokens)

    @torch.inference_mode()
    def generate_stream(
        self,
        prompt: str,
        gen_config: Optional[GenerationConfig] = None,
        request_id: Optional[str] = None,
    ) -> Iterator[str]:
        """Generator that yields one token string at a time."""
        gen_config = gen_config or self.config.generation
        request_id = request_id or uuid.uuid4().hex

        t0 = time.perf_counter()

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids: torch.Tensor = inputs["input_ids"]  # [1, seq_len]
        prompt_len = input_ids.shape[1]

        eos_token_id = self.tokenizer.eos_token_id

        # ── PREFILL ──────────────────────────────────────────────────────
        logits = self._run_pipeline(
            request_id=request_id,
            input_ids=input_ids,
            hidden_states=None,
            is_prefill=True,
        )

        prefill_time = time.perf_counter() - t0
        logger.info(
            "[%s] Prefill done — %d tokens in %.2f s (%.1f tok/s)",
            request_id[:8],
            prompt_len,
            prefill_time,
            prompt_len / prefill_time if prefill_time > 0 else 0.0,
        )

        # ── DECODE LOOP ─────────────────────────────────────────────────
        generated_ids: list[int] = []
        next_token_id = self._sample(logits, gen_config)

        for _step in range(gen_config.max_new_tokens):
            token_id = next_token_id.item()

            if token_id == eos_token_id:
                break

            generated_ids.append(token_id)

            # Yield decoded token
            token_str = self.tokenizer.decode(
                [token_id], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            yield token_str

            # Forward the new token through the full pipeline
            new_input = torch.tensor([[token_id]], dtype=torch.long)
            logits = self._run_pipeline(
                request_id=request_id,
                input_ids=new_input,
                hidden_states=None,
                is_prefill=False,
            )
            next_token_id = self._sample(logits, gen_config)

        # Cleanup caches
        self.reset_caches(request_id)

        total_time = time.perf_counter() - t0
        n_gen = len(generated_ids)
        decode_time = total_time - prefill_time
        logger.info(
            "[%s] Generation complete — %d tokens in %.2f s (decode %.1f tok/s)",
            request_id[:8],
            n_gen,
            total_time,
            n_gen / decode_time if decode_time > 0 else 0.0,
        )

    # ── Pipeline execution ───────────────────────────────────────────────

    def _run_pipeline(
        self,
        request_id: str,
        input_ids: Optional[torch.Tensor],
        hidden_states: Optional[torch.Tensor],
        is_prefill: bool,
    ) -> torch.Tensor:
        """Run data through local stage, then each remote worker in order."""
        # Local stage (stage 0)
        output = self.local_stage.forward(
            request_id=request_id,
            input_ids=input_ids,
            hidden_states=hidden_states,
            is_prefill=is_prefill,
        )

        # Remote stages
        for client in self.worker_clients:
            output = client.forward(
                request_id=request_id,
                hidden_states=output,
                is_prefill=is_prefill,
            )

        return output  # logits from the last stage

    def reset_caches(self, request_id: str) -> None:
        self.local_stage.reset_cache(request_id)
        for client in self.worker_clients:
            try:
                client.reset_cache(request_id)
            except Exception:
                logger.warning("Failed to reset cache on worker %s", client.address)

    # ── Sampling ─────────────────────────────────────────────────────────

    @staticmethod
    def _sample(logits: torch.Tensor, gen_config: GenerationConfig) -> torch.Tensor:
        """Sample the next token from logits [1, 1, vocab_size]."""
        logits = logits[:, -1, :]  # [1, vocab_size]

        # Repetition penalty — skipped here for simplicity (applied in full
        # implementation via generated_ids history).

        if not gen_config.do_sample:
            return logits.argmax(dim=-1)

        # Temperature
        if gen_config.temperature > 0 and gen_config.temperature != 1.0:
            logits = logits / gen_config.temperature

        # Top-K
        if gen_config.top_k > 0:
            top_k = min(gen_config.top_k, logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

        # Top-P (nucleus)
        if 0 < gen_config.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            remove_mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= gen_config.top_p
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
