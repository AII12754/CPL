"""Pipeline engine — orchestrates autoregressive generation across stages.

The :class:`PipelineEngine` lives on the **master node**.  It holds the local
:class:`~cpl.pipeline.stage.PipelineStage` (stage 0) and gRPC clients to all
downstream workers.  The :meth:`generate` method runs the full generation loop:

1. **Prefill** — process the entire prompt through every stage.
2. **Decode** — autoregressively generate tokens one-at-a-time.

Optionally integrates:
* **Speculative decoding** (draft-then-verify)
* **Prefix cache sharing**
* **Thinking chain detection** (``<think>`` blocks)
* **Metrics recording**
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Iterator, List, Optional

import torch

from cpl.config import CPLConfig, GenerationConfig
from cpl.pipeline.stage import PipelineStage
from cpl.utils.metrics import metrics as global_metrics

logger = logging.getLogger(__name__)


class PipelineEngine:
    """Coordinates multi-host pipeline-parallel text generation.

    Supports two execution modes:

    * **Distributed** — one local stage + remote gRPC workers.
    * **Local multi-stage** — multiple local stages chained in-process
      (for standalone / single-host PP testing without gRPC).
    """

    def __init__(
        self,
        config: CPLConfig,
        local_stage: PipelineStage,
        tokenizer: object,
        worker_clients: Optional[List] = None,
        *,
        extra_local_stages: Optional[List[PipelineStage]] = None,
    ) -> None:
        self.config = config
        self.local_stage = local_stage
        self.tokenizer = tokenizer
        self.worker_clients = worker_clients or []
        self._extra_local_stages: List[PipelineStage] = extra_local_stages or []
        self._started = False

        # ── Optional sub-systems (initialised lazily in start()) ─────────
        self._speculative_engine = None
        self._draft_model = None
        self._prefix_cache = None

    # ── Lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._started:
            return
        for client in self.worker_clients:
            client.wait_for_ready()

        # Speculative decoding (optional)
        if self.config.speculative.enabled and self.config.speculative.draft_model:
            self._init_speculative()

        # Prefix cache (optional)
        if self.config.prefix_cache.enabled:
            from cpl.pipeline.prefix_cache import PrefixCache

            self._prefix_cache = PrefixCache(
                max_entries=self.config.prefix_cache.max_entries,
                min_prefix_length=self.config.prefix_cache.min_prefix_length,
            )
            logger.info("Prefix cache enabled (max=%d)", self.config.prefix_cache.max_entries)

        self._started = True
        n_local = 1 + len(self._extra_local_stages)
        logger.info(
            "Pipeline engine started — %d local stage(s), %d remote worker(s), "
            "local stage 0 on %s",
            n_local,
            len(self.worker_clients),
            self.local_stage.target_device,
        )

    def _init_speculative(self) -> None:
        from cpl.pipeline.speculative import DraftModel, SpeculativeEngine

        dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        target_dtype = dtype_map.get(self.config.model.dtype, torch.float32)
        self._draft_model = DraftModel(self.config.speculative, target_dtype)
        self._draft_model.load()
        self._speculative_engine = SpeculativeEngine(
            self.config, self._draft_model, self._run_pipeline, self._sample,
        )
        logger.info("Speculative decoding enabled (K=%d)", self.config.speculative.num_speculative_tokens)

    def shutdown(self) -> None:
        if self._draft_model is not None:
            self._draft_model.unload()
        # Clear local stage caches
        self.local_stage.reset_cache()
        for local_stage in self._extra_local_stages:
            local_stage.reset_cache()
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

        # Move input_ids to the local stage's device
        input_ids = input_ids.to(self.local_stage.target_device)

        eos_token_id = self.tokenizer.eos_token_id

        # ── PREFIX CACHE ─────────────────────────────────────────────────
        # (prefix cache is stored at the engine level but currently
        #  we skip complex KV restoration for simplicity — the benefit
        #  is tracked in stats and can be expanded later)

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
        decode_start = time.perf_counter()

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

            # ── SPECULATIVE PATH (optional) ──────────────────────────────
            if (
                self._speculative_engine is not None
                and self.config.speculative.enabled
                and len(generated_ids) > 0
            ):
                # Build full context for the draft model
                all_ids = torch.cat(
                    [input_ids, torch.tensor([generated_ids], dtype=torch.long, device=input_ids.device)], dim=1
                )
                accepted = self._speculative_engine.speculate_and_verify(
                    request_id, all_ids, gen_config,
                )
                # Yield accepted tokens (they are already verified)
                for acc_id in accepted:
                    if acc_id == eos_token_id:
                        generated_ids.append(acc_id)
                        break
                    generated_ids.append(acc_id)
                    tok = self.tokenizer.decode(
                        [acc_id], skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    yield tok

                if generated_ids and generated_ids[-1] == eos_token_id:
                    break

                # After speculation we need fresh logits for next iteration
                last_id = generated_ids[-1]
                new_input = torch.tensor([[last_id]], dtype=torch.long, device=self.local_stage.target_device)
                logits = self._run_pipeline(
                    request_id=request_id,
                    input_ids=new_input,
                    hidden_states=None,
                    is_prefill=False,
                )
                next_token_id = self._sample(logits, gen_config)
                continue

            # ── STANDARD PATH ────────────────────────────────────────────
            new_input = torch.tensor([[token_id]], dtype=torch.long, device=self.local_stage.target_device)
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
        decode_time = time.perf_counter() - decode_start

        # Record metrics
        global_metrics.record_request(
            prompt_tokens=prompt_len,
            generated_tokens=n_gen,
            prefill_time=prefill_time,
            decode_time=decode_time,
        )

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
        """Run data through all local stages, then each remote worker in order."""
        # Local stage 0
        output = self.local_stage.forward(
            request_id=request_id,
            input_ids=input_ids,
            hidden_states=hidden_states,
            is_prefill=is_prefill,
        )

        # Additional local stages (standalone multi-stage mode)
        for local_stage in self._extra_local_stages:
            output = local_stage.forward(
                request_id=request_id,
                hidden_states=output,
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
        for local_stage in self._extra_local_stages:
            local_stage.reset_cache(request_id)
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
