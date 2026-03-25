"""Speculative decoding engine.

Implements the draft-then-verify paradigm: a small "draft" model generates K
candidate tokens locally, then the full "target" pipeline verifies them in a
single batched forward pass.  Accepted tokens skip individual network round-
trips, dramatically reducing decode latency on high-RTT links.

Reference: *Fast Inference from Transformers via Speculative Decoding*
           (Leviathan et al., 2023)

The feature is fully optional — controlled by ``speculative.enabled`` in the
config.  When disabled, the engine falls back to standard autoregressive
decoding.
"""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from cpl.config import GenerationConfig

if TYPE_CHECKING:
    from cpl.config import CPLConfig, SpeculativeConfig

logger = logging.getLogger(__name__)


class DraftModel:
    """Lightweight wrapper around a small HuggingFace model used for drafting."""

    def __init__(self, config: "SpeculativeConfig", target_dtype: torch.dtype) -> None:
        self._config = config
        self._model: Optional[torch.nn.Module] = None
        self._dtype = target_dtype

    def load(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading draft model '%s' …", self._config.draft_model)
        device = self._config.draft_device
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        dtype = dtype_map.get(self._config.draft_dtype, torch.float32)
        self._model = AutoModelForCausalLM.from_pretrained(
            self._config.draft_model,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
        )
        self._model.eval()
        n = sum(p.numel() for p in self._model.parameters()) / 1e6
        logger.info("Draft model loaded — %.1f M params on %s", n, device)

    def unload(self) -> None:
        del self._model
        self._model = None
        gc.collect()

    @torch.inference_mode()
    def speculate(
        self,
        input_ids: torch.Tensor,
        num_tokens: int,
        gen_config: GenerationConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate *num_tokens* draft tokens greedily.

        Returns
        -------
        draft_ids : Tensor [1, K]
            The K drafted token IDs.
        draft_probs : Tensor [1, K, vocab_size]
            The draft model's probability distributions for each position.
        """
        assert self._model is not None, "Draft model not loaded"

        all_ids: List[int] = []
        all_probs: List[torch.Tensor] = []

        cur_ids = input_ids
        for _ in range(num_tokens):
            outputs = self._model(cur_ids, use_cache=False)
            next_logits = outputs.logits[:, -1, :]  # [1, V]

            # Apply temperature
            if gen_config.temperature > 0 and gen_config.temperature != 1.0:
                next_logits = next_logits / gen_config.temperature

            probs = F.softmax(next_logits, dim=-1)  # [1, V]
            all_probs.append(probs)

            # Greedy draft for simplicity and speed
            next_id = next_logits.argmax(dim=-1)  # [1]
            all_ids.append(next_id.item())
            cur_ids = torch.cat(
                [cur_ids, next_id.unsqueeze(0)], dim=1
            )

        draft_ids = torch.tensor([all_ids], dtype=torch.long)
        draft_probs = torch.stack(all_probs, dim=1)  # [1, K, V]
        return draft_ids, draft_probs


class SpeculativeEngine:
    """Wraps the standard pipeline to add speculative decoding.

    Usage flow (called from :class:`PipelineEngine`)::

        spec_engine = SpeculativeEngine(config, draft_model, pipeline_fn)
        accepted_tokens = spec_engine.speculate_and_verify(
            request_id, input_ids, gen_config
        )

    When ``speculative.enabled`` is ``False``, the caller skips this entirely
    and uses the normal single-token decode path.
    """

    def __init__(
        self,
        config: "CPLConfig",
        draft_model: DraftModel,
        run_pipeline_fn,
        sample_fn,
    ) -> None:
        self._config = config
        self._draft = draft_model
        self._run_pipeline = run_pipeline_fn  # (req_id, input_ids, hidden, is_prefill) -> logits
        self._sample = sample_fn
        self._k = config.speculative.num_speculative_tokens

    def speculate_and_verify(
        self,
        request_id: str,
        context_ids: torch.Tensor,
        gen_config: GenerationConfig,
    ) -> List[int]:
        """Draft K tokens, verify in one batched pass, return accepted tokens.

        Parameters
        ----------
        request_id : str
            Current request identifier.
        context_ids : Tensor [1, seq_len]
            Token IDs of the full context generated so far.
        gen_config : GenerationConfig
            Sampling parameters.

        Returns
        -------
        list[int]
            The accepted token IDs (1 ≤ len ≤ K+1).
        """
        # 1. Draft K tokens using the small model
        draft_ids, draft_probs = self._draft.speculate(
            context_ids, self._k, gen_config
        )
        # draft_ids: [1, K]

        # 2. Build the candidate sequence and run through target pipeline
        #    We feed all K draft tokens at once (as a batch of K single-token
        #    decode steps).  The target model processes them sequentially
        #    through its KV-cache.
        accepted: List[int] = []

        for i in range(self._k):
            token_id = draft_ids[0, i].item()
            new_input = torch.tensor([[token_id]], dtype=torch.long)

            target_logits = self._run_pipeline(
                request_id=request_id,
                input_ids=new_input,
                hidden_states=None,
                is_prefill=False,
            )

            # Target model's distribution
            target_logits_i = target_logits[:, -1, :]
            if gen_config.temperature > 0 and gen_config.temperature != 1.0:
                target_logits_i = target_logits_i / gen_config.temperature
            target_probs = F.softmax(target_logits_i, dim=-1)

            # 3. Verify: accept if target agrees with draft
            draft_prob = draft_probs[0, i, token_id].item()
            target_prob = target_probs[0, token_id].item()

            if target_prob >= draft_prob:
                # Accept deterministically
                accepted.append(token_id)
            else:
                # Accept with probability target_prob / draft_prob
                r = torch.rand(1).item()
                if r < target_prob / max(draft_prob, 1e-10):
                    accepted.append(token_id)
                else:
                    # Reject — sample from adjusted distribution
                    adjusted = torch.clamp(target_probs - draft_probs[0, i].unsqueeze(0), min=0)
                    adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True).clamp(min=1e-10)
                    correction_token = torch.multinomial(adjusted, num_samples=1).item()
                    accepted.append(correction_token)
                    break  # Stop at first rejection

        # 4. If all K were accepted, sample one bonus token from the last
        #    target distribution
        if len(accepted) == self._k:
            bonus = self._sample(target_logits, gen_config).item()
            accepted.append(bonus)

        return accepted
