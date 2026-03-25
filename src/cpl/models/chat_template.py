"""Adaptive chat template rendering.

Uses the tokenizer's built-in Jinja2 ``chat_template`` when available
(preferred), falling back to a set of well-known formats (ChatML, Llama-3,
Qwen).  This replaces the hard-coded ChatML rendering in the API server.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Built-in fallback templates ──────────────────────────────────────────────

_CHATML = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "<|im_start|>assistant\n"
)

_LLAMA3 = (
    "{% for message in messages %}"
    "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
    "{{ message['content'] }}<|eot_id|>"
    "{% endfor %}"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)

_FALLBACKS: Dict[str, str] = {
    "chatml": _CHATML,
    "llama3": _LLAMA3,
}


class ChatTemplateRenderer:
    """Renders chat messages into a prompt string.

    Automatically detects the best template from the tokenizer, model type,
    or user override.
    """

    def __init__(self, tokenizer: Any, model_type: str = "", override: str = "") -> None:
        self._tokenizer = tokenizer
        self._template: Optional[str] = None
        self._use_tokenizer_apply = False

        # Priority: user override > tokenizer built-in > model-type fallback
        if override:
            if override in _FALLBACKS:
                self._template = _FALLBACKS[override]
                logger.info("Using chat template override: %s", override)
            else:
                # Treat as raw Jinja2 template
                self._template = override
                logger.info("Using custom Jinja2 chat template")
        elif hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
            self._use_tokenizer_apply = True
            logger.info("Using tokenizer's built-in chat_template")
        else:
            # Infer from model type
            mt = model_type.lower()
            if any(k in mt for k in ("qwen", "chatml")):
                self._template = _CHATML
            elif "llama" in mt:
                self._template = _LLAMA3
            else:
                self._template = _CHATML  # safe default
            logger.info("Using fallback chat template for model type '%s'", model_type)

    def render(self, messages: List[Dict[str, str]]) -> str:
        """Render a list of {role, content} dicts into a single prompt string."""
        if self._use_tokenizer_apply:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        if self._template is None:
            # Should not happen, but just in case
            return self._simple_render(messages)

        return self._jinja_render(messages)

    def _jinja_render(self, messages: List[Dict[str, str]]) -> str:
        """Render using Jinja2."""
        try:
            from jinja2 import Environment

            env = Environment()
            tmpl = env.from_string(self._template)
            return tmpl.render(messages=messages)
        except ImportError:
            logger.warning("jinja2 not installed, using simple renderer")
            return self._simple_render(messages)

    @staticmethod
    def _simple_render(messages: List[Dict[str, str]]) -> str:
        """Fallback renderer without Jinja2."""
        parts: list[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)
