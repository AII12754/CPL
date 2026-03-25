"""Thinking chain detection and visualization.

Detects ``<think>...</think>`` blocks in generated text (used by Qwen3 and
similar reasoning models) and provides utilities to:

1. Stream thinking vs. answer content separately.
2. Extract thinking blocks from completed text.
3. Provide callbacks for a dashboard or API to display the reasoning process.
"""

from __future__ import annotations

import enum
import logging
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class StreamPhase(str, enum.Enum):
    THINKING = "thinking"
    ANSWERING = "answering"


@dataclass
class ThinkingBlock:
    """A single ``<think>...</think>`` block extracted from output."""

    content: str
    start_pos: int  # character offset in the full text
    end_pos: int


@dataclass
class StreamState:
    """Mutable state for the streaming thinking-chain detector."""

    phase: StreamPhase = StreamPhase.ANSWERING
    buffer: str = ""
    thinking_blocks: List[ThinkingBlock] = field(default_factory=list)
    current_think_content: str = ""
    answer_content: str = ""
    total_chars: int = 0


class ThinkingChainDetector:
    """Streaming detector for ``<think>`` blocks.

    Feed tokens one at a time via :meth:`feed`.  The detector tracks whether
    the model is currently in a ``<think>`` block and invokes callbacks.
    """

    def __init__(
        self,
        on_phase_change: Optional[Callable[[StreamPhase], None]] = None,
        on_thinking_token: Optional[Callable[[str], None]] = None,
        on_answer_token: Optional[Callable[[str], None]] = None,
        on_thinking_complete: Optional[Callable[[ThinkingBlock], None]] = None,
    ) -> None:
        self._on_phase_change = on_phase_change
        self._on_thinking_token = on_thinking_token
        self._on_answer_token = on_answer_token
        self._on_thinking_complete = on_thinking_complete
        self._state = StreamState()

    @property
    def state(self) -> StreamState:
        return self._state

    def feed(self, token: str) -> dict:
        """Process one token and return its classification.

        Returns
        -------
        dict
            ``{"phase": "thinking"|"answering", "token": str, "visible": bool}``
        """
        s = self._state
        s.buffer += token
        s.total_chars += len(token)

        result = {"phase": s.phase.value, "token": token, "visible": True}

        if s.phase == StreamPhase.ANSWERING:
            # Check if <think> tag is starting
            if _THINK_OPEN in s.buffer:
                # Split: text before <think> is answer, rest goes to thinking
                idx = s.buffer.index(_THINK_OPEN)
                before = s.buffer[:idx]
                if before:
                    s.answer_content += before
                s.buffer = s.buffer[idx + len(_THINK_OPEN):]
                s.phase = StreamPhase.THINKING
                s.current_think_content = ""
                if self._on_phase_change:
                    self._on_phase_change(StreamPhase.THINKING)
                result["phase"] = "thinking"
                result["visible"] = False
            elif len(s.buffer) > len(_THINK_OPEN):
                # No tag detected, flush buffer as answer
                flush = s.buffer[: -len(_THINK_OPEN)]
                s.answer_content += flush
                s.buffer = s.buffer[-len(_THINK_OPEN):]
                if self._on_answer_token and flush:
                    self._on_answer_token(flush)
            else:
                # Buffer too short to decide, hold
                result["visible"] = False

        elif s.phase == StreamPhase.THINKING:
            # Check if </think> tag is closing
            if _THINK_CLOSE in s.buffer:
                idx = s.buffer.index(_THINK_CLOSE)
                think_text = s.buffer[:idx]
                s.current_think_content += think_text
                s.buffer = s.buffer[idx + len(_THINK_CLOSE):]

                block = ThinkingBlock(
                    content=s.current_think_content,
                    start_pos=s.total_chars - len(s.current_think_content) - len(_THINK_CLOSE),
                    end_pos=s.total_chars,
                )
                s.thinking_blocks.append(block)
                if self._on_thinking_complete:
                    self._on_thinking_complete(block)

                s.phase = StreamPhase.ANSWERING
                s.current_think_content = ""
                if self._on_phase_change:
                    self._on_phase_change(StreamPhase.ANSWERING)
                result["phase"] = "answering"
                result["visible"] = False

                # Flush remaining buffer as answer
                if s.buffer:
                    s.answer_content += s.buffer
                    if self._on_answer_token:
                        self._on_answer_token(s.buffer)
                    s.buffer = ""
            else:
                # Still inside think block
                if len(s.buffer) > len(_THINK_CLOSE):
                    think_flush = s.buffer[: -len(_THINK_CLOSE)]
                    s.current_think_content += think_flush
                    s.buffer = s.buffer[-len(_THINK_CLOSE):]
                    if self._on_thinking_token:
                        self._on_thinking_token(think_flush)
                result["visible"] = False

        return result

    def finalize(self) -> None:
        """Call after the stream ends to flush any remaining buffer."""
        s = self._state
        if s.buffer:
            if s.phase == StreamPhase.THINKING:
                s.current_think_content += s.buffer
                block = ThinkingBlock(
                    content=s.current_think_content,
                    start_pos=s.total_chars - len(s.current_think_content),
                    end_pos=s.total_chars,
                )
                s.thinking_blocks.append(block)
                if self._on_thinking_complete:
                    self._on_thinking_complete(block)
            else:
                s.answer_content += s.buffer
                if self._on_answer_token:
                    self._on_answer_token(s.buffer)
            s.buffer = ""

    def reset(self) -> None:
        self._state = StreamState()


# ── Utility functions ────────────────────────────────────────────────────────


def extract_thinking_blocks(text: str) -> List[ThinkingBlock]:
    """Extract all ``<think>...</think>`` blocks from completed text."""
    blocks: List[ThinkingBlock] = []
    for m in re.finditer(r"<think>(.*?)</think>", text, re.DOTALL):
        blocks.append(
            ThinkingBlock(
                content=m.group(1),
                start_pos=m.start(),
                end_pos=m.end(),
            )
        )
    return blocks


def strip_thinking(text: str) -> str:
    """Remove all ``<think>...</think>`` blocks from text."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
