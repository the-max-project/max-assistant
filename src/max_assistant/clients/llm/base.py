# Copyright (c) 2025-2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Provider-agnostic LLM contract, normalized response helpers, and default adapter.

Every concrete LLM provider (Ollama, OpenAI, or future providers such as Anthropic,
Gemini, etc.) subclasses :class:`LLMProvider` and translates standard intent
(model creation, readiness warm-up, generation parameter binding, tool binding,
text extraction, and response metadata normalization) into its own SDK semantics.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import re
from typing import Any, ClassVar, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TRUNCATED_FINISH_REASONS = frozenset({
    "length",
    "max_tokens",
    "max_output_tokens",
    "incomplete",
})


@dataclass(frozen=True)
class LLMResponseMetadata:
    """Provider-agnostic execution metadata extracted from an LLM response."""

    finish_reason: str | None = None
    truncated: bool = False
    output_tokens: int | None = None


def extract_message_text(response: Any, *, strip_thinking: bool = False) -> str:
    """
    Extracts plain text from a LangChain message or raw response across string
    and multimodal/reasoning content-block formats.
    """
    text: str
    if isinstance(response, str):
        text = response
    elif hasattr(response, "text") and isinstance(response.text, str):
        text = str(response.text)
    else:
        content = getattr(response, "content", None)
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            text = "".join(parts)
        else:
            text = str(content)

    if strip_thinking and text:
        text = _THINK_TAG_RE.sub("", text).strip()

    return text


class LLMProvider(ABC):
    """
    Strategy interface encapsulating all provider-specific LLM behavior.

    To add a new LLM provider:
    1. Subclass :class:`LLMProvider` in a new module under ``max_assistant.clients.llm``.
    2. Implement :meth:`create_chat_model` (and override optional hooks where the SDK differs).
    3. Register an instance in :mod:`max_assistant.clients.llm_factory`.
    """

    name: ClassVar[str]

    @abstractmethod
    def create_chat_model(
        self,
        model_name_override: str | None = None,
        llm_config: Any | None = None,
    ) -> BaseChatModel:
        """Validate provider configuration and construct a LangChain ``BaseChatModel``."""

    def supports_model_instance(self, llm: Any) -> bool:
        """Return ``True`` if this provider owns the given ``BaseChatModel`` instance."""
        return False

    def start_readiness(
        self, llm: BaseChatModel, ready_event: asyncio.Event
    ) -> asyncio.Task | None:
        """
        Optionally start an asynchronous warm-up task and signal ``ready_event``
        when the model is ready. Hosted/cloud providers are immediately ready by default.
        """
        ready_event.set()
        return None

    def bind_generation_params(
        self,
        llm: BaseChatModel,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        provider_options: dict[str, Any] | None = None,
        llm_config: Any | None = None,
    ) -> Runnable:
        """
        Bind provider-agnostic generation parameters onto ``llm``.

        Providers with non-standard SDK parameter names (e.g. Ollama's
        ``options={"num_predict": ...}``) or model-specific restrictions override
        this method so callers never construct provider-specific kwargs.
        """
        kwargs: dict[str, Any] = dict(provider_options or {})
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return llm.bind(**kwargs) if kwargs else llm

    def bind_tools(self, llm: BaseChatModel, tools: Sequence[Any]) -> Runnable:
        """Bind tools to the chat model with provider-appropriate error handling."""
        return llm.bind_tools(tools)

    def extract_text(self, response: Any, *, strip_thinking: bool = False) -> str:
        """Extract plain text from a provider response."""
        return extract_message_text(response, strip_thinking=strip_thinking)

    def parse_response_metadata(self, response: Any) -> LLMResponseMetadata:
        """Normalize finish reason, truncation state, and output token counts."""
        raw_meta = getattr(response, "response_metadata", None)
        metadata = raw_meta if isinstance(raw_meta, dict) else {}
        raw_additional = getattr(response, "additional_kwargs", None)
        additional = raw_additional if isinstance(raw_additional, dict) else {}

        finish_reason = (
            metadata.get("finish_reason")
            or metadata.get("stop_reason")
            or additional.get("finish_reason")
        )
        normalized_reason = str(finish_reason).lower() if finish_reason is not None else None

        output_tokens: int | None = None
        usage_meta = getattr(response, "usage_metadata", None)
        if isinstance(usage_meta, dict) and isinstance(usage_meta.get("output_tokens"), int):
            output_tokens = usage_meta["output_tokens"]
        else:
            token_usage = metadata.get("token_usage")
            if isinstance(token_usage, dict):
                tokens = token_usage.get("completion_tokens") or token_usage.get("output_tokens")
                if isinstance(tokens, int):
                    output_tokens = tokens

        return LLMResponseMetadata(
            finish_reason=finish_reason,
            truncated=normalized_reason in _TRUNCATED_FINISH_REASONS,
            output_tokens=output_tokens,
        )

    async def invoke_chain(self, chain: Runnable, inputs: Any) -> Any:
        """Invoke a Runnable chain with consistent error logging and wrapping."""
        try:
            return await chain.ainvoke(inputs)
        except Exception as e:
            body = getattr(e, "body", None)
            logger.error(
                f"LLM provider '{self.name}' invocation failed: {e} | body={body}"
            )
            raise RuntimeError(f"LLM provider '{self.name}' invocation failed.") from e


class DefaultLLMProvider(LLMProvider):
    """
    Fallback adapter used for unregistered or mock ``BaseChatModel`` instances
    (for example in unit tests passing a ``MagicMock`` directly to a consumer).
    """

    name: ClassVar[str] = "default"

    def create_chat_model(
        self,
        model_name_override: str | None = None,
        llm_config: Any | None = None,
    ) -> BaseChatModel:
        raise NotImplementedError("DefaultLLMProvider cannot construct a chat model directly.")
