# Copyright (c) 2025-2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""OpenAI-compatible LLM provider implementation."""

from __future__ import annotations

import re
from typing import Any, ClassVar, Sequence
from urllib.parse import urlsplit

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from max_assistant import config
from max_assistant.clients.llm.base import LLMProvider, LLMResponseMetadata
from max_assistant.clients.llm.config_loader import LLMConfig, load_llm_config

# Fallback heuristic when a model does not declare `supports_temperature` in llm_config.yaml:
# OpenAI reasoning / GPT-5+ models (excluding explicit chat variants) reject custom temperature.
_NO_TEMPERATURE_MODEL_RE = re.compile(r"^(?:o\d|gpt-[5-9])", re.IGNORECASE)


class OpenAIProvider(LLMProvider):
    """Adapter encapsulating OpenAI / OpenAI-compatible construction, binding, and metadata."""

    name: ClassVar[str] = "openai"

    @classmethod
    def supports_temperature(cls, model_name: str | None) -> bool:
        """Heuristic fallback determining whether an OpenAI model accepts an explicit ``temperature``."""
        if not model_name:
            return True
        bare_name = model_name.strip().lower().rsplit("/", 1)[-1]
        if "chat" in bare_name:
            return True
        return _NO_TEMPERATURE_MODEL_RE.match(bare_name) is None

    def _model_supports_temperature(
        self,
        model_name: str | None,
        llm_config: LLMConfig | None = None,
    ) -> bool:
        if model_name:
            cfg = llm_config if llm_config is not None else load_llm_config()
            resolved = cfg.resolve_model_config(self.name, model_name)
            if resolved.supports_temperature is not None:
                return resolved.supports_temperature
        return self.supports_temperature(model_name)

    def create_chat_model(
        self,
        model_name_override: str | None = None,
        llm_config: LLMConfig | None = None,
    ) -> BaseChatModel:
        cfg = llm_config if llm_config is not None else load_llm_config()
        model = cfg.resolve_model_name(
            self.name,
            explicit_override=model_name_override,
            env_model_name=config.LLM_MODEL,
            provider_env_model_name=config.OPENAI_MODEL,
        )
        fields = {
            "OPENAI_BASE_URL": config.OPENAI_BASE_URL.strip(),
            "OPENAI_MODEL": model,
            "OPENAI_API_KEY": config.OPENAI_API_KEY.strip(),
        }
        missing = [name for name, value in fields.items() if not value]
        if missing:
            raise ValueError(f"Missing required configuration: {', '.join(missing)}")

        try:
            url = urlsplit(fields["OPENAI_BASE_URL"])
            valid_url = (
                url.scheme in ("http", "https")
                and bool(url.hostname)
                and url.port != 0
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            raise ValueError("Invalid OPENAI_BASE_URL; expected an HTTP(S) endpoint.")

        resolved = cfg.resolve_model_config(self.name, fields["OPENAI_MODEL"])
        supports_temp = (
            resolved.supports_temperature
            if resolved.supports_temperature is not None
            else self.supports_temperature(fields["OPENAI_MODEL"])
        )

        kwargs: dict[str, Any] = {
            "base_url": fields["OPENAI_BASE_URL"],
            "model": fields["OPENAI_MODEL"],
            "api_key": fields["OPENAI_API_KEY"],
            **resolved.provider_options,
        }
        if supports_temp:
            temp = resolved.temperature if resolved.temperature is not None else 0.0
            kwargs["temperature"] = temp
        if resolved.max_tokens is not None:
            kwargs["max_tokens"] = resolved.max_tokens
        if resolved.timeout is not None:
            kwargs["timeout"] = resolved.timeout

        try:
            return ChatOpenAI(**kwargs)
        except Exception:
            raise RuntimeError(
                "Failed to construct OpenAI-compatible client; check its configuration."
            ) from None

    def supports_model_instance(self, llm: Any) -> bool:
        return isinstance(llm, ChatOpenAI)

    def bind_generation_params(
        self,
        llm: BaseChatModel,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        provider_options: dict[str, Any] | None = None,
        llm_config: LLMConfig | None = None,
    ) -> Runnable:
        kwargs: dict[str, Any] = dict(provider_options or {})
        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None)
        if temperature is not None and self._model_supports_temperature(model_name, llm_config):
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            # langchain_openai translates `max_tokens` to `max_completion_tokens`
            # (Chat Completions) or `max_output_tokens` (Responses API).
            kwargs["max_tokens"] = max_tokens
        return llm.bind(**kwargs) if kwargs else llm

    def bind_tools(self, llm: BaseChatModel, tools: Sequence[Any]) -> Runnable:
        try:
            return llm.bind_tools(tools)
        except Exception:
            raise RuntimeError("OpenAI-compatible model tool binding failed.") from None

    def parse_response_metadata(self, response: Any) -> LLMResponseMetadata:
        base = super().parse_response_metadata(response)
        raw_meta = getattr(response, "response_metadata", None)
        metadata = raw_meta if isinstance(raw_meta, dict) else {}

        finish_reason = base.finish_reason
        truncated = base.truncated

        # OpenAI Responses API uses status='incomplete' + incomplete_details={'reason': ...}
        if finish_reason is None:
            status = metadata.get("status")
            incomplete = metadata.get("incomplete_details")
            if isinstance(incomplete, dict) and incomplete.get("reason"):
                finish_reason = str(incomplete["reason"])
            elif status == "completed":
                finish_reason = "stop"
            elif status is not None:
                finish_reason = str(status)

        if isinstance(finish_reason, str) and finish_reason.lower() in (
            "length",
            "max_output_tokens",
            "incomplete",
        ):
            truncated = True

        return LLMResponseMetadata(
            finish_reason=finish_reason,
            truncated=truncated,
            output_tokens=base.output_tokens,
        )
