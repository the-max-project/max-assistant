import asyncio
from typing import cast
from urllib.parse import urlsplit
import logging

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from max_assistant import config
from max_assistant.clients.ollama_preloader import create_ollama_llm_instance, preload_model_async

logger = logging.getLogger(__name__)


def create_llm(provider: str, model_name_override: str | None = None) -> BaseChatModel:
    supported_providers = ("ollama", "openai")
    if provider not in supported_providers:
        raise ValueError(f"Unsupported LLM_PROVIDER; expected one of {supported_providers}.")

    if model_name_override is not None:
        model_name_override = model_name_override.strip()
        if not model_name_override:
            raise ValueError("model_name_override must not be blank.")

    if provider == "ollama":
        return create_ollama_llm_instance(
            config.OLLAMA_MODEL_NAME if model_name_override is None else model_name_override,
            config.OLLAMA_BASE_URL,
            temperature=0,
        )

    model = config.OPENAI_MODEL.strip() if model_name_override is None else model_name_override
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
        valid_url = url.scheme in ("http", "https") and bool(url.hostname) and url.port != 0
    except ValueError:
        valid_url = False
    if not valid_url:
        raise ValueError("Invalid OPENAI_BASE_URL; expected an HTTP(S) endpoint.")

    try:
        return ChatOpenAI(
            base_url=fields["OPENAI_BASE_URL"],
            model=fields["OPENAI_MODEL"],
            api_key=fields["OPENAI_API_KEY"],
            #temperature=0,
        )
    except Exception:
        raise RuntimeError("Failed to construct OpenAI-compatible client; check its configuration.") from None


def start_readiness(
        llm: BaseChatModel, provider: str, ready_event: asyncio.Event
) -> asyncio.Task | None:
    supported_providers = ("ollama", "openai")
    if provider not in supported_providers:
        raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'; expected one of {supported_providers}.")

    if provider == "ollama":
        return asyncio.create_task(preload_model_async(cast(ChatOllama, llm), ready_event=ready_event))
    if provider == "openai":
        ready_event.set()
        return None


async def invoke_model(chain, inputs):
    try:
        return await chain.ainvoke(inputs)
    except Exception as e:
        body = getattr(e, "body", None)
        logger.error(f"OpenAI-compatible model invocation failed: {e} | body={body}")
        raise RuntimeError("OpenAI-compatible model invocation failed.") from e