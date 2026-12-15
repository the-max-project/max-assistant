import asyncio
import traceback
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import pytest

from max_assistant.clients import llm_factory
from max_assistant.clients.llm import (
    LLMProvider,
    LLMResponseMetadata,
    ollama as ollama_module,
    openai as openai_module,
)


@pytest.fixture
def cloud_config(monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "hosted-model")
    monkeypatch.setattr(llm_factory.config, "OPENAI_API_KEY", "secret-key")


def test_ollama_delegates_with_existing_parameters(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", constructor)
    monkeypatch.setattr(llm_factory.config, "OLLAMA_MODEL_NAME", "local-model")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_BASE_URL", "http://ollama:11434")
    assert llm_factory.create_llm("ollama") is constructor.return_value
    constructor.assert_called_once_with("local-model", "http://ollama:11434", temperature=0)
    llm_factory.create_llm("ollama", "  override  ")
    constructor.assert_called_with("override", "http://ollama:11434", temperature=0)


def test_ollama_configuration_is_not_normalized(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", constructor)
    monkeypatch.setattr(llm_factory.config, "OLLAMA_MODEL_NAME", " local-model ")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_BASE_URL", " http://ollama:11434 ")
    llm_factory.create_llm("ollama")
    constructor.assert_called_once_with(" local-model ", " http://ollama:11434 ", temperature=0)


@pytest.mark.parametrize(
    "override,expected", [(None, "hosted-model"), ("override", "override"), ("  override  ", "override")]
)
def test_cloud_construction(cloud_config, monkeypatch, override, expected):
    constructor = MagicMock()
    local = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", local)
    assert llm_factory.create_llm("openai", override) is constructor.return_value
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model=expected, api_key="secret-key", temperature=0
    )
    local.assert_not_called()


def test_cloud_construction_uses_normalized_configuration(cloud_config, monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", "  https://example.test/v1  ")
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "  hosted-model  ")
    monkeypatch.setattr(llm_factory.config, "OPENAI_API_KEY", "  secret-key  ")
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    llm_factory.create_llm("openai")
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model="hosted-model", api_key="secret-key", temperature=0
    )


@pytest.mark.parametrize("reasoning_model", ["gpt-5", "gpt-5-mini", "gpt-5.4", "o3-mini", "o4-mini", "openai/gpt-5"])
def test_cloud_construction_omits_temperature_for_reasoning_models(cloud_config, monkeypatch, reasoning_model):
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    llm_factory.create_llm("openai", reasoning_model)
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model=reasoning_model, api_key="secret-key"
    )


def test_cloud_construction_keeps_temperature_for_gpt5_chat(cloud_config, monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    llm_factory.create_llm("openai", "gpt-5-chat-latest")
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model="gpt-5-chat-latest", api_key="secret-key", temperature=0
    )


def test_real_cloud_client_construction_does_not_connect(cloud_config, monkeypatch):
    import socket

    def forbid_connection(*args, **kwargs):
        raise AssertionError("Unexpected network connection")

    monkeypatch.setattr(socket.socket, "connect", forbid_connection)
    client = llm_factory.create_llm("openai")
    assert client.model_name == "hosted-model"


@pytest.mark.parametrize("field", ["OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"])
@pytest.mark.parametrize("value", ["", "  "])
def test_missing_cloud_fields(cloud_config, monkeypatch, field, value):
    monkeypatch.setattr(llm_factory.config, field, value)
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    with pytest.raises(ValueError, match=field):
        llm_factory.create_llm("openai")
    constructor.assert_not_called()


def test_override_replaces_configured_model(cloud_config, monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "")
    monkeypatch.setattr(openai_module, "ChatOpenAI", MagicMock())
    llm_factory.create_llm("openai", "override")
    with pytest.raises(ValueError, match="model_name_override"):
        llm_factory.create_llm("openai", " ")


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_blank_model_override_is_rejected_for_both_providers(cloud_config, monkeypatch, provider):
    ollama_constructor = MagicMock()
    openai_constructor = MagicMock()
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", ollama_constructor)
    monkeypatch.setattr(openai_module, "ChatOpenAI", openai_constructor)
    with pytest.raises(ValueError, match="model_name_override"):
        llm_factory.create_llm(provider, "   ")
    ollama_constructor.assert_not_called()
    openai_constructor.assert_not_called()


@pytest.mark.parametrize("url", ["not-a-url-secret", "https://user:secret@example.test:bad"])
def test_invalid_url_is_sanitized(cloud_config, monkeypatch, url):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", url)
    with pytest.raises(ValueError) as error:
        llm_factory.create_llm("openai")
    assert url not in str(error.value)
    assert "secret" not in str(error.value)


def test_unsupported_provider_is_sanitized():
    with pytest.raises(ValueError) as error:
        llm_factory.create_llm("secret-provider")
    assert "Unsupported LLM_PROVIDER" in str(error.value)
    assert "expected one of" in str(error.value)
    assert "secret-provider" not in str(error.value)


def test_constructor_failure_hides_exception(cloud_config, monkeypatch):
    monkeypatch.setattr(openai_module, "ChatOpenAI", MagicMock(side_effect=ValueError("secret-key")))
    with pytest.raises(RuntimeError) as error:
        llm_factory.create_llm("openai")
    assert "secret-key" not in "".join(traceback.format_exception(error.value))


def test_readiness_boundary(monkeypatch):
    async def check():
        llm = MagicMock()
        preloader = AsyncMock()
        monkeypatch.setattr(ollama_module, "preload_model_async", preloader)
        event = asyncio.Event()
        assert llm_factory.start_readiness(llm, "openai", event) is None
        assert event.is_set()
        preloader.assert_not_called()
        event.clear()
        task = llm_factory.start_readiness(llm, "ollama", event)
        assert isinstance(task, asyncio.Task)
        assert not event.is_set()
        await task
        preloader.assert_awaited_once_with(llm, ready_event=event)
        with pytest.raises(ValueError):
            llm_factory.start_readiness(llm, "secret-provider", event)

    asyncio.run(check())


def test_bind_generation_params_ollama_uses_options():
    llm = ChatOllama(model="llama3")
    bound = llm_factory.bind_generation_params(llm, temperature=0.0, max_tokens=2048)
    assert bound.kwargs == {"options": {"temperature": 0.0, "num_predict": 2048}}


def test_bind_generation_params_openai_standard_model():
    llm = ChatOpenAI(model="gpt-4o-mini", api_key="test-key", base_url="https://example.test/v1")
    bound = llm_factory.bind_generation_params(llm, temperature=0.0, max_tokens=2048)
    assert "options" not in bound.kwargs
    assert bound.kwargs == {"temperature": 0.0, "max_tokens": 2048}


def test_bind_generation_params_openai_reasoning_model_skips_temperature():
    llm = ChatOpenAI(model="gpt-5", api_key="test-key", base_url="https://example.test/v1")
    bound = llm_factory.bind_generation_params(llm, temperature=0.0, max_tokens=2048)
    assert "options" not in bound.kwargs
    assert "temperature" not in bound.kwargs
    assert bound.kwargs == {"max_tokens": 2048}


def test_bind_tools_sanitizes_openai_errors():
    llm = ChatOpenAI(model="gpt-4o-mini", api_key="test-key", base_url="https://example.test/v1")
    with pytest.raises(RuntimeError, match="OpenAI-compatible model tool binding failed"):
        llm_factory.bind_tools(llm, [object()])


def test_extract_response_text_handles_openai_responses_blocks_and_ollama_thinking():
    responses_msg = AIMessage(
        content=[
            {"type": "reasoning", "summary": [], "encrypted_content": "abc"},
            {"type": "text", "text": "```cypher\nMATCH (n) RETURN n\n```"},
        ]
    )
    assert llm_factory.extract_response_text(responses_msg, strip_thinking=True) == (
        "```cypher\nMATCH (n) RETURN n\n```"
    )

    ollama_llm = ChatOllama(model="llama3")
    ollama_thinking_only = AIMessage(content="", additional_kwargs={"thinking": "MATCH (n) RETURN n"})
    assert (
        llm_factory.extract_response_text(ollama_thinking_only, llm=ollama_llm, strip_thinking=True)
        == "MATCH (n) RETURN n"
    )

    inline_think_msg = AIMessage(content="<think>internal</think>\nMATCH (n) RETURN n")
    assert (
        llm_factory.extract_response_text(inline_think_msg, llm=ollama_llm, strip_thinking=True)
        == "MATCH (n) RETURN n"
    )


def test_get_response_metadata_normalizes_across_providers():
    ollama_llm = ChatOllama(model="llama3")
    ollama_msg = AIMessage(
        content="partial",
        response_metadata={"done_reason": "length", "eval_count": 2048},
    )
    assert llm_factory.get_response_metadata(ollama_msg, llm=ollama_llm) == LLMResponseMetadata(
        finish_reason="length",
        truncated=True,
        output_tokens=2048,
    )

    openai_llm = ChatOpenAI(model="gpt-5", api_key="test-key", base_url="https://example.test/v1")
    responses_incomplete = AIMessage(
        content="partial",
        response_metadata={
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
        },
        usage_metadata={"input_tokens": 10, "output_tokens": 2048, "total_tokens": 2058},
    )
    assert llm_factory.get_response_metadata(responses_incomplete, llm=openai_llm) == LLMResponseMetadata(
        finish_reason="max_output_tokens",
        truncated=True,
        output_tokens=2048,
    )


def test_custom_third_provider_registration_works_end_to_end():
    class FakeThirdModel:
        def __init__(self, model_name: str):
            self.model_name = model_name
            self.last_bind_kwargs: dict[str, Any] = {}

        def bind(self, **kwargs: Any):
            self.last_bind_kwargs = kwargs
            return self

    class CustomThirdProvider(LLMProvider):
        name: ClassVar[str] = "custom_third"

        def create_chat_model(self, model_name_override: str | None = None):
            return FakeThirdModel(model_name_override or "third-default")

        def supports_model_instance(self, llm: Any) -> bool:
            return isinstance(llm, FakeThirdModel)

        def bind_generation_params(self, llm, *, temperature=None, max_tokens=None):
            kwargs: dict[str, Any] = {}
            if temperature is not None:
                kwargs["temp"] = temperature
            if max_tokens is not None:
                kwargs["max_output_tokens"] = max_tokens
            return llm.bind(**kwargs)

    llm_factory.register_provider(CustomThirdProvider())
    try:
        assert "custom_third" in llm_factory.get_supported_providers()
        model = llm_factory.create_llm("custom_third", "third-v2")
        assert isinstance(model, FakeThirdModel)
        assert model.model_name == "third-v2"

        event = asyncio.Event()
        assert llm_factory.start_readiness(model, None, event) is None
        assert event.is_set()

        bound = llm_factory.bind_generation_params(model, temperature=0.0, max_tokens=1024)
        assert bound is model
        assert model.last_bind_kwargs == {"temp": 0.0, "max_output_tokens": 1024}

        msg = AIMessage(
            content="done",
            response_metadata={"stop_reason": "max_tokens"},
            usage_metadata={"input_tokens": 5, "output_tokens": 1024, "total_tokens": 1029},
        )
        assert llm_factory.get_response_metadata(msg, llm=model) == LLMResponseMetadata(
            finish_reason="max_tokens",
            truncated=True,
            output_tokens=1024,
        )
    finally:
        llm_factory.unregister_provider("custom_third")
