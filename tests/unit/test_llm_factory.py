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
    LLMConfig,
    LLMProvider,
    LLMResponseMetadata,
    ollama as ollama_module,
    openai as openai_module,
)


@pytest.fixture
def empty_llm_config():
    """Isolated empty LLMConfig so unit tests don't depend on repo llm_config.yaml."""
    return LLMConfig()


@pytest.fixture
def cloud_config(monkeypatch):
    monkeypatch.setattr(llm_factory.config, "LLM_MODEL", "")
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "hosted-model")
    monkeypatch.setattr(llm_factory.config, "OPENAI_API_KEY", "secret-key")


def test_ollama_delegates_resolved_config_and_overrides(monkeypatch):
    cfg = LLMConfig.model_validate(
        {
            "defaults": {"temperature": 0.0, "max_tokens": 4096, "timeout": 120.0},
            "providers": {
                "ollama": {
                    "default_model": "gemma4:26B",
                    "defaults": {
                        "reasoning": True,
                        "provider_options": {"num_ctx": 32768, "keep_alive": -1},
                    },
                    "models": {
                        "gemma4:12B": {
                            "timeout": 180.0,
                            "provider_options": {"num_ctx": 16384},
                        }
                    },
                }
            },
        }
    )
    constructor = MagicMock()
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", constructor)
    monkeypatch.setattr(llm_factory.config, "LLM_MODEL", "")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_MODEL_NAME", "")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_BASE_URL", "http://ollama:11434")

    # Falls back to providers.ollama.default_model when env is empty
    assert llm_factory.create_llm("ollama", llm_config=cfg) is constructor.return_value
    constructor.assert_called_once_with(
        model_name="gemma4:26B",
        base_url="http://ollama:11434",
        temperature=0.0,
        max_tokens=4096,
        timeout=120.0,
        reasoning=True,
        provider_options={"num_ctx": 32768, "keep_alive": -1},
    )

    # Explicit override selects model-specific settings + deep-merged provider_options
    llm_factory.create_llm("ollama", "  gemma4:12B  ", llm_config=cfg)
    constructor.assert_called_with(
        model_name="gemma4:12B",
        base_url="http://ollama:11434",
        temperature=0.0,
        max_tokens=4096,
        timeout=180.0,
        reasoning=True,
        provider_options={"num_ctx": 16384, "keep_alive": -1},
    )


def test_ollama_env_model_overrides_yaml_default(monkeypatch, empty_llm_config):
    constructor = MagicMock()
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", constructor)
    monkeypatch.setattr(llm_factory.config, "LLM_MODEL", "")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_MODEL_NAME", " local-model ")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_BASE_URL", "http://ollama:11434")

    llm_factory.create_llm("ollama", llm_config=empty_llm_config)
    constructor.assert_called_once_with(
        model_name="local-model",
        base_url="http://ollama:11434",
        temperature=0.0,
        max_tokens=4096,
        timeout=120.0,
        reasoning=True,
        provider_options={},
    )


@pytest.mark.parametrize(
    "override,expected", [(None, "hosted-model"), ("override", "override"), ("  override  ", "override")]
)
def test_cloud_construction(cloud_config, empty_llm_config, monkeypatch, override, expected):
    constructor = MagicMock()
    local = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", local)
    assert llm_factory.create_llm("openai", override, llm_config=empty_llm_config) is constructor.return_value
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model=expected, api_key="secret-key", temperature=0.0
    )
    local.assert_not_called()


def test_cloud_construction_uses_normalized_configuration(cloud_config, empty_llm_config, monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", "  https://example.test/v1  ")
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "  hosted-model  ")
    monkeypatch.setattr(llm_factory.config, "OPENAI_API_KEY", "  secret-key  ")
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    llm_factory.create_llm("openai", llm_config=empty_llm_config)
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model="hosted-model", api_key="secret-key", temperature=0.0
    )


def test_cloud_construction_applies_yaml_settings_and_provider_options(cloud_config, monkeypatch):
    cfg = LLMConfig.model_validate(
        {
            "defaults": {"temperature": 0.1, "max_tokens": 4096, "timeout": 120.0},
            "providers": {
                "openai": {
                    "default_model": "gpt-4o-mini",
                    "models": {
                        "custom-reasoning": {
                            "supports_temperature": False,
                            "timeout": 150.0,
                            "provider_options": {"reasoning_effort": "medium"},
                        }
                    },
                }
            },
        }
    )
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "")

    # Uses YAML default_model when OPENAI_MODEL is empty
    llm_factory.create_llm("openai", llm_config=cfg)
    constructor.assert_called_with(
        base_url="https://example.test/v1",
        model="gpt-4o-mini",
        api_key="secret-key",
        temperature=0.1,
        max_tokens=4096,
        timeout=120.0,
    )

    # Model-level YAML supports_temperature: false overrides even non-regex model names
    llm_factory.create_llm("openai", "custom-reasoning", llm_config=cfg)
    constructor.assert_called_with(
        base_url="https://example.test/v1",
        model="custom-reasoning",
        api_key="secret-key",
        max_tokens=4096,
        timeout=150.0,
        reasoning_effort="medium",
    )


@pytest.mark.parametrize("reasoning_model", ["gpt-5", "gpt-5-mini", "gpt-5.4", "o3-mini", "o4-mini", "openai/gpt-5"])
def test_cloud_construction_omits_temperature_for_reasoning_models(
    cloud_config, empty_llm_config, monkeypatch, reasoning_model
):
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    llm_factory.create_llm("openai", reasoning_model, llm_config=empty_llm_config)
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model=reasoning_model, api_key="secret-key"
    )


def test_cloud_construction_keeps_temperature_for_gpt5_chat(cloud_config, empty_llm_config, monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    llm_factory.create_llm("openai", "gpt-5-chat-latest", llm_config=empty_llm_config)
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model="gpt-5-chat-latest", api_key="secret-key", temperature=0.0
    )


def test_real_cloud_client_construction_does_not_connect(cloud_config, empty_llm_config, monkeypatch):
    import socket

    def forbid_connection(*args, **kwargs):
        raise AssertionError("Unexpected network connection")

    monkeypatch.setattr(socket.socket, "connect", forbid_connection)
    client = llm_factory.create_llm("openai", llm_config=empty_llm_config)
    assert client.model_name == "hosted-model"


@pytest.mark.parametrize("field", ["OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"])
@pytest.mark.parametrize("value", ["", "  "])
def test_missing_cloud_fields(cloud_config, empty_llm_config, monkeypatch, field, value):
    monkeypatch.setattr(llm_factory.config, field, value)
    constructor = MagicMock()
    monkeypatch.setattr(openai_module, "ChatOpenAI", constructor)
    with pytest.raises(ValueError, match=field):
        llm_factory.create_llm("openai", llm_config=empty_llm_config)
    constructor.assert_not_called()


def test_override_replaces_configured_model(cloud_config, empty_llm_config, monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "")
    monkeypatch.setattr(openai_module, "ChatOpenAI", MagicMock())
    llm_factory.create_llm("openai", "override", llm_config=empty_llm_config)
    with pytest.raises(ValueError, match="model_name_override"):
        llm_factory.create_llm("openai", " ", llm_config=empty_llm_config)


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_blank_model_override_is_rejected_for_both_providers(
    cloud_config, empty_llm_config, monkeypatch, provider
):
    ollama_constructor = MagicMock()
    openai_constructor = MagicMock()
    monkeypatch.setattr(ollama_module, "create_ollama_llm_instance", ollama_constructor)
    monkeypatch.setattr(openai_module, "ChatOpenAI", openai_constructor)
    with pytest.raises(ValueError, match="model_name_override"):
        llm_factory.create_llm(provider, "   ", llm_config=empty_llm_config)
    ollama_constructor.assert_not_called()
    openai_constructor.assert_not_called()


@pytest.mark.parametrize("url", ["not-a-url-secret", "https://user:secret@example.test:bad"])
def test_invalid_url_is_sanitized(cloud_config, empty_llm_config, monkeypatch, url):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", url)
    with pytest.raises(ValueError) as error:
        llm_factory.create_llm("openai", llm_config=empty_llm_config)
    assert url not in str(error.value)
    assert "secret" not in str(error.value)


def test_unsupported_provider_is_sanitized():
    with pytest.raises(ValueError) as error:
        llm_factory.create_llm("secret-provider")
    assert "Unsupported LLM_PROVIDER" in str(error.value)
    assert "expected one of" in str(error.value)
    assert "secret-provider" not in str(error.value)


def test_constructor_failure_hides_exception(cloud_config, empty_llm_config, monkeypatch):
    monkeypatch.setattr(openai_module, "ChatOpenAI", MagicMock(side_effect=ValueError("secret-key")))
    with pytest.raises(RuntimeError) as error:
        llm_factory.create_llm("openai", llm_config=empty_llm_config)
    assert "secret-key" not in "".join(traceback.format_exception(error.value))


def test_readiness_boundary(monkeypatch):
    async def check():
        llm = MagicMock()
        llm.keep_alive = "5m"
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
        preloader.assert_awaited_once_with(llm, ready_event=event, keep_alive="5m")

        # Numeric keep_alive values (including -1 and 0) are preserved as numbers, not stringified
        for numeric_keep_alive in (-1, 0):
            preloader.reset_mock()
            llm.keep_alive = numeric_keep_alive
            event.clear()
            task = llm_factory.start_readiness(llm, "ollama", event)
            await task
            preloader.assert_awaited_once_with(llm, ready_event=event, keep_alive=numeric_keep_alive)

        # None defaults to integer -1
        preloader.reset_mock()
        llm.keep_alive = None
        event.clear()
        task = llm_factory.start_readiness(llm, "ollama", event)
        await task
        preloader.assert_awaited_once_with(llm, ready_event=event, keep_alive=-1)

        with pytest.raises(ValueError):
            llm_factory.start_readiness(llm, "secret-provider", event)

    asyncio.run(check())


def test_create_ollama_llm_instance_normalizes_numeric_keep_alive():
    from max_assistant.clients.ollama_preloader import create_ollama_llm_instance

    llm_from_str = create_ollama_llm_instance(
        model_name="gemma4:e4b",
        provider_options={"keep_alive": "-1", "num_ctx": 8192},
    )
    assert llm_from_str.keep_alive == -1
    assert isinstance(llm_from_str.keep_alive, int)

    llm_from_zero = create_ollama_llm_instance(
        model_name="gemma4:e4b",
        provider_options={"keep_alive": "0"},
    )
    assert llm_from_zero.keep_alive == 0
    assert isinstance(llm_from_zero.keep_alive, int)

    llm_from_duration = create_ollama_llm_instance(
        model_name="gemma4:e4b",
        provider_options={"keep_alive": "5m"},
    )
    assert llm_from_duration.keep_alive == "5m"


def test_bind_generation_params_ollama_uses_options():
    llm = ChatOllama(model="llama3")
    bound = llm_factory.bind_generation_params(llm, temperature=0.0, max_tokens=2048)
    assert bound.kwargs == {"options": {"temperature": 0.0, "num_predict": 2048}}


def test_bind_generation_params_openai_standard_model(empty_llm_config):
    llm = ChatOpenAI(model="gpt-4o-mini", api_key="test-key", base_url="https://example.test/v1")
    bound = llm_factory.bind_generation_params(
        llm, temperature=0.0, max_tokens=2048, llm_config=empty_llm_config
    )
    assert "options" not in bound.kwargs
    assert bound.kwargs == {"temperature": 0.0, "max_tokens": 2048}


def test_bind_generation_params_openai_reasoning_model_skips_temperature(empty_llm_config):
    llm = ChatOpenAI(model="gpt-5", api_key="test-key", base_url="https://example.test/v1")
    bound = llm_factory.bind_generation_params(
        llm, temperature=0.0, max_tokens=2048, llm_config=empty_llm_config
    )
    assert "options" not in bound.kwargs
    assert "temperature" not in bound.kwargs
    assert bound.kwargs == {"max_tokens": 2048}


def test_bind_profile_uses_yaml_values_and_falls_back_cleanly():
    cfg = LLMConfig.model_validate(
        {
            "profiles": {
                "cypher_generation": {
                    "temperature": 0.0,
                    "max_tokens": 1536,
                    "timeout": 45.0,
                }
            },
            "providers": {
                "openai": {
                    "models": {
                        "custom-no-temp": {"supports_temperature": False},
                    }
                }
            },
        }
    )

    ollama_llm = ChatOllama(model="gemma4:26B")
    bound_ollama = llm_factory.bind_profile(ollama_llm, "cypher_generation", llm_config=cfg)
    assert bound_ollama.kwargs == {"options": {"temperature": 0.0, "num_predict": 1536}}

    openai_llm = ChatOpenAI(model="custom-no-temp", api_key="test-key", base_url="https://example.test/v1")
    bound_openai = llm_factory.bind_profile(openai_llm, "cypher_generation", llm_config=cfg)
    assert bound_openai.kwargs == {"max_tokens": 1536}

    assert llm_factory.get_profile_timeout("cypher_generation", default=90.0, llm_config=cfg) == 45.0
    assert llm_factory.get_profile_timeout("missing_profile", default=90.0, llm_config=cfg) == 90.0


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


def test_custom_third_provider_registration_works_with_unified_yaml():
    class FakeThirdModel:
        def __init__(self, model_name: str, resolved_timeout: float | None, provider_options: dict[str, Any]):
            self.model_name = model_name
            self.resolved_timeout = resolved_timeout
            self.provider_options = provider_options
            self.last_bind_kwargs: dict[str, Any] = {}

        def bind(self, **kwargs: Any):
            self.last_bind_kwargs = kwargs
            return self

    class CustomThirdProvider(LLMProvider):
        name: ClassVar[str] = "custom_third"

        def create_chat_model(self, model_name_override: str | None = None, llm_config: LLMConfig | None = None):
            cfg = llm_config or LLMConfig()
            model_name = cfg.resolve_model_name(
                self.name,
                explicit_override=model_name_override,
                fallback="third-default",
            )
            resolved = cfg.resolve_model_config(self.name, model_name)
            return FakeThirdModel(resolved.model, resolved.timeout, resolved.provider_options)

        def supports_model_instance(self, llm: Any) -> bool:
            return isinstance(llm, FakeThirdModel)

        def bind_generation_params(
            self, llm, *, temperature=None, max_tokens=None, provider_options=None, llm_config=None
        ):
            kwargs: dict[str, Any] = dict(provider_options or {})
            if temperature is not None:
                kwargs["temp"] = temperature
            if max_tokens is not None:
                kwargs["max_output_tokens"] = max_tokens
            return llm.bind(**kwargs)

    cfg = LLMConfig.model_validate(
        {
            "defaults": {"timeout": 120.0},
            "profiles": {
                "cypher_generation": {"temperature": 0.0, "max_tokens": 1024, "timeout": 60.0}
            },
            "providers": {
                "custom_third": {
                    "default_model": "third-v2",
                    "models": {
                        "third-v2": {
                            "timeout": 95.0,
                            "provider_options": {"thinking_budget": 512},
                        }
                    },
                }
            },
        }
    )

    llm_factory.register_provider(CustomThirdProvider())
    try:
        assert "custom_third" in llm_factory.get_supported_providers()
        model = llm_factory.create_llm("custom_third", llm_config=cfg)
        assert isinstance(model, FakeThirdModel)
        assert model.model_name == "third-v2"
        assert model.resolved_timeout == 95.0
        assert model.provider_options == {"thinking_budget": 512}

        event = asyncio.Event()
        assert llm_factory.start_readiness(model, None, event) is None
        assert event.is_set()

        bound = llm_factory.bind_profile(model, "cypher_generation", llm_config=cfg)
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
