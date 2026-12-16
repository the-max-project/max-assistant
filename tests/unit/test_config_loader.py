from pathlib import Path
import pytest
import yaml

from max_assistant.clients.llm.config_loader import (
    LLMConfig,
    load_llm_config,
)


def test_load_llm_config_returns_empty_when_no_default_file_found(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_CONFIG_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "max_assistant.clients.llm.config_loader._SERVICE_ROOT",
        tmp_path / "nonexistent-service-root",
    )
    cfg = load_llm_config()
    assert cfg == LLMConfig()


def test_load_llm_config_raises_when_explicit_path_missing(tmp_path, monkeypatch):
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError):
        load_llm_config(missing)

    monkeypatch.setenv("LLM_CONFIG_PATH", str(tmp_path))  # directory, not a file
    with pytest.raises(FileNotFoundError):
        load_llm_config()


def test_load_llm_config_from_env_override_and_deep_merges_options(tmp_path, monkeypatch):
    config_file = tmp_path / "llm_config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "defaults": {
                    "temperature": 0.1,
                    "max_tokens": 4096,
                    "timeout": 120.0,
                    "provider_options": {"shared": "base", "nested": {"a": 1, "b": 2}},
                },
                "profiles": {
                    "cypher_generation": {
                        "temperature": 0.0,
                        "max_tokens": 2048,
                        "timeout": 75.0,
                    }
                },
                "providers": {
                    "ollama": {
                        "default_model": "gemma4:26B",
                        "defaults": {
                            "reasoning": True,
                            "provider_options": {
                                "num_ctx": 32768,
                                "keep_alive": -1,
                                "nested": {"b": 20, "c": 30},
                            },
                        },
                        "models": {
                            "gemma4:12B": {
                                "timeout": 180.0,
                                "provider_options": {
                                    "num_ctx": 16384,
                                },
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_CONFIG_PATH", str(config_file))

    cfg = load_llm_config()
    resolved = cfg.resolve_model_config("ollama", "gemma4:12B")

    assert resolved.provider == "ollama"
    assert resolved.model == "gemma4:12B"
    assert resolved.temperature == 0.1
    assert resolved.max_tokens == 4096
    assert resolved.timeout == 180.0
    assert resolved.reasoning is True
    # Deep merge preserves keep_alive and nested keys from defaults/provider defaults
    assert resolved.provider_options == {
        "shared": "base",
        "num_ctx": 16384,
        "keep_alive": -1,
        "nested": {"a": 1, "b": 20, "c": 30},
    }

    profile = cfg.get_profile("cypher_generation")
    assert profile is not None
    assert profile.temperature == 0.0
    assert profile.max_tokens == 2048
    assert profile.timeout == 75.0


def test_resolve_model_name_precedence():
    cfg = LLMConfig.model_validate(
        {
            "providers": {
                "ollama": {"default_model": "gemma4:26B"},
                "openai": {"default_model": "gpt-4o-mini"},
            }
        }
    )

    assert (
        cfg.resolve_model_name(
            "ollama",
            explicit_override="  explicit-model  ",
            env_model_name="env-generic",
            provider_env_model_name="env-ollama",
            fallback="llama3",
        )
        == "explicit-model"
    )
    assert (
        cfg.resolve_model_name(
            "ollama",
            env_model_name="env-generic",
            provider_env_model_name="env-ollama",
            fallback="llama3",
        )
        == "env-generic"
    )
    assert (
        cfg.resolve_model_name(
            "ollama",
            provider_env_model_name="env-ollama",
            fallback="llama3",
        )
        == "env-ollama"
    )
    assert (
        cfg.resolve_model_name(
            "ollama",
            fallback="llama3",
        )
        == "gemma4:26B"
    )
    assert (
        cfg.resolve_model_name(
            "unconfigured_provider",
            fallback="fallback-model",
        )
        == "fallback-model"
    )


def test_load_llm_config_rejects_invalid_yaml_and_unknown_keys(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("invalid: yaml: content:", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse YAML"):
        load_llm_config(bad_yaml)

    unknown_key_yaml = tmp_path / "unknown.yaml"
    unknown_key_yaml.write_text(
        yaml.safe_dump({"providers": {"ollama": {"defaults": {"thinking_level": "balanced"}}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid LLM configuration"):
        load_llm_config(unknown_key_yaml)


def test_load_repo_llm_config_yaml_is_valid():
    repo_config = Path(__file__).resolve().parents[2] / "llm_config.yaml"
    cfg = load_llm_config(repo_config)
    assert cfg.get_provider_config("ollama").default_model == "gemma4:26B"
    assert cfg.get_profile("cypher_generation") is not None
    assert cfg.get_profile("playbook_synthesis") is not None
    gemma_12b = cfg.resolve_model_config("ollama", "gemma4:12B")
    assert gemma_12b.timeout == 180.0
    assert gemma_12b.provider_options["num_ctx"] == 16384
    assert gemma_12b.provider_options["keep_alive"] == -1
