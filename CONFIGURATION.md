# Max-Assistant Configuration Guide

This document describes how to configure the `max-assistant` service using environment variables (for secrets and deployment topology) and `llm_config.yaml` (for provider-agnostic defaults, task profiles, and per-model tuning).

## Environment Variables

Secrets and runtime endpoints are configured via environment variables (in `.env` files or your container runtime). Never place API keys in YAML.

### Core Service Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `127.0.0.1` | Host address for the service |
| `PORT` | `9000` | Port number for the service |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `LLM_PROVIDER` | `ollama` | Active LLM supplier (`ollama`, `openai`, or any registered provider) |
| `LLM_MODEL` | `` | Optional provider-agnostic model override (highest env precedence) |
| `LLM_CONFIG_PATH` | `` | Optional explicit path to `llm_config.yaml` |

### Ollama Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL_NAME` | `` | Optional Ollama model override (falls back to `providers.ollama.default_model` in `llm_config.yaml`, then `llama3`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Base URL for the Ollama service |

### OpenAI Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_BASE_URL` | `` | Base URL for the OpenAI-compatible API |
| `OPENAI_MODEL` | `` | Optional OpenAI model override (falls back to `providers.openai.default_model` in `llm_config.yaml`) |
| `OPENAI_API_KEY` | `` | API key for the OpenAI service |

### Database Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j database URI |
| `NEO4J_USERNAME` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | `password` | Neo4j password |

### Audio and Speech Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `STT_WEBSOCKET_URL` | `ws://stt/ws` | STT WebSocket URL |
| `TTS_VOICE` | `en_US-hfc_female-medium` | TTS voice to use |

### Integration Credentials

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_SENDER_EMAIL` | `` | Google sender email |
| `GOOGLE_CLIENT_ID` | `` | Google OAuth client ID |
| `GOOGLE_CLIENT_SECRET` | `` | Google OAuth client secret |

## Unified LLM YAML Configuration (`llm_config.yaml`)

Model capabilities, defaults, and task-level generation profiles live in a single Pydantic-validated file:

```
services/max-assistant/llm_config.yaml
```

Path resolution order:
1. Explicit path argument (if passed programmatically)
2. `LLM_CONFIG_PATH` environment variable
3. `./llm_config.yaml` (current working directory, including `/app/llm_config.yaml` in Docker)
4. Service root `services/max-assistant/llm_config.yaml`

### Schema Overview

```yaml
defaults:
  temperature: 0.0
  max_tokens: 4096
  timeout: 120.0

profiles:
  cypher_generation:
    temperature: 0.0
    max_tokens: 2048
    timeout: 90.0
  playbook_synthesis:
    temperature: 0.2
    max_tokens: 4096

providers:
  ollama:
    default_model: "gemma4:26B"
    defaults:
      reasoning: true
      provider_options:
        num_ctx: 32768
        keep_alive: -1
    models:
      gemma4:12B:
        timeout: 180.0
        reasoning: true
        provider_options:
          num_ctx: 16384
      llama3.1:8b-instruct:
        reasoning: false

  openai:
    default_model: "gpt-4o-mini"
    models:
      gpt-5:
        supports_temperature: false
      o4-mini:
        supports_temperature: false
```

### Precedence Rules

- **Model name selection:** explicit override argument → `LLM_MODEL` → provider env (`OLLAMA_MODEL_NAME` / `OPENAI_MODEL`) → `providers.<name>.default_model` → provider fallback.
- **Model parameters:** `providers.<name>.models.<model>` → `providers.<name>.defaults` → global `defaults` (`provider_options` are deep-merged).
- **Task profiles:** Named entries under `profiles:` (e.g., `cypher_generation`, `playbook_synthesis`) are applied at call sites via `bind_profile(...)` and `get_profile_timeout(...)` and automatically translated by the active `LLMProvider`.
- **Validation:** Unknown top-level or model keys fail fast with a `ValueError`; SDK-specific knobs belong inside `provider_options`.
