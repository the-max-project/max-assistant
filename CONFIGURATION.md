# Max-Assistant Configuration Guide

This document provides comprehensive documentation for configuring the max-assistant service, including environment variables and LLM configuration options.

## Environment Variables

The max-assistant service uses environment variables for configuration. These can be set in `.env` files or directly in your system environment.

### Core Service Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `127.0.0.1` | Host address for the service |
| `PORT` | `9000` | Port number for the service |
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `LLM_PROVIDER` | `ollama` | LLM provider to use (`ollama` or `openai`) |

### Ollama Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL_NAME` | `llama3` | Name of the Ollama model to use |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Base URL for the Ollama service |

### OpenAI Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_BASE_URL` | `` | Base URL for the OpenAI-compatible API |
| `OPENAI_MODEL` | `` | Name of the OpenAI model to use |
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

## LLM Configuration

The max-assistant service supports switching between local Ollama-hosted LLMs and cloud OpenAI-compatible LLMs.

### Using Local Ollama LLM (Default)

When `LLM_PROVIDER=ollama`, the service uses:
- Model specified by `OLLAMA_MODEL_NAME`
- Service endpoint at `OLLAMA_BASE_URL`

### Using Cloud LLM

To use a cloud LLM, set:
- `LLM_PROVIDER=openai` 
- Configure `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY`

## YAML Configuration File

Starting from version 1.0, max-assistant supports external YAML configuration files to customize Ollama model parameters.

### Configuration File Location

Create a file named `ollama_config.yaml` in the root directory of the max-assistant service:
```
services/max-assistant/ollama_config.yaml
```

### Configuration Format

```yaml
# Default model name to use when OLLAMA_MODEL_NAME is not set
default_model: "gemma4:26B"

# Default settings applied to all models without specific configuration
default:
  temperature: 0.0
  timeout: 120.0
  keep_alive: "-1"
  thinking_level: "balanced"
  # Additional ChatOllama parameters can be specified in the 'options' section  
  options:
    num_ctx: 8192

# Model-specific configurations
models:
  llama3:
    temperature: 0.7
    timeout: 180.0
    thinking_level: "detailed"
    options:
      num_ctx: 16384
      numa: true
  mistral:
    temperature: 0.3
    thinking_level: "concise"
    options:
      num_ctx: 4096
      top_k: 50
```

### Behavior

1. The `OLLAMA_MODEL_NAME` environment variable takes highest priority and overrides any configuration
2. If no environment variable is set, the `default_model` value is used
3. Model-specific settings override defaults when a matching model name is found
4. All parameters in the `options` section are passed directly to the ChatOllama constructor
5. Any new ChatOllama parameter can be added to options without code changes

## Examples

### Local Ollama Configuration (Default)
```
LLM_PROVIDER=ollama
OLLAMA_MODEL_NAME=llama3:8b-instruct-q4_K_M
OLLAMA_BASE_URL=http://localhost:11434
```

### Cloud OpenAI Configuration
```
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4-turbo
OPENAI_API_KEY=sk-...your-api-key...
```