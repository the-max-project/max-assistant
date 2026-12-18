# max-assistant

The core "brain" for the assistant using LangGraph.

## Unified LLM Configuration (`llm_config.yaml`)

Max-Assistant uses a single, Pydantic-validated `llm_config.yaml` file at the root of this service (`services/max-assistant/llm_config.yaml`) to configure defaults, task profiles, and per-model settings across all LLM suppliers (Ollama, OpenAI, and future providers).

Secrets (such as `OPENAI_API_KEY`) and deployment endpoints (such as `OLLAMA_BASE_URL` and `OPENAI_BASE_URL`) remain in environment variables—never in YAML.

### Configuration Format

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
        provider_options:
          num_ctx: 16384

  openai:
    default_model: "gpt-4o-mini"
    models:
      gpt-5:
        supports_temperature: false
```

### Key Behavior

1. **Model selection precedence:** explicit override → `LLM_MODEL` → provider env (`OLLAMA_MODEL_NAME` / `OPENAI_MODEL`) → `providers.<name>.default_model`.
2. **Parameter merge precedence:** `providers.<name>.models.<model>` → `providers.<name>.defaults` → global `defaults` (with deep merging of `provider_options`).
3. **Named task profiles:** `profiles:` lets tasks like `cypher_generation` and `playbook_synthesis` be tuned in YAML without changing code, and each `LLMProvider` translates them to its own SDK parameters.
4. **Custom file path:** Set `LLM_CONFIG_PATH` to point to an alternate YAML file (e.g., in tests or custom deployments).

See [CONFIGURATION.md](./CONFIGURATION.md) for the full list of environment variables and options.
