---
trigger: always_on
---

- Enforce strict modularity: Prompts, core LLM logic, API clients, and business logic must be decoupled into separate modules.
- Require complete type hints (using the `typing` module or modern built-ins) for all function signatures, particularly those handling external LLM responses or Pydantic data validation.
- Ensure all network-bound LLM operations utilize asynchronous programming (`async`/`await`).
- Demand descriptive docstrings for any function that orchestrates multi-step agentic reasoning or tool calling.
- **Provider Instantiation**: Always use `LLMProviderFactory.create()` to ensure consistent configuration (concurrency, delays, etc.).
- **Prompt Management**: Externalize all prompts to Jinja2 templates in `src/evo_gambit/llm/prompts/`. Avoid inline f-strings for complex prompts.
- **Caching**: Utilize the built-in disk-based caching in `LiteLLM` provider during development to save costs and reduce latency.