---
trigger: always_on
---

- Enforce strict modularity: Prompts, core LLM logic, API clients, and business logic must be decoupled into separate modules.
- Require complete type hints (using the `typing` module or modern built-ins) for all function signatures, particularly those handling external LLM responses or Pydantic data validation.
- Ensure all network-bound LLM operations utilize asynchronous programming (`async`/`await`).
- Demand descriptive docstrings for any function that orchestrates multi-step agentic reasoning or tool calling.