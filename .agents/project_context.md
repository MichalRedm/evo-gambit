# Project Context - Evo-Gambit

## Current Goal
Setting up the repository skeleton, including abstraction layers for LLMs and games, CI/CD with ruff, and AI assistant configuration.

## Implementation Details
- **Architecture**: Modular Python library with abstraction layers for LLMs and Games.
- **Key Technologies**: Python, Pydantic, Ruff, OpenAI/Anthropic/Google LLMs, GitHub Actions.

## Repository Status
- [x] Initialized .gitignore and README.md.
- [x] Created requirements.txt and initialized .venv.
- [x] Initialized .agents/ directory structure.
- [x] Implement Game abstraction layer.
- [x] Implement 'Cheater' game rules and logic.
- [ ] Implement LLM abstraction layer.
- [ ] Setup GitHub CI workflow.
- [ ] Publish to GitHub.

## Critical Requirements
- Extensibility: Adding a new LLM or a new Game should follow the standards defined in `.agents/rules/game_implementation.md`.
- Semantic Evolution: Mutation and crossover must be handled by LLMs, not just random bit flips.
- API Safety: Ensure API keys are never committed.
