# Evo-Gambit 🧬♟️

[![CI](https://github.com/MichalRedm/evo-gambit/actions/workflows/ci.yml/badge.svg)](https://github.com/MichalRedm/evo-gambit/actions/workflows/ci.yml)

Evolving game strategies using LLM-driven evolutionary algorithms.

## Overview

Evo-Gambit is a research project focused on using Large Language Models (LLMs) to evolve winning strategies for various games. Unlike traditional evolutionary algorithms that rely on manual mutation/crossover logic, Evo-Gambit leverages the semantic understanding of LLMs to:
- Generate initial strategy candidates.
- Perform "intelligent" mutations based on strategy analysis.
- Execute crossover by combining successful traits from different strategies.

## Project Structure

The project is designed with modularity and extensibility in mind:

- `src/evo_gambit/`: Core project code.
  - `llm/`: Abstraction layer for different LLM providers (OpenAI, Anthropic, Google, etc.).
  - `game/`: Abstraction layer for implementing new game rules and environments.
  - `evolution/`: Evolutionary algorithm logic (initialization, selection, mutation, crossover).
- `tests/`: Unit and integration tests.
- `.github/workflows/`: CI/CD pipelines.
- `.agents/`: AI assistant configuration and rules.

## Getting Started

### Prerequisites

- Python 3.10+
- `.env` file with necessary API keys for LLM providers.

### Installation

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
2. Activate the virtual environment:
   - Windows: `.venv\Scripts\activate`
   - Unix/macOS: `source .venv/bin/activate`
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Development

### Code Standards

This project uses `ruff` for linting and formatting.

```bash
ruff check .
ruff format .
```

### CI/CD

GitHub Actions are configured to run `ruff` on every push and pull request.

## License

MIT
