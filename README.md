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
3. Install dependencies and the package:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

## Usage

The project provides a CLI tool named `evo-gambit` to interact with the system.

### Listing Available Games
To see which games are currently supported:
```bash
evo-gambit list-games
```

### Running Evolution
To start an evolutionary experiment:
```bash
evo-gambit run --game <game_key> --model <model_identifier> --pop-size <size> --gens <number>
```

**Arguments:**
- `--game`, `-g`: The game to evolve strategies for (e.g., `rps`, `cheater`, `tictactoe`). Default: `tictactoe`.
- `--model`, `-m`: The LiteLLM model identifier (e.g., `ollama/phi3`, `gpt-4o`, `groq/llama3-8b-8192`). Default: `ollama/phi3`.
- `--pop-size`, `-p`: The size of the population. Default: `10`.
- `--gens`, `-n`: The number of generations to run. Default: `5`.
- `--concurrency`, `-c`: Maximum number of concurrent LLM requests. Use lower values if you hit rate limits. Default: `5`.
- `--delay`, `-d`: Delay between requests in seconds. Useful for staying under TPM/RPM limits. Default: `0.0`.
- `--time-limit`: Execution time limit per move in seconds. Enables "Anytime" strategy termination. Default: `0.1`.
- `--elo-k`: Elo K-factor for rating updates. Default: `32.0`.
- `--anchor-elo`: Initial Elo of the baseline Random strategy. Default: `1200.0`.
- `--hof-size`: Maximum size of the Hall of Fame. Default: `20`.

**Example:**
```bash
evo-gambit run --game rps --pop-size 20 --gens 10 --model ollama/llama3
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
