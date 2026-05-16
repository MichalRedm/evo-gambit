---
name: evo-gambit-cli
description: Use the evo-gambit CLI to run evolutionary experiments and manage game strategies.
---

# Evo-Gambit CLI Skill

This skill provides instructions for interacting with the `evo-gambit` CLI.

## Commands

### 1. List Available Games
Use this command to discover which games are currently implemented and ready for evolution.

```bash
evo-gambit list-games
```

### 2. Run Evolution Experiment
Use this command to start a new evolutionary run.

```bash
evo-gambit run [OPTIONS]
```

#### Options:
- `--game`, `-g` (TEXT): The game key (default: `tictactoe`).
- `--model`, `-m` (TEXT): The LiteLLM model identifier (default: `ollama/phi3`).
- `--pop-size`, `-p` (INTEGER): Population size (default: 10).
- `--gens`, `-n` (INTEGER): Number of generations (default: 5).
- `--concurrency`, `-c` (INTEGER): Max concurrent LLM requests (default: 5).
- `--delay`, `-d` (FLOAT): Delay between requests in seconds (default: 0.0).
- `--elo-k` (FLOAT): Elo K-factor (default: 32.0).
- `--anchor-elo` (FLOAT): Initial Elo of the baseline Random strategy (default: 1200.0).
- `--hof-size` (INTEGER): Max Hall of Fame size (default: 20).
- `--m-pop` (INTEGER): Number of matches against current population per round (default: 4).
- `--m-hof` (INTEGER): Number of matches against Hall of Fame per round (default: 4).
- `--m-anchor` (INTEGER): Number of matches against Anchor (Random) per round (default: 2).
- `--time-limit` (FLOAT): Execution time limit per move in seconds (default: 0.1).

#### Example:
To run a small test on Rock-Paper-Scissors using a specific model:
```bash
evo-gambit run --game rps --pop-size 4 --gens 2 --model ollama/phi3
```

## Troubleshooting

### Rate Limits
If you encounter `rate_limit_exceeded` errors from cloud providers (e.g., Groq, OpenAI), consider:
- Switching to a local model (e.g., `ollama/phi3`).
- Reducing the `--pop-size` or `--gens`.
- Waiting for the rate limit to reset.

### Missing Dependencies
Ensure you have installed the package in editable mode:
```bash
pip install -e .
```
