---
name: evo-gambit-cli
description: Use the evo-gambit CLI to run evolutionary experiments and manage game strategies.
---

# Evo-Gambit CLI Skill

This skill provides instructions for interacting with the `evo-gambit` CLI.

## Commands

```bash
evo-gambit list-games
```

> [!NOTE]
> Evolution for the `cheater` game is currently disabled. It is available for benchmarking and head-to-head matches only.

### 2. View Usage Statistics
Display real-time statistics for LLM requests, token consumption, and cache efficiency.

```bash
evo-gambit stats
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
- `--save-dir` (TEXT): Directory to save evolved strategies (default: `evolved_strategies`).
- `--save-best` / `--no-save-best`: Save the best strategy as JSON (default: True).
- `--save-hof` / `--no-save-hof`: Save all strategies from the Hall of Fame (default: False).

#### Example:
To run a small test on Rock-Paper-Scissors using a specific model:
```bash
evo-gambit run --game rps --pop-size 4 --gens 2 --model groq/openai/gpt-oss-120b
```

### 3. Conduct Strategy Match
Load two saved strategy JSON files and play them against each other for a set number of rounds.

```bash
evo-gambit match --s1 path/to/strat1.json --s2 path/to/strat2.json --game rps --rounds 10
```

#### Options:
- `--s1` (TEXT): Path to strategy 1 JSON [required].
- `--s2` (TEXT): Path to strategy 2 JSON [required].
- `--game`, `-g` (TEXT): Game to play (default: `tictactoe`).
- `--rounds`, `-r` (INTEGER): Number of rounds (default: 10).
- `--verbose`, `-v`: Show detailed score for each round.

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
