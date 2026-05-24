---
name: evo-gambit-cli
description: Use the evo-gambit CLI to run evolutionary experiments and manage game strategies.
---

# Evo-Gambit CLI Skill

This skill provides comprehensive instructions for interacting with the `evo-gambit` CLI.

## Commands

### 1. List Available Games
List all games registered in the system.

```bash
evo-gambit list-games
```

> [!NOTE]
> Evolution for the `cheater` game is currently disabled. It is available for benchmarking and head-to-head matches only.

### 2. View Usage Statistics
Display real-time statistics for LLM requests, token consumption, and cache efficiency during the active session.

```bash
evo-gambit stats
```

### 3. Run Evolution Experiment
Start a new population-based genetic evolutionary run.

```bash
evo-gambit run [OPTIONS]
```

#### Options:
- `--game`, `-g` (TEXT): The game key (default: `tictactoe`).
- `--model`, `-m` (TEXT): The LiteLLM model identifier (default: `ollama/phi3`).
- `--pop-size`, `-p` (INTEGER): Population size (default: `10`).
- `--gens`, `-n` (INTEGER): Number of generations (default: `5`; defaults to `100,000` when `--max-tokens` is set and `--gens` is omitted).
- `--max-tokens` (INTEGER): **Token-budget termination limit.** The run will stop cleanly at the next generation boundary once total tokens consumed reaches this value. Useful for benchmarking under a fixed token budget. Compatible with `--gens`; the run terminates at whichever limit is reached first.
- `--seed-file` (TEXT): **Population Seeding.** Path to a strategy JSON file to include in the initial population. This allows the evolutionary algorithm to start with high-quality strategies (e.g., from a previous autoresearch run).
- `--concurrency`, `-c` (INTEGER): Max concurrent LLM requests (default: `5`).
- `--delay`, `-d` (FLOAT): Delay between requests in seconds (default: `0.0`).
- `--elo-k` (FLOAT): Elo K-factor (default: `32.0`).
- `--anchor-elo` (FLOAT): Initial Elo of the baseline Random strategy (default: `1200.0`).
- `--hof-size` (INTEGER): Max Hall of Fame size (default: `20`).
- `--save-dir` (TEXT): Directory to save evolved strategies (default: `evolved_strategies`).
- `--save-best` / `--no-save-best`: Save the best strategy as JSON (default: `True`).
- `--save-hof` / `--no-save-hof`: Save all strategies from the Hall of Fame (default: `False`).
- `--time-limit` (FLOAT): Execution time limit per move in seconds (default: `0.1`).
- `--log-file` (TEXT): Path to a detailed log file (defaults to `detailed_run.log` in the run directory).
- `--log-level` (TEXT): Log level for the detailed log file (`INFO` or `DEBUG`, default: `INFO`).

#### Example:
To run a small evolution run on Rock-Paper-Scissors using a specific model:
```bash
evo-gambit run --game rps --pop-size 4 --gens 2 --model groq/llama-3.3-70b-versatile
```

#### Example – Token Budget:
To benchmark evolution under a 10,000-token budget (runs indefinitely by iteration, stops when budget is exhausted):
```bash
evo-gambit run --game rps --pop-size 4 --max-tokens 10000 --model groq/llama-3.3-70b-versatile
```

### 4. Run Autoresearch Discovery Loop
Start a loop-based strategy discovery baseline using reflective memory and playoff tournaments.

```bash
evo-gambit autoresearch [OPTIONS]
```

#### Options:
- `--game`, `-g` (TEXT): The game key (default: `tictactoe`).
- `--model`, `-m` (TEXT): The LiteLLM model identifier (default: `openai/gpt-oss-120b`).
- `--iters`, `-i` (INTEGER): Number of search iterations (default: `10`; defaults to `100,000` when `--max-tokens` is set and `--iters` is omitted).
- `--max-tokens` (INTEGER): **Token-budget termination limit.** The run will stop cleanly at the next iteration boundary once total tokens consumed reaches this value. Useful for benchmarking under a fixed token budget. Compatible with `--iters`; the run terminates at whichever limit is reached first.
- `--concurrency`, `-c` (INTEGER): Max concurrent LLM requests (default: `5`).
- `--delay`, `-d` (FLOAT): Delay between requests in seconds (default: `2.0` to avoid rate limits).
- `--elo-k` (FLOAT): Elo K-factor (default: `32.0`).
- `--anchor-elo` (FLOAT): Initial Elo of the baseline Random strategy (default: `1200.0`).
- `--hof-size` (INTEGER): Max Hall of Fame size (default: `20`).
- `--save-dir` (TEXT): Directory to save evolved strategies (default: `evolved_strategies`).
- `--save-best` / `--no-save-best`: Save the best strategy as JSON (default: `True`).
- `--time-limit` (FLOAT): Execution time limit per move in seconds (default: `0.1`).
- `--log-file` (TEXT): Path to a detailed log file (defaults to `detailed_run.log` in the run directory).
- `--log-level` (TEXT): Log level for the detailed log file (`INFO` or `DEBUG`, default: `INFO`).

#### Example:
To run a baseline discovery loop on Tic-Tac-Toe:
```bash
evo-gambit autoresearch --game tictactoe --iters 5 --model groq/llama-3.3-70b-versatile --delay 2.0
```

#### Example – Token Budget:
To benchmark autoresearch under a 10,000-token budget:
```bash
evo-gambit autoresearch --game tictactoe --max-tokens 10000 --model groq/llama-3.3-70b-versatile --delay 2.0
```

### 5. Conduct Strategy Match
Load two saved strategy JSON files and play them against each other for a set number of rounds.

```bash
evo-gambit match --s1 path/to/strat1.json --s2 path/to/strat2.json [OPTIONS]
```

#### Options:
- `--s1` (TEXT): Path to strategy 1 JSON [required].
- `--s2` (TEXT): Path to strategy 2 JSON [required].
- `--game`, `-g` (TEXT): Game to play (default: `tictactoe`).
- `--rounds`, `-r` (INTEGER): Number of rounds (default: `10`).
- `--verbose`, `-v`: Show detailed score for each round.
- `--time-limit` (FLOAT): Execution time limit per move in seconds (default: `0.1`).

#### Example:
```bash
evo-gambit match --s1 evolved_strategies/rps/autoresearch_best.json --s2 evolved_strategies/rps/random.json --game rps --rounds 100
```

### 6. View Evolved Strategy
Inspect a saved strategy JSON file, displaying structured metadata (archetype, explanation, generation, age, Elo rating) and fully syntax-highlighted Python implementation code.

```bash
evo-gambit view STRATEGY_PATH
```

#### Arguments:
- `STRATEGY_PATH` (TEXT): The path to the strategy JSON file to view [required].

#### Example:
```bash
evo-gambit view evolved_strategies/rps/2026-05-22_16-00-00/best_strategy.json
```

---

## Token Budget Benchmarking

The `--max-tokens` flag is the recommended way to run **fair, apples-to-apples benchmarks** between the `run` (evolutionary) and `autoresearch` algorithms. Both algorithms share the same global `LLMUsageTracker` singleton, which counts all prompt and completion tokens consumed in the session.

Key behaviours:
- Termination is checked at **generation/iteration boundaries only** — the algorithm always finishes its current unit of work cleanly before stopping.
- The token budget is checked against `global_usage_tracker.total_tokens` (prompt + completion, including cache replays).
- **Tight Budget Warnings**: The CLI will print a yellow warning if a tight token budget (e.g. < 50,000) is detected, suggesting a reduction in `--pop-size` to allow for more evolutionary depth.
- A yellow warning is printed to the console when the run stops due to the token limit.
- When `--max-tokens` is set but `--gens`/`--iters` is not, the iteration cap is automatically set to `100,000` so the token limit is the effective stopping criterion.

### Typical Benchmarking Workflow:
```bash
# Run evolutionary algorithm with a 50,000-token budget
evo-gambit run --game tictactoe --max-tokens 50000 --model groq/llama-3.3-70b-versatile --pop-size 6

# Run autoresearch with the same budget and model
evo-gambit autoresearch --game tictactoe --max-tokens 50000 --model groq/llama-3.3-70b-versatile --delay 2.0
```

Then use `evo-gambit match` to compare the best strategies from both runs head-to-head.

---

## Troubleshooting

### Rate Limits
If you encounter `rate_limit_exceeded` errors from cloud providers (e.g., Groq, OpenAI), consider:
- Switching to a local model (e.g., `ollama/phi3`).
- Increasing the `--delay` / `-d` option (e.g., to `2.0` or `5.0`).
- Reducing the population size, generations, or iterations.
- Waiting for the rate limit to reset.

### Missing Dependencies
Ensure you have installed the package in editable mode within your virtual environment:
```bash
pip install -e .
```
