# Evo-Gambit Benchmarking Report: Tic-Tac-Toe 9x9 (Gomoku)

## 1. Executive Summary
This report analyzes the performance of two strategy discovery algorithms—**Autoresearch** and **Evolutionary**—on a 9x9 Tic-Tac-Toe (5-in-a-row) game. Both algorithms were run with a 150,000 token budget, 1s move time limit, and a 15s API delay using the `cerebras/gpt-oss-120b` model. 

Autoresearch demonstrated superior performance within the given token budget, achieving an Elo of **1548** compared to the baseline **1200**. The Evolutionary algorithm was slower to progress, primarily due to the overhead of initializing and evaluating an entire population, reaching only the first generation before the budget was exhausted.

## 2. Methodology
- **Game**: Tic-Tac-Toe 9x9 (Gomoku rules: 5-in-a-row to win).
- **Model**: `cerebras/gpt-oss-120b` (LiteLLM).
- **Budget**: 150,000 tokens (prompt + completion).
- **Parameters**: 1.0s execution time limit per move, 15.0s delay between API requests.
- **Metrics**: Elo rating (relative to Random anchor at 1200), validation success rate, strategy complexity.

## 3. Algorithm Analysis: Autoresearch
Autoresearch uses a sequential discovery loop with a reflective `ResearchJournal`.

### 3.1 LLM Error Patterns
The LLM encountered several systematic errors:
1.  **Security Violations (High Frequency)**: Frequent attempts to `import time` to manage execution limits, despite explicit prohibitions in the prompt.
2.  **Static Type Mismatches (High Frequency)**: Conflicting use of `TicTacToeObservation` (Pydantic model) and `dict`. The LLM often tried to pass the observation model to functions expecting a dictionary, or vice-versa.
3.  **Variable Redefinition (Medium Frequency)**: Redefining variables like `best_val` within the same scope, causing `mypy` failures.
4.  **Literal Newline Injection (Low Frequency)**: Occasional return of code with escaped `\n` characters instead of actual line breaks, leading to syntax errors.

### 3.2 Strategy Complexity & Evolution
Autoresearch showed a clear progression:
- **Iteration 1**: Simple heuristics (Central Line Aggression).
- **Iteration 2**: Integration of `memory` caching for board lines and alpha-beta pruning.
- **Iteration 4-5**: Advanced fork-based heuristics (Corner/Central forks) combined with adaptive-depth minimax.
- **Outcome**: The top strategy (`Corner Fork Threat`) successfully optimized its evaluation function by pre-computing lines, allowing it to search effectively within the 1s limit.

## 4. Algorithm Analysis: Evolutionary
The Evolutionary algorithm uses a population-based approach with macro/micro mutations and concept-synthesis crossover.

### 4.1 LLM Error Patterns
Similar to Autoresearch, with a higher incidence of **Syntax Errors** during initialization, possibly due to the model struggling with large batch generation of diverse archetypes.

### 4.2 Operator Usage
- **Micro-Mutation**: Successfully fine-tuned strategies by adjusting heuristic weights.
- **Macro-Mutation**: Triggered for low-performing or stagnant candidates, leading to architectural changes.
- **Crossover (Concept Synthesis)**: Successfully merged ideas (e.g., merging "Immediate Win Blocker" with "Double Threat Fork").

### 4.3 Population Dynamics
The initial population (size 6) consumed ~93,000 tokens for initialization and evaluation. This left only ~57,000 tokens for evolution, which allowed for only one generation of offspring. This "heavy" startup cost makes the Evolutionary algorithm less efficient for very tight token budgets compared to the "lean" Autoresearch loop.

## 5. Comparative Performance (Head-to-Head)
A match between the best Autoresearch candidate and the best Evolutionary candidate resulted in a **100% win rate for Autoresearch** (20-0).

| Strategy | Algorithm | Elo (Session) | Win Rate (H2H) |
| :--- | :--- | :---: | :---: |
| **Corner Fork Threat** | Autoresearch | 1548.8 | 100% |
| **Defensive Blockade Search** | Evolutionary | 1200.0 | 0% |

The failure of the Evolutionary candidate was attributed to an inefficient heuristic function that looped over the entire board on every evaluation, causing it to time out and fall back to sub-optimal moves, whereas Autoresearch had "learned" to cache these lines in memory.

## 6. Findings & Recommendations

### (1) Prompt Refinements
- **Type Safety**: Explicitly instruct the LLM to use `dict(observation)` if it needs a dictionary, or strictly adhere to the Pydantic model types.
- **Module Whitelist**: Move the "Prohibited Imports" section to the very top of the prompt and use more forceful language (e.g., "NEVER use 'time' or 'os'").

### (2) Evolution Refinements
- **Seeding**: Allow the Evolutionary algorithm to start with a "Seed" (like Autoresearch) instead of a fully random brainstormed population. This would bridge the gap in initial quality.
- **Token Efficiency**: Implement a "Lightweight Initialization" mode for small token budgets that generates fewer, more focused initial candidates.
- **Shared Journal**: Ensure the Evolutionary algorithm utilizes the `lessons_learned` from previous generations more aggressively in the mutation/crossover prompts to match the reflective power of Autoresearch.

### (3) Game-Agnostic Improvements
- **GameProxy Optimization**: Consider moving line-precomputation into the `GameProxy` or the `Observation` model itself, so the LLM doesn't have to "discover" this optimization for every game. This would allow the strategies to focus on higher-level game theory.
