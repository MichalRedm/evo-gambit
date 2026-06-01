# Project Context - Evo-Gambit

## Current Goal
Benchmarking Evo-Gambit's algorithms (Evolutionary and Autoresearch) under fair token-budget constraints, while maintaining modular observability.

## Implementation Details
- **Architecture**: Modular Python library with abstraction layers for LLMs and Games.
- **Evolutionary Interface**: Strategies use `select_action(observation, legal_actions, engine, decision, memory)` signature, allowing for stateful, privacy-aware action selection.
- **Evaluation**: Elo rating system with anchors (Random strategy) and Hall of Fame (HoF) to prevent cyclical evolution and maintain quality.
- **Key Technologies**: Python, Pydantic, Ruff, LiteLLM (multi-provider), Typer CLI, Loguru, Jinja2.

## Repository Status
- [x] Initialized repository structure and CI/CD (Ruff/GitHub Actions).
- [x] Implemented Game abstraction layer and multiple games (RPS, Cheater, TicTacToe 9x9).
- [x] Implemented LLM abstraction layer with LiteLLM and rate-limiting resilience.
- [x] Developed `evo-gambit` CLI for experimental control.
- [x] Refactored evolutionary engine to support Elo evaluation and Hall of Fame.
- [x] Implemented `GameProxy` to provide strategies with safe game simulation.
- [x] Implemented Anytime Decision pattern and execution time limits (sys.settrace).
- [x] Implemented Observation/Visibility layer and Match Memory for imperfect information.
- [x] Stabilized LLM integration using **Instructor** for schema-validated generation.
- [x] Integrated dynamic concept brainstorming for population initialization.
- [x] Optimized observability with Loguru and comprehensive type hinting.
- [x] Refactored EvolutionEngine to use Strategy Pattern for evaluators.
- [x] Centralized LLM provider instantiation via LLMProviderFactory.
- [x] Externalized prompt management using Jinja2 templates.
- [x] Implemented unified disk-based response caching for LLM requests (unstructured & structured).
- [x] Implemented Strategy Persistence system (JSON with metadata).
- [x] Standardized API documentation and game rule structure to prevent LLM hallucinations.
- [x] Implemented `match` CLI command for head-to-head strategy evaluation.
- [x] Implemented Strategy Validation and Self-Correction loop with AST whitelists, mypy static type checking, and multi-state dynamic dry-run testing.
- [x] Implemented loop-based Autoresearch strategy discovery baseline with reflective memory (ResearchJournal Pydantic model) and turn-alternating Elo playoff evaluations.
- [x] Overhauled Evolutionary Engine by integrating a global ResearchJournal and game context into mutation/crossover prompts to match autoresearch performance.
- [x] Redesigned the Evolutionary Engine with macro/micro mutations, concept synthesis crossover, and age-based survival to prevent syntactic local minima, achieving parity with the Autoresearch baseline.
- [x] Refactored journal failure processing into a shared, robust top-level utility function `process_journal_failures` in `src/evo_gambit/evolution/engine.py`.
- [x] Implemented token-budget early termination for `EvolutionEngine` and `AutoresearchEngine` via `--max-tokens` CLI flag, enabling fair benchmarking of both algorithms.
- [x] Refactored evolutionary engine mutation selection using Elo-tiers and birth-age stagnation to fix parent stagnation and enable macro-mutations.
- [x] Documented GameProxy's full lookahead/simulation API in strategy templates, guiding LLM strategy generation to utilize forward-looking search combined with heuristics.
- [x] Overhauled the CLI and logging system to separate high-level interactive progress visualizer (using Rich live progress indicators and styled console warnings) from detailed operational/developer logging (via log_file redirect). Implemented 'view' command for syntax-highlighted terminal strategy inspection.
- [x] Refactored `GameProxy` and `StrategyTimeout` into a shared module for consistency across tournament and dry-run execution.
- [x] Implemented `--seed-file` CLI flag for population seeding in evolutionary runs.
- [x] Added `get_all_lines()` helper to TicTacToeGame to optimize LLM search efficiency.
- [x] Hardened LLM prompts with strict security module whitelists and mypy-compatible type safety instructions.
- [x] Integrated tight token budget warnings in the CLI to guide efficient parameter selection.
- [x] Optimized `CheaterGame` performance by replacing `model_copy(deep=True)` with manual state reconstruction (100x speedup) and introduced mandatory turn limits to prevent infinite random loops.
- [x] Implemented multi-language strategy execution via IPC, adding a modular `LanguagePlugin` architecture.
- [x] Added native C++ execution support with `g++` compilation and JSON IPC, achieving 10-100x node exploration speedups during game-tree search for `TicTacToe`.
- [x] Updated all LLM genetic operator prompts (Initialize, Mutate, Crossover, Correct) to be language-aware, supporting polymorphic Python and C++ strategy generation.
- [ ] Implement persistent database for evolutionary history and strategy archiving.
- [ ] Add support for multi-agent games and league-based evaluation.

## Critical Requirements
- Extensibility: Adding a new LLM or a new Game should follow the standards defined in `.agents/rules/`.
- Simulation Safety: Evolved strategies should interact with the game through `GameProxy` to ensure consistent state handling.
- Anytime Strategy Robustness: Strategies must call `decision.update()` early to guarantee a move is stored before potential timeout.
- Deterministic Evaluation: Use fixed "anchor" strategies and Elo ratings to provide a stable fitness landscape.
- API Resilience: Automatic retry and backoff for LLM provider rate limits.
- Token Budget Termination: Both `EvolutionEngine.evolve()` and `AutoresearchEngine.search()` accept `max_tokens: Optional[int]`. The check always runs at generation/iteration **boundaries** (never mid-operation). If `--gens` / `--iters` is omitted alongside `--max-tokens`, the CLI defaults to `100,000` iterations to be effectively unlimited by iteration count alone.

## Development Environment
- **Virtual Environment**: Use the project-local `.venv` for all executions and dependency management.
- **Commands**: Run modules using `.venv\Scripts\python -m <module>` (Windows) or `.venv/bin/python -m <module>` (Unix).

## Observability
- Use `loguru` for all logging. Avoid `print()` or standard `logging` module.
- High-level, beautiful terminal progress tracking is provided by a custom Rich console sink with status spinners and categorized color alerts. Detailed developer logs (such as LiteLLM payloads, dry-run exception tracebacks, and template renders) are seamlessly routed to a dedicated log file (`detailed_run.log`) to keep terminal views uncluttered.
