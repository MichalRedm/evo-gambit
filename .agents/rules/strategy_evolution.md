# Strategy Evolution Standards

Evolved strategies are the core product of the `evo-gambit` framework. To ensure they are effective and portable across games, follow these standards.

## 1. Function Signature
Every evolved strategy MUST implement the following function:
```python
def select_action(observation: dict, legal_actions: list, engine: GameProxy, decision: Decision, memory: dict):
```
- **`observation`**: A filtered dictionary containing only visible information. Hidden information (e.g. opponent hand) is masked.
- **`legal_actions`**: A list of valid moves available in the current turn.
- **`engine`**: A proxy object providing simulation capabilities.
  Available methods:
  - `engine.get_legal_actions(state)` -> list of moves
  - `engine.apply_action(state, action)` -> NEW state dictionary
  - `engine.is_terminal(state)` -> bool
  - `engine.get_reward(state, player_id)` -> float
- **`decision`**: A special object for storing the current best move.
- **`memory`**: A dictionary that persists across all turns of a **single match**. Use it for opponent modeling and state tracking.

## 2. Anytime Algorithm & Decision Object
Strategies are executed with a hard time limit. To ensure a valid move is returned even on timeout, strategies must use the `decision` object:
- **`decision.update(move)`**: Sets the current best move. Returns `True` if move is legal.
- **Iterative Refinement**: Strategies should call `update()` as soon as a reasonable move is found, then continue searching for better ones.

### Best Practice: Iterative Deepening
```python
def select_action(state, legal_actions, engine, decision):
    import random
    # 1. Immediately set a fallback
    decision.update(random.choice(legal_actions))
    
    # 2. Perform deeper analysis
    for action in legal_actions:
        next_state = engine.apply_action(state, action)
        if engine.is_terminal(next_state) and engine.get_reward(next_state, state['current_player']) > 0:
            decision.update(action)
            return # Found winning move
```

## 3. Evaluation & Elo
- Strategies are evaluated through a tournament-style loop.
- **Elo Rating**: Fitness is measured using Elo.
- **Anchors**: New strategies are tested against a "Random" anchor (fixed at Elo 1200) to ensure absolute progress.
- **Hall of Fame**: Top-performing strategies are archived and used as opponents in future generations to prevent "cycling" (strategies only learning to beat their current neighbors).

## 4. LLM Operators
- Use **Instructor** with **LiteLLM** for all evolutionary operations.
- All operators must return validated Pydantic models (e.g., `StrategyOutput`, `ConceptList`).
- Explicitly pass `model` names to LiteLLM to ensure correct routing across providers.
- Population initialization uses dynamic game analysis and concept brainstorming.

## 5. Code Hygiene
- The LLM should minimize external dependencies.
- `import random` and `import math` are provided in the `exec` environment.
- Avoid defining large helper functions unless necessary; prefer concise, readable logic.

## 6. Strategy Validation & Security
All generated strategy code undergoes a rigorous validation process prior to compilation and tournament evaluation:
1. **Formatting & Correction**: Automatically strips markdown fences and maps invalid LLM API calls (e.g., `decision.set()`, `decision.current = `) to standard `decision.update()`.
2. **AST & Security Checks**: Rejects unsafe Python instructions:
   - Prohibits dangerous imports (only `math`, `random`, `typing`, `collections`, and `itertools` are allowed).
   - Blocks dangerous built-in functions (e.g. `eval`, `exec`, `open`, `compile`).
3. **Static Type Safety**: Automatically maps game-specific observation models (`CheaterObservation`, `TicTacToeObservation`, `RPSObservation`) to the strategy signature and executes `mypy --strict-equality` to catch logical semantic type errors (such as boolean-string comparison mismatches).
4. **Multi-State Dynamic Dry-Run**: Compiles the strategy and dry-runs it against 3 distinct simulated game states (initial, mid-game, late-game). Validates that no runtime exceptions are raised and only legal moves are selected (using `ValidationDecision` to intercept and raise errors on illegal move selections).
5. **LLM Self-Correction**: If any validation phase fails, the exact line-mapped diagnostics (syntax tracebacks, type mismatch details, or logic errors) are fed back to a self-correction retry loop (up to 3 retries) using Jinja2 prompts to automatically repair the strategy code before it is compilation-ready.
