# Game Implementation Standards

When implementing a new game for the `evo-gambit` platform, follow these strict architectural and documentation rules to ensure consistency and compatibility with the evolutionary algorithm loop.

## 1. Core Abstractions
- **State Management**: Inherit from `evo_gambit.game.base.GameState` (which uses Pydantic). Define all game-specific state variables clearly.
- **Logic**: Inherit from `evo_gambit.game.base.BaseGame`. Implement all abstract methods:
    - `get_initial_state()`
    - `get_legal_actions(state)`
    - `apply_action(state, action)`
    - `is_terminal(state)`
    - `get_reward(state, player_id)`
    - `get_rules()`
    - `render(state, viewer_id=None)`

## 2. Information Asymmetry
- Always handle hidden information in the `render` method using the `viewer_id` parameter.
- If `viewer_id` is provided, the output must be filtered to show ONLY what that specific player is allowed to know.
- If `viewer_id` is `None`, show the full "God view" of the state (useful for debugging/logging).

## 3. Rules & State Specification
To prevent LLM hallucinations, every game **MUST** provide a detailed description of its rules and state structure via the `get_rules()` method.

### get_rules() Content Requirements:
- **Game Mechanics**: High-level overview of objectives and actions.
- **Observation Structure**: Explicit dictionary mapping of what the `observation` argument contains.
    - List every key and its expected type/structure (e.g., `decks: list of 2 dicts`).
    - Explicitly state which fields are masked/hidden.
- **Action Structure**: If actions are not simple strings/ints (e.g., dictionaries in `CheaterGame`), document the required keys.

### Documentation Files:
- For every new game, you should also create a `{game_name}_rules.md` file in `src/evo_gambit/game/` for human reference and long-context feeding.

## 4. Integration
- Export new game classes in `src/evo_gambit/game/__init__.py`.
- Add the game to the `__all__` list in the `__init__.py` file.

## 5. Testing & Verification
- Create a dedicated test file: `tests/test_{game_name}.py`.
- Tests must cover:
    - Initial state validity.
    - Legal action generation.
    - Correct state transitions for each action type.
    - Terminal state detection and correct reward calculation.
- Before committing, run the full CI suite locally:
    - `ruff check .`
    - `ruff format .`
    - `pytest`
