# Game Implementation Standards

When implementing a new game for the `evo-gambit` platform, follow these strict architectural and documentation rules to ensure consistency and compatibility with the evolutionary algorithm loop.

## 1. Core Abstractions
- **State Management**: Inherit from `evo_gambit.game.base.GameState` (which uses Pydantic). Define all game-specific state variables clearly.
- **Logic**: Inherit from `evo_gambit.game.base.BaseGame[S]`, where `S` is your specific `GameState` subclass. Implement all abstract methods using `Union[S, Dict[str, Any]]` for state parameters to support high-performance simulation paths:
    - `get_initial_state() -> S`
    - `get_legal_actions(state: Union[S, Dict[str, Any]]) -> List[Any]`
    - `apply_action(state: Union[S, Dict[str, Any]], action: Any) -> Union[S, Dict[str, Any]]`
    - `is_terminal(state: Union[S, Dict[str, Any]]) -> bool`
    - `get_reward(state: Union[S, Dict[str, Any]], player_id: int) -> float`
    - `get_observation(state: Union[S, Dict[str, Any]], player_id: int) -> dict`
    - `get_simulation_state(observation: dict) -> S`
    - `get_rules() -> str`
    - `render(state: S, viewer_id: Optional[int] = None) -> str`

## 2. Performance Optimization
- **State Copying**: Avoid using `state.model_copy(deep=True)` in the `apply_action` method, especially for complex states. It is extremely slow for nested Pydantic models.
- **Manual Reconstruction**: Prefer manual reconstruction of the state object in `apply_action`. This can lead to 100x+ performance improvements during large-scale evolutionary evaluations.
- **Fast Paths**: Ensure that `apply_action` and `get_legal_actions` support `dict` inputs for high-performance simulation paths used by `GameProxy`.

## 3. Game Termination
- **Mandatory Turn Limits**: Every game MUST have a mechanism for guaranteed termination.
- **Natural vs. Artificial Limits**: While some games (like TicTacToe) terminate naturally, others (like Cheater or RPS with infinite cycles) MUST implement a `max_turns` limit in their `__init__`.
- **Tie-Breaking**: If a game reaches its turn limit, the `get_reward` method must implement a fair tie-breaking logic (e.g., comparing scores or resources) to provide a clear winner or a balanced draw.

## 4. Information Asymmetry
- Always handle hidden information in the `render` method using the `viewer_id` parameter.
- If `viewer_id` is provided, the output must be filtered to show ONLY what that specific player is allowed to know.
- If `viewer_id` is `None`, show the full "God view" of the state (useful for debugging/logging).

## 5. Rules & State Specification
To prevent LLM hallucinations, every game **MUST** provide a detailed description of its rules and state structure via the `get_rules()` method.

### get_rules() Content Requirements:
- **Game Mechanics**: High-level overview of objectives and actions.
- **Observation Structure**: Explicit dictionary mapping of what the `observation` argument contains.
    - List every key and its expected type/structure (e.g., `decks: list of 2 dicts`).
    - Explicitly state which fields are masked/hidden.
- **Action Structure**: If actions are not simple strings/ints (e.g., dictionaries in `CheaterGame`), document the required keys.

### Documentation Files:
- For every new game, you should also create a `{game_name}_rules.md` file in `src/evo_gambit/game/` for human reference and long-context feeding.

## 6. Integration
- Export new game classes in `src/evo_gambit/game/__init__.py`.
- Add the game to the `__all__` list in the `__init__.py` file.
- **Multi-Language Support**: If supporting compiled execution, you MUST provide an equivalent native game header (e.g., `src/evo_gambit/game/cpp/{game_name}.hpp`) with `GameProxy` implementations to allow native-speed simulations.

## 7. Testing & Verification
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
