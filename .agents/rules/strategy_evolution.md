# Strategy Evolution Standards

Evolved strategies are the core product of the `evo-gambit` framework. To ensure they are effective and portable across games, follow these standards.

## 1. Function Signature
Every evolved strategy MUST implement the following function:
```python
def select_action(state: dict, legal_actions: list, engine: GameProxy):
```
- **`state`**: A plain dictionary containing the current game state. Access variables like `state['board']` or `state['turn']`.
- **`legal_actions`**: A list of valid moves available in the current turn.
- **`engine`**: A proxy object providing simulation capabilities (see below).

## 2. Using the Engine (Simulation)
Strategies are encouraged to use the `engine` to simulate future states. The `engine` (a `GameProxy`) automatically handles dictionary-to-object conversions.

Available methods on `engine`:
- `engine.get_legal_actions(state)` -> returns list of actions
- `engine.apply_action(state, action)` -> returns a NEW state dictionary
- `engine.is_terminal(state)` -> returns bool
- `engine.get_reward(state, player_id)` -> returns float (1.0 for win, -1.0 for loss, 0.0 for draw/ongoing)

### Best Practice: One-Step Lookahead
```python
def select_action(state, legal_actions, engine):
    for action in legal_actions:
        next_state = engine.apply_action(state, action)
        if engine.is_terminal(next_state) and engine.get_reward(next_state, state['current_player']) > 0:
            return action
    return random.choice(legal_actions)
```

## 3. Evaluation & Elo
- Strategies are evaluated through a tournament-style loop.
- **Elo Rating**: Fitness is measured using Elo.
- **Anchors**: New strategies are tested against a "Random" anchor (fixed at Elo 1200) to ensure absolute progress.
- **Hall of Fame**: Top-performing strategies are archived and used as opponents in future generations to prevent "cycling" (strategies only learning to beat their current neighbors).

## 4. Code Hygiene
- The LLM should minimize external dependencies.
- `import random` and `import math` are provided in the `exec` environment.
- Avoid defining large helper functions unless necessary; prefer concise, readable logic.
