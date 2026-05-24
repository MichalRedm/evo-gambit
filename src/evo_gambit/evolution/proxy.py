from typing import Any, List, Dict


class StrategyTimeout(BaseException):
    """Custom exception raised when a strategy's action selection times out."""

    pass


class GameProxy:
    """
    A proxy for the game engine that automatically converts
    dictionary-based states (from LLM code) into rich GameState objects.
    Optimized for dictionary-based zero-overhead fast paths.
    """

    def __init__(self, game: Any):
        self.game = game

    def _ensure_obj(self, state: Any) -> Any:
        if isinstance(state, dict):
            return self.game.get_simulation_state(state)
        return state

    def get_legal_actions(self, state: Any) -> List[Any]:
        if isinstance(state, dict):
            try:
                return self.game.get_legal_actions(state)
            except Exception:
                pass
        return self.game.get_legal_actions(self._ensure_obj(state))

    def apply_action(self, state: Any, action: Any) -> Dict[str, Any]:
        # Returns a dict to keep the interface consistent for the LLM
        if isinstance(state, dict):
            try:
                new_state = self.game.apply_action(state, action)
                if isinstance(new_state, dict):
                    return new_state
                return new_state.model_dump()
            except Exception:
                pass
        new_state = self.game.apply_action(self._ensure_obj(state), action)
        return new_state.model_dump()

    def is_terminal(self, state: Any) -> bool:
        if isinstance(state, dict):
            try:
                return self.game.is_terminal(state)
            except Exception:
                pass
        return self.game.is_terminal(self._ensure_obj(state))

    def get_reward(self, state: Any, player_id: int) -> float:
        if isinstance(state, dict):
            try:
                return self.game.get_reward(state, player_id)
            except Exception:
                pass
        return self.game.get_reward(self._ensure_obj(state), player_id)

    def __getattr__(self, name: str) -> Any:
        # Delegate any other game-specific methods (e.g., get_all_lines) to the game object
        return getattr(self.game, name)
