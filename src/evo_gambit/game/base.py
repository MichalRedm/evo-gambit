from abc import ABC, abstractmethod
from pydantic import BaseModel
from typing import List, Any, Dict


class GameState(BaseModel):
    """Base class for representing the state of a game."""

    turn: int = 0
    history: List[Any] = []
    metadata: Dict[str, Any] = {}


class BaseGame(ABC):
    """Abstract base class for game environments."""

    @abstractmethod
    def get_initial_state(self) -> GameState:
        """Initialize and return the starting state of the game."""
        pass

    @abstractmethod
    def get_legal_actions(self, state: GameState) -> List[Any]:
        """Return a list of valid actions for the current state."""
        pass

    @abstractmethod
    def apply_action(self, state: GameState, action: Any) -> GameState:
        """Apply an action to the state and return the resulting state."""
        pass

    @abstractmethod
    def is_terminal(self, state: GameState) -> bool:
        """Return True if the game has ended."""
        pass

    @abstractmethod
    def get_reward(self, state: GameState, player_id: int) -> float:
        """Return the reward for a specific player in the given state."""
        pass

    @abstractmethod
    def get_observation(self, state: GameState, player_id: int) -> dict:
        """Return a filtered dictionary of the state visible to a specific player."""
        pass

    @abstractmethod
    def get_simulation_state(self, observation: dict) -> GameState:
        """
        Reconstruct a full GameState object from an observation dictionary.
        Used by the engine to allow strategies to simulate moves despite hidden info.
        """
        pass

    @abstractmethod
    def get_rules(self) -> str:
        """Return a string describing the rules of the game."""
        pass

    @abstractmethod
    def render(self, state: GameState) -> str:
        """Return a string representation of the state (useful for LLM context)."""
        pass
