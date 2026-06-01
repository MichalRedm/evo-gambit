from abc import ABC, abstractmethod
from pydantic import BaseModel
from typing import List, Any, Dict, TypeVar, Generic, Union, Optional


class GameState(BaseModel):
    """Base class for representing the state of a game."""

    turn: int = 0
    history: List[Any] = []
    metadata: Dict[str, Any] = {}


S = TypeVar("S", bound=GameState)


class BaseGame(ABC, Generic[S]):
    """Abstract base class for game environments."""

    @abstractmethod
    def get_initial_state(self) -> S:
        """Initialize and return the starting state of the game."""
        pass

    @abstractmethod
    def get_legal_actions(self, state: Union[S, Dict[str, Any]]) -> List[Any]:
        """Return a list of valid actions for the current state."""
        pass

    @abstractmethod
    def apply_action(
        self, state: Union[S, Dict[str, Any]], action: Any
    ) -> Union[S, Dict[str, Any]]:
        """Apply an action to the state and return the resulting state."""
        pass

    @abstractmethod
    def is_terminal(self, state: Union[S, Dict[str, Any]]) -> bool:
        """Return True if the game has ended."""
        pass

    @abstractmethod
    def get_reward(self, state: Union[S, Dict[str, Any]], player_id: int) -> float:
        """Return the reward for a specific player in the given state."""
        pass

    @abstractmethod
    def get_observation(self, state: Union[S, Dict[str, Any]], player_id: int) -> dict:
        """Return a filtered dictionary of the state visible to a specific player."""
        pass

    @abstractmethod
    def get_simulation_state(self, observation: dict) -> S:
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
    def render(self, state: S, viewer_id: Optional[int] = None) -> str:
        """Return a string representation of the state (useful for LLM context)."""
        pass
