from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from evo_gambit.game.base import BaseGame


class MatchProcess(ABC):
    """Abstract interface for communicating with a running strategy process."""

    @abstractmethod
    def get_action(
        self,
        observation: Dict[str, Any],
        legal_actions: List[Any],
        memory: Dict[str, Any],
        time_limit_ms: int,
    ) -> Any:
        """Sends the current state and returns the selected action."""
        pass

    @abstractmethod
    def close(self):
        """Clean up the process/resources."""
        pass


class BaseValidator(ABC):
    """Abstract interface for strategy validation."""

    def __init__(self, game: BaseGame, time_limit: float):
        self.game = game
        self.time_limit = time_limit

    @abstractmethod
    def validate(self, code: str) -> Tuple[bool, str, Optional[str]]:
        """
        Validates the strategy code.
        Returns: (is_valid, cleaned_code, error_message_if_any)
        """
        pass


class LanguagePlugin(ABC):
    """Abstract base class for all language execution plugins."""

    @abstractmethod
    def spawn_match_process(self, code: str, game: BaseGame) -> MatchProcess:
        """Spawns a process/context for a single match."""
        pass

    @abstractmethod
    def get_validator(self, game: BaseGame, time_limit: float) -> BaseValidator:
        """Returns the language-specific validator."""
        pass
