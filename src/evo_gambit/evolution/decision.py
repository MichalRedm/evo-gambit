import random
from typing import List, Any


class Decision:
    """
    A stateful object passed to evolved strategies to store the current best move.
    Enables Anytime Algorithms by allowing strategies to update the move incrementally.
    """

    def __init__(self, legal_actions: List[Any]):
        self.legal_actions = legal_actions
        # Initialize with a random legal move to ensure a valid fallback
        self._best_move = random.choice(legal_actions) if legal_actions else None

    def update(self, move: Any) -> bool:
        """
        Updates the stored decision if the move is legal.
        Returns True if the update was successful, False if the move is illegal.
        """
        if move in self.legal_actions:
            self._best_move = move
            return True
        return False

    def get(self) -> Any:
        """Returns the current best move."""
        return self._best_move
