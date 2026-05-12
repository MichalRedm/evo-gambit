from typing import List, Any, Dict
from .base import BaseGame, GameState

class TicTacToe(BaseGame):
    """Implementation of Tic-Tac-Toe game."""

    def get_initial_state(self) -> GameState:
        """Initialize and return the starting state of the game."""
        return GameState(
            turn=0,
            history=[],
            metadata={'board': [None] * 81}
        )

    def get_legal_actions(self, state: ...) -> List[int]:
        """Return a list of valid actions for the current state."""
        board = state.metadata['board']
        return [i for i, cell in enumerate(board) if cell is None]

    def apply_action(self, state: GameState, action: int) -> GameState:
        """Apply an action to the state and return the resulting state."""
        if action not in self.get_legal_actions(state):
            raise ValueError(f"Invalid action: {action}. Must be an empty cell.")

        new_board = list(state.metadata['board'])
        # Determine which player is moving
        # turn 0 -> player 0, turn 1 -> player 1, etc.
        current_player = state.turn % 2
        symbol = "X" if current_player == 0 else "O"
        
        new_board[action] = symbol
        
        new_history = state.history + [action]
        new_turn = state.turn + 1
        
        return GameState(
            turn=new_turn,
            history=new_history,
            metadata={'board': new_board}
        )

    def is_terminal(self, state: GameState) -> bool:
        """Return True if the game has ended."""
        board = state.metadata['board']
        
        # Check for win
        if self._check_win(board, "X") or self._check_win(board, "O"):
            return True
            
        # Check for draw (no moves left)
        if None not in board:
            return True
            
        return False

    def get_reward(self, state: GameState, player_id: int) -> float:
        """Return the reward for a specific player in the given state."""
        board = state.metadata['board']
        player_symbol = "X" if player_id == 0 else "O"
        opponent_symbol = "O" if player_id == 0 else "X"

        if self._check_win(board, player_symbol):
            return 1.0
        if self._check_win(board, opponent_symbol):
            return -1.0
        return 0.0

    def render(self, state: GameState) -> str:
        """Return a string representation of the 9x9 state."""
        board = state.metadata['board']
        size = 9
        rows = []
        for r in range(size):
            row_cells = [board[r * size + c] if board[r * size + c] else "." for c in range(size)]
            rows.append(" | ".join(row_cells))
        return "\n".join(rows)

    def _check_win(self, board: List[Any], symbol: str) -> bool:
        size = 9
        win_len = 5
        for i in range(len(board)):
            if board[i] != symbol:
                continue
            
            r, c = divmod(i, size)
            
            # Directions: (dr, dc)
            directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
            
            for dr, dc in directions:
                count = 1
                for step in range(1, win_len):
                    nr, nc = r + dr * step, c + dc * step
                    if 0 <= nr < size and 0 <= nc < size:
                        if board[nr * size + nc] == symbol:
                            count += 1
                        else:
                            break
                    else:
                        break
                if count == win_len:
                    return True
        return False
