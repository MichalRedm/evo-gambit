from typing import List, Optional
from pydantic import Field
from .base import BaseGame, GameState


class TicTacToeState(GameState):
    """Specific state for the Tic-Tac-Toe 9x9 game."""

    board: List[Optional[str]] = Field(default_factory=lambda: [None] * 81)
    current_player: int = 0
    winner: Optional[int] = None


class TicTacToeGame(BaseGame):
    """
    Implementation of Tic-Tac-Toe 9x9 (5-in-a-row) game.
    Rules:
    - 9x9 grid.
    - 5 in a row to win.
    - Players alternate turns.
    """

    def get_initial_state(self) -> TicTacToeState:
        """Initialize and return the starting state of the game."""
        return TicTacToeState(
            board=[None] * 81,
            current_player=0,
            winner=None,
            turn=0,
            history=[],
        )

    def get_legal_actions(self, state: TicTacToeState) -> List[int]:
        """Return a list of valid actions for the current state."""
        if state.winner is not None:
            return []
        return [i for i, cell in enumerate(state.board) if cell is None]

    def apply_action(self, state: TicTacToeState, action: int) -> TicTacToeState:
        """Apply an action to the state and return the resulting state."""
        if action < 0 or action >= 81 or state.board[action] is not None:
            raise ValueError(
                f"Invalid action: {action}. Must be an empty cell index (0-80)."
            )

        new_state = state.model_copy(deep=True)

        symbol = "X" if state.current_player == 0 else "O"
        new_state.board[action] = symbol
        new_state.history.append(action)
        new_state.turn += 1

        # Check for win or draw
        if self._check_win(new_state.board, symbol):
            new_state.winner = state.current_player
        elif None not in new_state.board:
            new_state.winner = -1  # Tie
        else:
            new_state.current_player = 1 - state.current_player

        return new_state

    def is_terminal(self, state: TicTacToeState) -> bool:
        """Return True if the game has ended."""
        return state.winner is not None

    def get_reward(self, state: TicTacToeState, player_id: int) -> float:
        """Return the reward for a specific player in the given state."""
        if state.winner is None:
            return 0.0
        if state.winner == -1:
            return 0.0
        return 1.0 if state.winner == player_id else -1.0

    def get_observation(self, state: TicTacToeState, player_id: int) -> dict:
        """Return a filtered dictionary of the state visible to a specific player."""
        # Tic-Tac-Toe has perfect information
        return state.model_dump()

    def get_simulation_state(self, observation: dict) -> TicTacToeState:
        """Reconstruct a full GameState object from an observation dictionary."""
        return TicTacToeState.model_validate(observation)

    def get_rules(self) -> str:
        """Return a string describing the rules of the game and state structure."""
        return (
            "Tic-Tac-Toe 9x9 (5-in-a-row):\n"
            "- 9x9 grid (indexed 0-80).\n"
            "- 5 in a row (horizontal, vertical, or diagonal) to win.\n"
            "- Players alternate turns (X and O).\n"
            "- Perfect information (you see the full board).\n\n"
            "Observation Dictionary Structure:\n"
            "- 'board': list of 81 strings ('X', 'O') or None.\n"
            "- 'current_player': integer (0 for X, 1 for O)\n"
            "- 'history': list of cell indices in move order.\n"
        )

    def render(self, state: TicTacToeState) -> str:
        """Return a string representation of the 9x9 state."""
        size = 9
        res = []
        res.append(f"Turn: {state.turn}")
        res.append(
            f"Current Player: P{state.current_player} ({'X' if state.current_player == 0 else 'O'})"
        )

        board_str = []
        for r in range(size):
            row_cells = [
                state.board[r * size + c] if state.board[r * size + c] else "."
                for c in range(size)
            ]
            board_str.append(" ".join(row_cells))

        res.append("\n".join(board_str))

        if state.winner is not None:
            if state.winner == -1:
                res.append("GAME OVER: Draw!")
            else:
                res.append(f"GAME OVER: P{state.winner} WINS!")

        return "\n".join(res)

    def _check_win(self, board: List[Optional[str]], symbol: str) -> bool:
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
