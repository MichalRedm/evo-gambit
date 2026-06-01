from typing import List, Optional, Union, Any, cast, Dict
from pydantic import Field
from .base import BaseGame, GameState


class TicTacToeState(GameState):
    """Specific state for the Tic-Tac-Toe 9x9 game."""

    board: List[Optional[str]] = Field(
        default_factory=lambda: cast(List[Optional[str]], [None] * 81)
    )
    current_player: int = 0
    winner: Optional[int] = None


class TicTacToeGame(BaseGame[TicTacToeState]):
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
            board=cast(List[Optional[str]], [None] * 81),
            current_player=0,
            winner=None,
            turn=0,
            history=[],
        )

    def get_legal_actions(
        self, state: Union[TicTacToeState, Dict[str, Any]]
    ) -> List[int]:
        """Return a list of valid actions for the current state."""
        if isinstance(state, dict):
            if state.get("winner") is not None:
                return []
            return [i for i, cell in enumerate(state["board"]) if cell is None]

        assert isinstance(state, TicTacToeState)
        if state.winner is not None:
            return []
        return [i for i, cell in enumerate(state.board) if cell is None]

    def apply_action(
        self, state: Union[TicTacToeState, Dict[str, Any]], action: int
    ) -> Union[TicTacToeState, Dict[str, Any]]:
        """Apply an action to the state and return the resulting state."""
        if isinstance(state, dict):
            board = state["board"]
            if action < 0 or action >= 81 or board[action] is not None:
                raise ValueError(
                    f"Invalid action: {action}. Must be an empty cell index (0-80)."
                )

            new_board = list(board)
            symbol = "X" if state["current_player"] == 0 else "O"
            new_board[action] = symbol

            new_history = list(state.get("history", []))
            new_history.append(action)

            new_turn = state.get("turn", 0) + 1

            new_state_dict: Dict[str, Any] = {
                "board": new_board,
                "current_player": state["current_player"],
                "winner": state.get("winner"),
                "turn": new_turn,
                "history": new_history,
                "metadata": state.get("metadata", {}),
            }

            if self._check_win_localized(new_board, symbol, action):
                new_state_dict["winner"] = state["current_player"]
            elif None not in new_board:
                new_state_dict["winner"] = -1  # Tie
            else:
                new_state_dict["current_player"] = 1 - state["current_player"]

            return new_state_dict

        assert isinstance(state, TicTacToeState)
        if action < 0 or action >= 81 or state.board[action] is not None:
            raise ValueError(
                f"Invalid action: {action}. Must be an empty cell index (0-80)."
            )

        new_state_obj = state.model_copy(deep=True)

        symbol = "X" if state.current_player == 0 else "O"
        new_state_obj.board[action] = symbol
        new_state_obj.history.append(action)
        new_state_obj.turn += 1

        # Check for win or draw
        if self._check_win_localized(new_state_obj.board, symbol, action):
            new_state_obj.winner = state.current_player
        elif None not in new_state_obj.board:
            new_state_obj.winner = -1  # Tie
        else:
            new_state_obj.current_player = 1 - state.current_player

        return new_state_obj

    def is_terminal(self, state: Union[TicTacToeState, Dict[str, Any]]) -> bool:
        """Return True if the game has ended."""
        if isinstance(state, dict):
            return state.get("winner") is not None
        assert isinstance(state, TicTacToeState)
        return state.winner is not None

    def get_reward(
        self, state: Union[TicTacToeState, Dict[str, Any]], player_id: int
    ) -> float:
        """Return the reward for a specific player in the given state."""
        if isinstance(state, dict):
            winner = state.get("winner")
            if winner is None:
                return 0.0
            if winner == -1:
                return 0.0
            return 1.0 if winner == player_id else -1.0

        assert isinstance(state, TicTacToeState)
        if state.winner is None:
            return 0.0
        if state.winner == -1:
            return 0.0
        return 1.0 if state.winner == player_id else -1.0

    def get_observation(
        self, state: Union[TicTacToeState, Dict[str, Any]], player_id: int
    ) -> dict:
        """Return a filtered dictionary of the state visible to a specific player."""
        # Tic-Tac-Toe has perfect information
        if isinstance(state, dict):
            return state
        assert isinstance(state, TicTacToeState)
        return state.model_dump()

    def get_simulation_state(self, observation: dict) -> TicTacToeState:
        """Reconstruct a full GameState object from an observation dictionary."""
        return TicTacToeState.model_validate(observation)

    def get_all_lines(self) -> List[List[int]]:
        """
        Precompute all possible winning lines of 5 on the 9x9 board.
        Helpful for strategies to avoid recomputing this every turn.
        """
        size = 9
        win_len = 5
        lines = []

        # Horizontal
        for r in range(size):
            for c in range(size - win_len + 1):
                lines.append([r * size + c + i for i in range(win_len)])

        # Vertical
        for c in range(size):
            for r in range(size - win_len + 1):
                lines.append([(r + i) * size + c for i in range(win_len)])

        # Diagonal down-right
        for r in range(size - win_len + 1):
            for c in range(size - win_len + 1):
                lines.append([(r + i) * size + (c + i) for i in range(win_len)])

        # Diagonal down-left
        for r in range(size - win_len + 1):
            for c in range(win_len - 1, size):
                lines.append([(r + i) * size + (c - i) for i in range(win_len)])

        return lines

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
            "- 'history': list of cell indices in move order.\n\n"
            "Engine Helpers (available via engine.get_all_lines()):\n"
            "- engine.get_all_lines() -> List[List[int]]: returns precomputed indices of all possible 5-in-a-row lines.\n"
        )

    def render(self, state: TicTacToeState, viewer_id: Optional[int] = None) -> str:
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
                str(state.board[r * size + c])
                if state.board[r * size + c] is not None
                else "."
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

    def _check_win_localized(
        self, board: List[Optional[str]], symbol: str, action: int
    ) -> bool:
        size = 9
        win_len = 5
        r, c = divmod(action, size)

        # Directions: (dr, dc)
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for dr, dc in directions:
            count = 1

            # Positive step
            for step in range(1, win_len):
                nr, nc = r + dr * step, c + dc * step
                if (
                    0 <= nr < size
                    and 0 <= nc < size
                    and board[nr * size + nc] == symbol
                ):
                    count += 1
                else:
                    break

            # Negative step
            for step in range(1, win_len):
                nr, nc = r - dr * step, c - dc * step
                if (
                    0 <= nr < size
                    and 0 <= nc < size
                    and board[nr * size + nc] == symbol
                ):
                    count += 1
                else:
                    break

            if count >= win_len:
                return True

        return False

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
