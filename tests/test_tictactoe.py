import pytest
from typing import cast
from evo_gambit.game.tictactoe import TicTacToeGame, TicTacToeState


def test_tictactoe_initialization():
    game = TicTacToeGame()
    state = game.get_initial_state()

    assert len(state.board) == 81
    assert all(cell is None for cell in state.board)
    assert state.current_player == 0
    assert state.winner is None


def test_tictactoe_legal_actions():
    game = TicTacToeGame()
    state = game.get_initial_state()

    actions = game.get_legal_actions(state)
    assert len(actions) == 81
    assert 0 in actions
    assert 80 in actions


def test_tictactoe_apply_action():
    game = TicTacToeGame()
    state = game.get_initial_state()

    # P0 plays at (0,0) -> index 0
    state = cast(TicTacToeState, game.apply_action(state, 0))
    assert state.board[0] == "X"
    assert state.current_player == 1
    assert state.turn == 1

    # P1 plays at (0,1) -> index 1
    state = cast(TicTacToeState, game.apply_action(state, 1))
    assert state.board[1] == "O"
    assert state.current_player == 0
    assert state.turn == 2


def test_tictactoe_win_horizontal():
    game = TicTacToeGame()
    state = game.get_initial_state()

    # P0: 0, 1, 2, 3, 4
    # P1: 9, 10, 11, 12
    for i in range(4):
        state = cast(TicTacToeState, game.apply_action(state, i))  # P0
        state = cast(TicTacToeState, game.apply_action(state, i + 9))  # P1

    state = cast(TicTacToeState, game.apply_action(state, 4))  # P0 wins
    assert state.winner == 0
    assert game.is_terminal(state)
    assert game.get_reward(state, 0) == 1.0
    assert game.get_reward(state, 1) == -1.0


def test_tictactoe_win_vertical():
    game = TicTacToeGame()
    state = game.get_initial_state()

    # P0: 0, 9, 18, 27, 36
    # P1: 1, 10, 19, 28
    for i in range(4):
        state = cast(TicTacToeState, game.apply_action(state, i * 9))  # P0
        state = cast(TicTacToeState, game.apply_action(state, i * 9 + 1))  # P1

    state = cast(TicTacToeState, game.apply_action(state, 36))  # P0 wins
    assert state.winner == 0
    assert game.is_terminal(state)


def test_tictactoe_win_diagonal():
    game = TicTacToeGame()
    state = game.get_initial_state()

    # P0: 0, 10, 20, 30, 40
    # P1: 1, 2, 3, 4
    for i in range(4):
        state = cast(TicTacToeState, game.apply_action(state, i * 10))  # P0
        state = cast(TicTacToeState, game.apply_action(state, i + 1))  # P1

    state = cast(TicTacToeState, game.apply_action(state, 40))  # P0 wins
    assert state.winner == 0
    assert game.is_terminal(state)


def test_tictactoe_invalid_action():
    game = TicTacToeGame()
    state = game.get_initial_state()

    state = cast(TicTacToeState, game.apply_action(state, 0))
    with pytest.raises(ValueError):
        game.apply_action(state, 0)  # Already occupied

    with pytest.raises(ValueError):
        game.apply_action(state, 81)  # Out of bounds
