from typing import cast
from evo_gambit.game.rps import RPSGame, RPSState


def test_rps_initialization():
    game = RPSGame(n=2)
    state = game.get_initial_state()

    assert state.n == 2
    assert state.round_number == 1
    assert state.decks[0]["rock"] == 2
    assert state.decks[1]["paper"] == 2
    assert state.pending_move is None


def test_rps_round_resolution():
    game = RPSGame(n=1)
    state = game.get_initial_state()

    # P0 plays Rock
    state = cast(RPSState, game.apply_action(state, "rock"))
    assert state.pending_move == "rock"
    assert state.current_player == 1

    # P1 plays Scissors
    state = cast(RPSState, game.apply_action(state, "scissors"))

    # P0 should have +1, P1 should have -1
    assert state.scores[0] == 1
    assert state.scores[1] == -1
    assert state.pending_move is None
    assert state.round_number == 2


def test_rps_game_completion():
    game = RPSGame(n=1)  # 3 rounds total
    state = game.get_initial_state()

    # Round 1: P0: R, P1: S -> P0: +1
    state = cast(RPSState, game.apply_action(state, "rock"))
    state = cast(RPSState, game.apply_action(state, "scissors"))

    # Round 2: P1 starts (round 2). P1: R, P0: S -> P1: +1 (Score: 0, 0)
    # Wait, (round_number + 1) % 2. Round 2: (2+1)%2 = 1. So P1 starts.
    assert state.current_player == 1
    state = cast(RPSState, game.apply_action(state, "rock"))
    state = cast(RPSState, game.apply_action(state, "scissors"))

    # Round 3: (3+1)%2 = 0. P0 starts.
    assert state.current_player == 0
    state = cast(RPSState, game.apply_action(state, "paper"))
    state = cast(RPSState, game.apply_action(state, "paper"))

    # Final Score: 0, 0
    assert state.winner == -1
    assert game.is_terminal(state)


def test_rps_legal_actions():
    game = RPSGame(n=1)
    state = game.get_initial_state()

    actions = game.get_legal_actions(state)
    assert set(actions) == {"rock", "paper", "scissors"}

    # P0 uses Rock
    state = cast(RPSState, game.apply_action(state, "rock"))

    # P0 should no longer have rock in next round
    # Need to get to next round first
    state = cast(RPSState, game.apply_action(state, "paper"))

    # Now it's P1's turn to start round 2? No, P1 started round 2.
    # Let's check P0's actions when it's their turn again
    state = cast(RPSState, game.apply_action(state, "rock"))  # P1 moves

    # Now it's P0's turn to move in round 2 (as second player)
    actions_p0 = game.get_legal_actions(state)
    assert "rock" not in actions_p0
    assert set(actions_p0) == {"paper", "scissors"}
