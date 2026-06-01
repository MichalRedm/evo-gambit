from typing import cast
from evo_gambit.game.cheater import CheaterGame, CheaterState


def test_initialization():
    game = CheaterGame(seed=42)
    state = game.get_initial_state()

    assert isinstance(state, CheaterState)
    assert len(state.hands[0]) == 8
    assert len(state.hands[1]) == 8
    assert len(state.pile) == 0
    assert state.last_declaration is None
    assert state.pending_check is False


def test_draw_action():
    game = CheaterGame(seed=42)
    state = game.get_initial_state()

    # Mock some cards in pile
    state.pile = [(9, 0), (10, 1), (11, 2), (12, 3)]

    action = {"type": "draw"}
    new_state = cast(CheaterState, game.apply_action(state, action))

    # Should take top 3: (10,1), (11,2), (12,3) -> reverse to (12,3), (11,2), (10,1)
    # Wait, the code says pile[-3:] which is [(10,1), (11,2), (12,3)]
    # Then reverse() -> [(12,3), (11,2), (10,1)]
    # Original hands were 8 cards. Now hand should have 8 + 3 = 11.
    assert len(new_state.hands[state.current_player]) == 11
    assert len(new_state.pile) == 1
    assert new_state.last_declaration is None
    assert new_state.current_player == 1 - state.current_player


def test_put_and_check():
    game = CheaterGame(seed=42)
    state = game.get_initial_state()
    current = state.current_player
    hand_card = state.hands[current][0]

    # Put card
    action_put = {"type": "put", "card": hand_card, "declaration": (10, 0)}
    state_after_put = cast(CheaterState, game.apply_action(state, action_put))

    assert state_after_put.pending_check is True
    assert state_after_put.current_player == 1 - current
    assert state_after_put.last_declaration == (10, 0)
    assert len(state_after_put.hands[current]) == 7
    assert len(state_after_put.pile) == 1

    # Opponent checks
    action_check = {"type": "respond", "check": True}
    state_after_check = cast(
        CheaterState, game.apply_action(state_after_put, action_check)
    )

    assert state_after_check.pending_check is False
    # If it was a cheat (hand_card != (10,0)), current takes cards.
    # If not a cheat, opponent takes cards.
    # In any case, pile should be 0 because 1 card was taken (pile size 1).
    assert len(state_after_check.pile) == 0
    assert state_after_check.last_declaration is None


def test_legal_actions():
    game = CheaterGame(seed=42)
    state = game.get_initial_state()
    actions = game.get_legal_actions(state)

    assert any(a["type"] == "draw" for a in actions)
    assert any(a["type"] == "put" for a in actions)

    # Check ascension rule
    state.last_declaration = (12, 0)
    actions_high = game.get_legal_actions(state)
    for a in actions_high:
        if a["type"] == "put":
            assert a["declaration"][0] >= 12
