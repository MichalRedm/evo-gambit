from evo_gambit.game.base import GameState
from evo_gambit.llm.base import LLMResponse
import random
from evo_gambit.game.tictactoe import TicTacToeGame
from evo_gambit.game.rps import RPSGame
from evo_gambit.game.cheater import CheaterGame


def test_game_state_initialization():
    """Verify that GameState can be initialized with default values."""
    state = GameState()
    assert state.turn == 0
    assert state.history == []
    assert state.metadata == {}


def test_llm_response_initialization():
    """Verify that LLMResponse can be initialized."""
    response = LLMResponse(content="Test content", model_name="test-model")
    assert response.content == "Test content"
    assert response.model_name == "test-model"
    assert response.metadata == {}


def normalize(val):
    if isinstance(val, tuple):
        return [normalize(x) for x in val]
    if isinstance(val, list):
        return [normalize(x) for x in val]
    if isinstance(val, dict):
        return {k: normalize(v) for k, v in val.items()}
    return val


def assert_states_match(dict_state, pydantic_state):
    pydantic_dict = pydantic_state.model_dump()
    assert normalize(dict_state) == normalize(pydantic_dict)


def test_engine_acceleration_soundness():
    """Verify that the dictionary fast-paths and Pydantic paths produce identical results."""
    # 1. Test Tic-Tac-Toe
    tictactoe = TicTacToeGame()
    state_p = tictactoe.get_initial_state()
    state_d = state_p.model_dump()

    for _ in range(100):
        legal_p = tictactoe.get_legal_actions(state_p)
        legal_d = tictactoe.get_legal_actions(state_d)
        assert legal_p == legal_d

        if (
            not legal_p
            or tictactoe.is_terminal(state_p)
            or tictactoe.is_terminal(state_d)
        ):
            break

        action = random.choice(legal_p)

        # Apply action in both paths
        state_p = tictactoe.apply_action(state_p, action)
        state_d = tictactoe.apply_action(state_d, action)

        assert_states_match(state_d, state_p)
        assert tictactoe.is_terminal(state_p) == tictactoe.is_terminal(state_d)
        assert tictactoe.get_reward(state_p, 0) == tictactoe.get_reward(state_d, 0)
        assert tictactoe.get_reward(state_p, 1) == tictactoe.get_reward(state_d, 1)

    # 2. Test RPS
    rps = RPSGame(n=3)
    state_p = rps.get_initial_state()
    state_d = state_p.model_dump()

    for _ in range(100):
        legal_p = rps.get_legal_actions(state_p)
        legal_d = rps.get_legal_actions(state_d)
        assert legal_p == legal_d

        if not legal_p or rps.is_terminal(state_p) or rps.is_terminal(state_d):
            break

        action = random.choice(legal_p)

        # Apply action in both paths
        state_p = rps.apply_action(state_p, action)
        state_d = rps.apply_action(state_d, action)

        assert_states_match(state_d, state_p)
        assert rps.is_terminal(state_p) == rps.is_terminal(state_d)
        assert rps.get_reward(state_p, 0) == rps.get_reward(state_d, 0)
        assert rps.get_reward(state_p, 1) == rps.get_reward(state_d, 1)

    # 3. Test Cheater
    cheater = CheaterGame(seed=42)
    state_p = cheater.get_initial_state()
    state_d = state_p.model_dump()

    for _ in range(100):
        legal_p = cheater.get_legal_actions(state_p)
        legal_d = cheater.get_legal_actions(state_d)
        assert legal_p == legal_d

        if not legal_p or cheater.is_terminal(state_p) or cheater.is_terminal(state_d):
            break

        action = random.choice(legal_p)

        # Apply action in both paths
        state_p = cheater.apply_action(state_p, action)
        state_d = cheater.apply_action(state_d, action)

        assert_states_match(state_d, state_p)
        assert cheater.is_terminal(state_p) == cheater.is_terminal(state_d)
        assert cheater.get_reward(state_p, 0) == cheater.get_reward(state_d, 0)
        assert cheater.get_reward(state_p, 1) == cheater.get_reward(state_d, 1)
