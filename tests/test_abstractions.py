from typing import cast, Dict, Any
from evo_gambit.game.base import GameState
from evo_gambit.llm.base import LLMResponse
import random
from evo_gambit.game.tictactoe import TicTacToeGame, TicTacToeState
from evo_gambit.game.rps import RPSGame, RPSState
from evo_gambit.game.cheater import CheaterGame, CheaterState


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
    state_p_ttt = tictactoe.get_initial_state()
    state_d_ttt = state_p_ttt.model_dump()

    for _ in range(100):
        legal_p = tictactoe.get_legal_actions(state_p_ttt)
        legal_d = tictactoe.get_legal_actions(state_d_ttt)
        assert legal_p == legal_d

        if (
            not legal_p
            or tictactoe.is_terminal(state_p_ttt)
            or tictactoe.is_terminal(state_d_ttt)
        ):
            break

        action_ttt = random.choice(legal_p)

        # Apply action in both paths
        state_p_ttt = cast(
            TicTacToeState, tictactoe.apply_action(state_p_ttt, action_ttt)
        )
        state_d_ttt = cast(
            Dict[str, Any], tictactoe.apply_action(state_d_ttt, action_ttt)
        )

        assert_states_match(state_d_ttt, state_p_ttt)
        assert tictactoe.is_terminal(state_p_ttt) == tictactoe.is_terminal(state_d_ttt)
        assert tictactoe.get_reward(state_p_ttt, 0) == tictactoe.get_reward(
            state_d_ttt, 0
        )
        assert tictactoe.get_reward(state_p_ttt, 1) == tictactoe.get_reward(
            state_d_ttt, 1
        )

    # 2. Test RPS
    rps = RPSGame(n=3)
    state_p_rps = rps.get_initial_state()
    state_d_rps = state_p_rps.model_dump()

    for _ in range(100):
        legal_p_rps = rps.get_legal_actions(state_p_rps)
        legal_d_rps = rps.get_legal_actions(state_d_rps)
        assert legal_p_rps == legal_d_rps

        if (
            not legal_p_rps
            or rps.is_terminal(state_p_rps)
            or rps.is_terminal(state_d_rps)
        ):
            break

        action_rps = random.choice(legal_p_rps)

        # Apply action in both paths
        state_p_rps = cast(RPSState, rps.apply_action(state_p_rps, action_rps))
        state_d_rps = cast(Dict[str, Any], rps.apply_action(state_d_rps, action_rps))

        assert_states_match(state_d_rps, state_p_rps)
        assert rps.is_terminal(state_p_rps) == rps.is_terminal(state_d_rps)
        assert rps.get_reward(state_p_rps, 0) == rps.get_reward(state_d_rps, 0)
        assert rps.get_reward(state_p_rps, 1) == rps.get_reward(state_d_rps, 1)

    # 3. Test Cheater
    cheater = CheaterGame(seed=42)
    state_p_cheater = cheater.get_initial_state()
    state_d_cheater = state_p_cheater.model_dump()

    for _ in range(100):
        legal_p_cheater = cheater.get_legal_actions(state_p_cheater)
        legal_d_cheater = cheater.get_legal_actions(state_d_cheater)
        assert legal_p_cheater == legal_d_cheater

        if (
            not legal_p_cheater
            or cheater.is_terminal(state_p_cheater)
            or cheater.is_terminal(state_d_cheater)
        ):
            break

        action_cheater = random.choice(legal_p_cheater)

        # Apply action in both paths
        state_p_cheater = cast(
            CheaterState, cheater.apply_action(state_p_cheater, action_cheater)
        )
        state_d_cheater = cast(
            Dict[str, Any], cheater.apply_action(state_d_cheater, action_cheater)
        )

        assert_states_match(state_d_cheater, state_p_cheater)
        assert cheater.is_terminal(state_p_cheater) == cheater.is_terminal(
            state_d_cheater
        )
        assert cheater.get_reward(state_p_cheater, 0) == cheater.get_reward(
            state_d_cheater, 0
        )
        assert cheater.get_reward(state_p_cheater, 1) == cheater.get_reward(
            state_d_cheater, 1
        )
