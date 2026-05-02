from src.evo_gambit.game.base import GameState
from src.evo_gambit.llm.base import LLMResponse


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
