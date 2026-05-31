import pytest
from fastapi.testclient import TestClient
from evo_gambit.api import app, GAMES_MAP

client = TestClient(app)


def test_get_games():
    """Test retrieving game definitions."""
    response = client.get("/api/games")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 3
    keys = [g["key"] for g in data]
    assert "tictactoe" in keys
    assert "rps" in keys
    assert "cheater" in keys


def test_get_strategies():
    """Test scanning and listing strategies for an existing game."""
    response = client.get("/api/strategies/tictactoe")
    assert response.status_code == 200
    data = response.json()
    # At least the random baseline anchor should always be returned
    assert len(data) >= 1
    assert data[-1]["path"] == "random"
    assert data[-1]["archetype"] == "Random Player"


def test_invalid_game_strategies():
    """Test listing strategies for an invalid game key yields 400."""
    response = client.get("/api/strategies/invalid_game")
    assert response.status_code == 400


def test_session_lifecycle():
    """Test creating a game session, playing action steps, and completing turns."""
    # 1. Create a session for Tic-Tac-Toe
    req = {
        "game_key": "tictactoe",
        "opponent_type": "random",
        "player_id": 0  # Human is player 0 (goes first)
    }
    response = client.post("/api/session/create", json=req)
    assert response.status_code == 200
    res_data = response.json()
    assert "token" in res_data
    token = res_data["token"]

    # 2. Get active session state
    response = client.get(f"/api/session/{token}")
    assert response.status_code == 200
    sess_data = response.json()
    assert sess_data["game_key"] == "tictactoe"
    assert sess_data["is_human_turn"] is True
    assert len(sess_data["legal_actions"]) == 81
    assert sess_data["is_terminal"] is False

    # 3. Apply a valid legal move (index 40, middle cell)
    action_req = {"action": 40}
    response = client.post(f"/api/session/{token}/action", json=action_req)
    assert response.status_code == 200
    updated_data = response.json()
    
    # Human plays move 40. Then AI automatically responds.
    # Therefore, turn count should increase by 2 (human + AI response)
    assert updated_data["turn"] == 2
    assert updated_data["is_human_turn"] is True
    assert 40 not in updated_data["legal_actions"]
    assert len(updated_data["history_log"]) >= 3  # Start, Human play, AI play


def test_illegal_session_action():
    """Test playing an illegal move returns a 400 error."""
    # Create session
    req = {
        "game_key": "tictactoe",
        "opponent_type": "random",
        "player_id": 0
    }
    response = client.post("/api/session/create", json=req)
    token = response.json()["token"]

    # Apply invalid move (e.g. index 99 which is out-of-bounds for 9x9 grid)
    action_req = {"action": 99}
    response = client.post(f"/api/session/{token}/action", json=action_req)
    assert response.status_code == 400
