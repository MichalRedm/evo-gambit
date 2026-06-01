from typing import List, Optional, Dict, Union, Any
from pydantic import Field
from .base import BaseGame, GameState


class RPSState(GameState):
    """Specific state for the Deck-based Rock-Paper-Scissors game."""

    n: int
    decks: List[Dict[str, int]] = Field(
        default_factory=lambda: [
            {"rock": 0, "paper": 0, "scissors": 0},
            {"rock": 0, "paper": 0, "scissors": 0},
        ]
    )
    scores: List[int] = Field(default_factory=lambda: [0, 0])
    current_player: int = 0
    pending_move: Optional[str] = None
    round_number: int = 0
    winner: Optional[int] = None


class RPSGame(BaseGame[RPSState]):
    """
    Implementation of the 'Deck-based Rock-Paper-Scissors' game.
    Rules:
    - Players have n Rocks, n Papers, n Scissors.
    - 3n rounds in total.
    - Simultaneous moves (modeled as two-step turns).
    """

    def __init__(self, n: int = 3):
        self.n = n

    def get_initial_state(self) -> RPSState:
        return RPSState(
            n=self.n,
            decks=[
                {"rock": self.n, "paper": self.n, "scissors": self.n},
                {"rock": self.n, "paper": self.n, "scissors": self.n},
            ],
            scores=[0, 0],
            current_player=0,
            pending_move=None,
            round_number=1,
            turn=0,
            history=[],
        )

    def get_legal_actions(self, state: Union[RPSState, Dict[str, Any]]) -> List[str]:
        if isinstance(state, dict):
            if state.get("winner") is not None:
                return []
            deck = state["decks"][state["current_player"]]
            return [move for move, count in deck.items() if count > 0]

        assert isinstance(state, RPSState)
        if state.winner is not None:
            return []

        deck = state.decks[state.current_player]
        actions = [move for move, count in deck.items() if count > 0]
        return actions

    def apply_action(
        self, state: Union[RPSState, Dict[str, Any]], action: str
    ) -> Union[RPSState, Dict[str, Any]]:
        if isinstance(state, dict):
            # Fast dict copying
            new_decks = [
                {"rock": d["rock"], "paper": d["paper"], "scissors": d["scissors"]}
                for d in state["decks"]
            ]
            new_scores = list(state["scores"])
            new_history = list(state.get("history", []))
            new_history.append({"player": state["current_player"], "move": action})
            new_turn = state.get("turn", 0) + 1

            # Decrement count in new_decks
            new_decks[state["current_player"]][action] -= 1

            new_state_dict: Dict[str, Any] = {
                "n": state["n"],
                "decks": new_decks,
                "scores": new_scores,
                "current_player": state["current_player"],
                "pending_move": state.get("pending_move", None),
                "round_number": state["round_number"],
                "winner": state.get("winner", None),
                "turn": new_turn,
                "history": new_history,
                "metadata": state.get("metadata", {}),
            }

            if state.get("pending_move") is None:
                new_state_dict["pending_move"] = action
                new_state_dict["current_player"] = 1 - state["current_player"]
            else:
                p0_move = (
                    str(state["pending_move"])
                    if state["current_player"] == 1
                    else action
                )
                p1_move = (
                    action
                    if state["current_player"] == 1
                    else str(state["pending_move"])
                )

                result = self._resolve_round(p0_move, p1_move)
                if result == 1:
                    new_state_dict["scores"][0] += 1
                    new_state_dict["scores"][1] -= 1
                elif result == -1:
                    new_state_dict["scores"][0] -= 1
                    new_state_dict["scores"][1] += 1

                new_state_dict["pending_move"] = None
                new_state_dict["round_number"] += 1

                if new_state_dict["round_number"] > 3 * state["n"]:
                    if new_state_dict["scores"][0] > new_state_dict["scores"][1]:
                        new_state_dict["winner"] = 0
                    elif new_state_dict["scores"][1] > new_state_dict["scores"][0]:
                        new_state_dict["winner"] = 1
                    else:
                        new_state_dict["winner"] = -1
                else:
                    new_state_dict["current_player"] = (
                        new_state_dict["round_number"] + 1
                    ) % 2

            return new_state_dict

        assert isinstance(state, RPSState)
        new_state_obj = state.model_copy(deep=True)
        new_state_obj.history.append({"player": state.current_player, "move": action})
        new_state_obj.turn += 1

        # Decrement card count
        new_state_obj.decks[state.current_player][action] -= 1

        if state.pending_move is None:
            # First player of the round moved
            new_state_obj.pending_move = action
            new_state_obj.current_player = 1 - state.current_player
        else:
            # Second player of the round moved, resolve round
            p0_move = state.pending_move if state.current_player == 1 else action
            p1_move = action if state.current_player == 1 else state.pending_move

            result = self._resolve_round(p0_move, p1_move)
            if result == 1:  # P0 wins
                new_state_obj.scores[0] += 1
                new_state_obj.scores[1] -= 1
            elif result == -1:  # P1 wins
                new_state_obj.scores[0] -= 1
                new_state_obj.scores[1] += 1

            new_state_obj.pending_move = None
            new_state_obj.round_number += 1

            # Check if game is over
            if new_state_obj.round_number > 3 * state.n:
                if new_state_obj.scores[0] > new_state_obj.scores[1]:
                    new_state_obj.winner = 0
                elif new_state_obj.scores[1] > new_state_obj.scores[0]:
                    new_state_obj.winner = 1
                else:
                    new_state_obj.winner = -1  # Tie
            else:
                # Alternate who goes first every round to ensure fairness
                new_state_obj.current_player = (new_state_obj.round_number + 1) % 2

        return new_state_obj

    def _resolve_round(self, move0: str, move1: str) -> int:
        if move0 == move1:
            return 0

        outcomes = {
            ("rock", "scissors"): 1,
            ("scissors", "paper"): 1,
            ("paper", "rock"): 1,
            ("scissors", "rock"): -1,
            ("paper", "scissors"): -1,
            ("rock", "paper"): -1,
        }
        return outcomes[(move0, move1)]

    def is_terminal(self, state: Union[RPSState, Dict[str, Any]]) -> bool:
        if isinstance(state, dict):
            return state.get("winner") is not None
        return state.winner is not None

    def get_reward(
        self, state: Union[RPSState, Dict[str, Any]], player_id: int
    ) -> float:
        if isinstance(state, dict):
            winner = state.get("winner")
            if winner is None:
                return 0.0
            if winner == -1:
                return 0.0
            return 1.0 if winner == player_id else -1.0

        if state.winner is None:
            return 0.0
        if state.winner == -1:
            return 0.0
        return 1.0 if state.winner == player_id else -1.0

    def get_observation(
        self, state: Union[RPSState, Dict[str, Any]], player_id: int
    ) -> dict:
        """Return a filtered dictionary of the state visible to a specific player."""
        if isinstance(state, dict):
            obs = {
                "n": state["n"],
                "decks": [dict(d) for d in state["decks"]],
                "scores": list(state["scores"]),
                "current_player": state["current_player"],
                "pending_move": state.get("pending_move"),
                "round_number": state["round_number"],
                "winner": state.get("winner"),
                "turn": state.get("turn"),
                "history": list(state.get("history", [])),
                "metadata": dict(state.get("metadata", {})),
            }
        else:
            obs = state.model_dump()

        opp_id = 1 - player_id
        # Mask opponent's deck: AI must reconstruct this from history if it wants to simulate
        obs["decks"][opp_id] = {"rock": -1, "paper": -1, "scissors": -1}

        # Hide pending move if it belongs to the opponent (i.e. it is currently our turn to respond)
        if (
            obs.get("pending_move") is not None
            and obs.get("current_player") == player_id
        ):
            obs["pending_move"] = "HIDDEN"

        return obs

    def get_simulation_state(self, observation: dict) -> RPSState:
        """Reconstruct a full GameState object from an observation dictionary."""
        # The AI is responsible for patching the 'HIDDEN' and '-1' values before simulation.
        return RPSState.model_validate(observation)

    def get_rules(self) -> str:
        """Return a string describing the rules of the game and state structure."""
        return (
            "Rock Paper Scissors (Deck-based):\n"
            "- Classic game played over multiple rounds (3*n rounds total).\n"
            "- Actions: 'rock', 'paper', 'scissors'.\n"
            "- Rock beats Scissors, Scissors beats Paper, Paper beats Rock.\n"
            "- Each player starts with a deck of n cards of each type.\n"
            "- Scores are tracked: +1 for win, -1 for loss, 0 for draw.\n\n"
            "Observation Dictionary Structure:\n"
            "- 'decks': list of 2 dicts, e.g., [{'rock': 2, 'paper': 3, 'scissors': 1}, ...]\n"
            "  (Opponent deck counts are hidden/masked as -1)\n"
            "- 'scores': list of 2 integers (your score and opponent score)\n"
            "- 'round_number': current round index\n"
            "- 'pending_move': 'HIDDEN' or None. If 'HIDDEN', the opponent has already moved.\n"
            "- 'history': list of all moves made so far: [{'player': 0, 'move': 'rock'}, ...]\n"
        )

    def render(self, state: RPSState, viewer_id: Optional[int] = None) -> str:
        res = []
        res.append(f"Round: {state.round_number}/{3 * state.n}")
        res.append(f"Score: P0: {state.scores[0]}, P1: {state.scores[1]}")

        if viewer_id is not None:
            my_deck = state.decks[viewer_id]
            res.append(
                f"Your Deck (P{viewer_id}): Rock: {my_deck['rock']}, Paper: {my_deck['paper']}, Scissors: {my_deck['scissors']}"
            )

            opp_id = 1 - viewer_id
            opp_deck = state.decks[opp_id]
            res.append(
                f"Opponent Deck (P{opp_id}): Rock: {opp_deck['rock']}, Paper: {opp_deck['paper']}, Scissors: {opp_deck['scissors']}"
            )
        else:
            for i in range(2):
                d = state.decks[i]
                res.append(
                    f"P{i} Deck: Rock: {d['rock']}, Paper: {d['paper']}, Scissors: {d['scissors']}"
                )

        if state.pending_move is not None:
            if viewer_id == state.current_player:
                res.append("Status: Opponent has made their move. Your turn.")
            elif viewer_id == (1 - state.current_player):
                res.append("Status: You have made your move. Waiting for opponent.")
            else:
                res.append("Status: One player has made their move.")
        else:
            res.append(
                f"Status: Waiting for P{state.current_player} to start the round."
            )

        if state.winner is not None:
            if state.winner == -1:
                res.append("GAME OVER: Draw!")
            else:
                res.append(f"GAME OVER: P{state.winner} WINS!")

        return "\n".join(res)
