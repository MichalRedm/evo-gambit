from typing import List, Tuple, Optional, Any, Dict, Union, cast
import random
from pydantic import Field
from .base import BaseGame, GameState


class CheaterState(GameState):
    """Specific state for the Cheater game."""

    hands: List[List[Tuple[int, int]]] = Field(
        default_factory=lambda: cast(List[List[Tuple[int, int]]], [[], []])
    )
    pile: List[Tuple[int, int]] = Field(default_factory=list)
    last_declaration: Optional[Tuple[int, int]] = None
    current_player: int = 0
    pending_check: bool = False
    winner: Optional[int] = None
    # For rendering/history
    last_move_player: Optional[int] = None
    last_true_card: Optional[Tuple[int, int]] = None


class CheaterGame(BaseGame[CheaterState]):
    """
    Implementation of the 'Cheater' card game.
    Rules:
    - 24 cards (Values 9-14, 4 Colors 0-3).
    - 2 players, 8 cards each.
    - Players must play a card with declared value >= previous declaration, or draw.
    - Opponent can check the played card.
    - If caught cheating, player takes top 3 cards from pile.
    - If wrongly checked, opponent takes top 3 cards from pile.
    - First to 0 cards wins.
    """

    def __init__(self, seed: Optional[int] = None, max_turns: int = 1000):
        if seed is not None:
            random.seed(seed)
        self.max_turns = max_turns

    def get_initial_state(self) -> CheaterState:
        deck = [(v, c) for v in range(9, 15) for c in range(4)]
        random.shuffle(deck)

        # 8 cards for each player, 8 discarded
        hand0 = sorted(deck[:8])
        hand1 = sorted(deck[8:16])

        return CheaterState(
            hands=[hand0, hand1],
            pile=[],
            last_declaration=None,
            current_player=random.randint(0, 1),
            pending_check=False,
            turn=0,
            history=[],
            metadata={"discarded": deck[16:]},
        )

    def get_legal_actions(
        self, state: Union[CheaterState, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        if isinstance(state, dict):
            if state.get("winner") is not None:
                return []

            if state.get("turn", 0) >= self.max_turns:
                return []

            if state.get("pending_check", False):
                return [
                    {"type": "respond", "check": True},
                    {"type": "respond", "check": False},
                ]

            player_id = state["current_player"]
            hand = state["hands"][player_id]

            actions: List[Dict[str, Any]] = []
            actions.append({"type": "draw"})

            last_decl = state.get("last_declaration")
            min_val = last_decl[0] if last_decl else 0
            possible_decl_values = range(max(9, min_val), 15)

            for true_card in hand:
                true_card_tuple = tuple(true_card)
                if len(hand) == 1 and true_card_tuple[0] < min_val:
                    continue

                for decl_val in possible_decl_values:
                    for decl_color in range(4):
                        actions.append(
                            {
                                "type": "put",
                                "card": true_card_tuple,
                                "declaration": (decl_val, decl_color),
                            }
                        )

            return actions

        assert isinstance(state, CheaterState)
        if state.winner is not None or state.turn >= self.max_turns:
            return []

        if state.pending_check:
            # Current player is the one who MUST respond to the previous move
            return [
                {"type": "respond", "check": True},
                {"type": "respond", "check": False},
            ]

        player_id = state.current_player
        hand = state.hands[player_id]

        actions = []

        # 1. Draw action
        actions.append({"type": "draw"})

        # 2. Put action
        min_val = state.last_declaration[0] if state.last_declaration else 0

        # Possible declarations: all card values in the deck that are >= min_val
        possible_decl_values = range(max(9, min_val), 15)

        for true_card in hand:
            # Optimization: If it's the last card, it MUST be valid (true_val >= min_val)
            if len(hand) == 1 and true_card[0] < min_val:
                # Cannot play this card as last card if it's illegal
                continue

            for decl_val in possible_decl_values:
                for decl_color in range(4):
                    actions.append(
                        {
                            "type": "put",
                            "card": true_card,
                            "declaration": (decl_val, decl_color),
                        }
                    )

        return actions

    def apply_action(
        self, state: Union[CheaterState, Dict[str, Any]], action: Dict[str, Any]
    ) -> Union[CheaterState, Dict[str, Any]]:
        if isinstance(state, dict):
            # Fast dict copying with card tuple normalization
            new_hands = [[tuple(c) for c in h] for h in state["hands"]]
            new_pile = [tuple(c) for c in state["pile"]]
            new_history = list(state.get("history", []))
            new_history.append(action)
            new_turn = state.get("turn", 0) + 1

            new_state_dict: Dict[str, Any] = {
                "hands": new_hands,
                "pile": new_pile,
                "last_declaration": tuple(state["last_declaration"])
                if state.get("last_declaration")
                else None,
                "current_player": state["current_player"],
                "pending_check": state.get("pending_check", False),
                "winner": state.get("winner", None),
                "last_move_player": state.get("last_move_player", None),
                "last_true_card": tuple(state["last_true_card"])
                if state.get("last_true_card")
                else None,
                "turn": new_turn,
                "history": new_history,
                "metadata": state.get("metadata", {}).copy()
                if state.get("metadata")
                else {},
            }

            if action["type"] == "draw":
                # Player draws top 3 cards from pile
                to_take = new_state_dict["pile"][-3:]
                # reverse because they are taken from top
                to_take.reverse()

                # Remove from pile
                new_state_dict["pile"] = new_state_dict["pile"][:-3]

                # Add to hand
                new_state_dict["hands"][state["current_player"]].extend(to_take)
                new_state_dict["hands"][state["current_player"]].sort()

                # Reset declaration
                new_state_dict["last_declaration"] = None
                new_state_dict["pending_check"] = False

                # Switch turn
                new_state_dict["current_player"] = 1 - state["current_player"]

            elif action["type"] == "put":
                true_card = tuple(action["card"])
                decl_card = tuple(action["declaration"])

                # Remove from hand
                new_state_dict["hands"][state["current_player"]].remove(true_card)

                # Add to pile
                new_state_dict["pile"].append(true_card)

                # Update declaration
                new_state_dict["last_declaration"] = decl_card
                new_state_dict["last_true_card"] = true_card
                new_state_dict["last_move_player"] = state["current_player"]

                # Move to check phase - the OTHER player responds
                new_state_dict["pending_check"] = True
                new_state_dict["current_player"] = 1 - state["current_player"]

            elif action["type"] == "respond":
                check = action["check"]
                player_id = state["current_player"]  # The one checking
                last_player_id = state.get("last_move_player")

                if last_player_id is None:
                    raise ValueError(
                        "last_move_player cannot be None during respond action"
                    )

                if check:
                    # Resolve check
                    last_true_card = (
                        tuple(state["last_true_card"])
                        if state.get("last_true_card")
                        else None
                    )
                    last_declaration = (
                        tuple(state["last_declaration"])
                        if state.get("last_declaration")
                        else None
                    )
                    is_cheat = last_true_card != last_declaration
                    to_take = new_state_dict["pile"][-3:]
                    to_take.reverse()
                    new_state_dict["pile"] = new_state_dict["pile"][:-3]

                    if is_cheat:
                        # Cheater takes cards
                        new_state_dict["hands"][last_player_id].extend(to_take)
                        new_state_dict["hands"][last_player_id].sort()
                    else:
                        # Checker takes cards
                        new_state_dict["hands"][player_id].extend(to_take)
                        new_state_dict["hands"][player_id].sort()

                    # Reset declaration after check
                    new_state_dict["last_declaration"] = None

                # After response (whether checked or not), check if someone won
                if len(new_state_dict["hands"][last_player_id]) == 0:
                    new_state_dict["winner"] = last_player_id
                elif len(new_state_dict["hands"][player_id]) == 0:
                    new_state_dict["winner"] = player_id

                # Turn moves to the one who responded
                new_state_dict["pending_check"] = False

            return new_state_dict

        assert isinstance(state, CheaterState)
        # Optimized manual copy for CheaterState object
        new_state_obj = CheaterState(
            hands=[list(h) for h in state.hands],
            pile=list(state.pile),
            last_declaration=state.last_declaration,
            current_player=state.current_player,
            pending_check=state.pending_check,
            winner=state.winner,
            last_move_player=state.last_move_player,
            last_true_card=state.last_true_card,
            turn=state.turn + 1,
            history=state.history + [action],
            metadata=state.metadata.copy() if state.metadata else {},
        )

        if action["type"] == "draw":
            # Player draws top 3 cards from pile
            to_take = new_state_obj.pile[-3:]
            # reverse because they are taken from top
            to_take.reverse()

            # Remove from pile
            new_state_obj.pile = new_state_obj.pile[:-3]

            # Add to hand
            new_state_obj.hands[state.current_player].extend(to_take)
            new_state_obj.hands[state.current_player].sort()

            # Reset declaration
            new_state_obj.last_declaration = None
            new_state_obj.pending_check = False

            # Switch turn
            new_state_obj.current_player = 1 - state.current_player

        elif action["type"] == "put":
            true_card = tuple(action["card"])
            decl_card = tuple(action["declaration"])

            # Remove from hand
            new_state_obj.hands[state.current_player].remove(true_card)

            # Add to pile
            new_state_obj.pile.append(true_card)

            # Update declaration
            new_state_obj.last_declaration = decl_card
            new_state_obj.last_true_card = true_card
            new_state_obj.last_move_player = state.current_player

            # Move to check phase - the OTHER player responds
            new_state_obj.pending_check = True
            new_state_obj.current_player = 1 - state.current_player

        elif action["type"] == "respond":
            check = action["check"]
            player_id = state.current_player  # The one checking
            last_player_id = state.last_move_player

            if last_player_id is None:
                raise ValueError(
                    "last_move_player cannot be None during respond action"
                )

            if check:
                # Resolve check
                is_cheat = state.last_true_card != state.last_declaration
                to_take = new_state_obj.pile[-3:]
                to_take.reverse()
                new_state_obj.pile = new_state_obj.pile[:-3]

                if is_cheat:
                    # Cheater takes cards
                    new_state_obj.hands[last_player_id].extend(to_take)
                    new_state_obj.hands[last_player_id].sort()
                else:
                    # Checker takes cards
                    new_state_obj.hands[player_id].extend(to_take)
                    new_state_obj.hands[player_id].sort()

                # Reset declaration after check
                new_state_obj.last_declaration = None

            # After response (whether checked or not), check if someone won
            if len(new_state_obj.hands[last_player_id]) == 0:
                new_state_obj.winner = last_player_id
            elif len(new_state_obj.hands[player_id]) == 0:
                new_state_obj.winner = player_id

            # Turn moves to the one who responded
            new_state_obj.pending_check = False

        return new_state_obj

    def is_terminal(self, state: Union[CheaterState, Dict[str, Any]]) -> bool:
        if isinstance(state, dict):
            return (
                state.get("winner") is not None
                or state.get("turn", 0) >= self.max_turns
            )
        return state.winner is not None or state.turn >= self.max_turns

    def get_reward(
        self, state: Union[CheaterState, Dict[str, Any]], player_id: int
    ) -> float:
        if isinstance(state, dict):
            winner = state.get("winner")
            if winner is not None:
                return 1.0 if winner == player_id else -1.0

            # If game ended due to turn limit, compare hand sizes
            if state.get("turn", 0) >= self.max_turns:
                h0 = len(state["hands"][0])
                h1 = len(state["hands"][1])
                if h0 < h1:
                    return 1.0 if player_id == 0 else -1.0
                elif h1 < h0:
                    return 1.0 if player_id == 1 else -1.0
                return 0.0
            return 0.0

        if state.winner is not None:
            return 1.0 if state.winner == player_id else -1.0

        # If game ended due to turn limit, compare hand sizes
        if state.turn >= self.max_turns:
            h0 = len(state.hands[0])
            h1 = len(state.hands[1])
            if h0 < h1:
                return 1.0 if player_id == 0 else -1.0
            elif h1 < h0:
                return 1.0 if player_id == 1 else -1.0
            return 0.0

        return 0.0

    def get_observation(
        self, state: Union[CheaterState, Dict[str, Any]], player_id: int
    ) -> dict:
        """Return a filtered dictionary of the state visible to a specific player."""
        if isinstance(state, dict):
            obs = {
                "hands": [list(h) for h in state["hands"]],
                "pile": list(state["pile"]),
                "last_declaration": state.get("last_declaration"),
                "current_player": state["current_player"],
                "pending_check": state.get("pending_check", False),
                "winner": state.get("winner"),
                "last_move_player": state.get("last_move_player"),
                "last_true_card": state.get("last_true_card"),
                "turn": state.get("turn", 0),
                "history": list(state.get("history", [])),
                "metadata": state.get("metadata", {}).copy(),
            }
        else:
            obs = state.model_dump()

        opp_id = 1 - player_id
        # Mask opponent's hand
        obs["hands"][opp_id] = []  # Empty list or a list of placeholder tuples

        # Mask the true card of the last move if we are the one who needs to check it
        if obs.get("pending_check") and obs.get("current_player") == player_id:
            obs["last_true_card"] = None

        # Mask metadata (contains discarded cards)
        obs["metadata"] = {}

        return obs

    def get_simulation_state(self, observation: dict) -> CheaterState:
        """Reconstruct a full GameState object from an observation dictionary."""
        # AI must fill 'hands' and 'last_true_card' if it wants to simulate checks.
        return CheaterState.model_validate(observation)

    def get_rules(self) -> str:
        """Return a string describing the rules of the game and state structure."""
        return (
            f"Cheater Game (Card-based Bluffing):\n"
            f"- Goal: Empty your hand (8 cards initially, 24 total in deck).\n"
            f"- Cards: (Value 9-14, Suit 0-3). Value 11=J, 12=Q, 13=K, 14=A.\n"
            f"- Play: Declare a card value >= the last declaration. You can lie about your card!\n"
            f"- Action Types:\n"
            f"  * 'draw': Take 3 cards from the pile and reset declaration.\n"
            f"  * 'put': Play a 'true_card' and declare a 'declaration' (value, suit).\n"
            f"  * 'respond': If opponent played, you must choose 'check': True or False.\n"
            f"- Resolution:\n"
            f"  * If you 'check' and they lied, they take 3 cards. If they were honest, YOU take 3 cards.\n"
            f"- Termination: Game ends at {self.max_turns} turns. Player with fewer cards wins.\n\n"
            "Observation Dictionary Structure:\n"
            "- 'hands': list of 2 lists of card tuples (value, suit). Opponent hand is masked as [].\n"
            "- 'pile': list of card tuples currently in the pile.\n"
            "- 'last_declaration': tuple (value, suit) or None.\n"
            "- 'pending_check': bool. If True, you MUST use a 'respond' action.\n"
            "- 'last_true_card': tuple or None. Masked as None if you need to check it.\n"
            "- 'turn': current turn number.\n"
        )

    def render(self, state: CheaterState, viewer_id: Optional[int] = None) -> str:
        res = []
        res.append(f"Turn: {state.turn}")
        res.append(f"Current Player: {state.current_player}")
        res.append(f"Pile Size: {len(state.pile)}")
        if state.last_declaration:
            res.append(f"Last Declaration: {self._card_to_str(state.last_declaration)}")
        else:
            res.append("Last Declaration: None (Pile Reset)")

        if state.pending_check:
            res.append("Status: Awaiting Check/NoCheck from opponent.")

        for i in range(2):
            hand_str = ", ".join([self._card_to_str(c) for c in state.hands[i]])
            prefix = " (YOU)" if i == state.current_player else ""
            res.append(
                f"Player {i}{prefix} Hand ({len(state.hands[i])} cards): [{hand_str}]"
            )

        if state.winner is not None:
            res.append(f"WINNER: Player {state.winner}")

        return "\n".join(res)

    def _card_to_str(self, card: Tuple[int, int]) -> str:
        vals = {11: "J", 12: "Q", 13: "K", 14: "A"}
        v = vals.get(card[0], str(card[0]))
        suits = {0: "♠", 1: "♥", 2: "♦", 3: "♣"}
        s = suits.get(card[1], str(card[1]))
        return f"{v}{s}"
