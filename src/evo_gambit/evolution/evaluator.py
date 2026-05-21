import random
import math
import sys
import time
from typing import Any, List, Dict, Tuple, Callable
from loguru import logger
from .decision import Decision
from .engine import StrategyCandidate, EloEvaluator, RandomCandidate, HallOfFame


class StrategyTimeout(BaseException):
    """Custom exception raised when a strategy's action selection times out."""

    pass


class GameProxy:
    """
    A proxy for the game engine that automatically converts
    dictionary-based states (from LLM code) into rich GameState objects.
    Optimized for dictionary-based zero-overhead fast paths.
    """

    def __init__(self, game: Any):
        self.game = game

    def _ensure_obj(self, state: Any) -> Any:
        if isinstance(state, dict):
            return self.game.get_simulation_state(state)
        return state

    def get_legal_actions(self, state: Any) -> List[Any]:
        if isinstance(state, dict):
            try:
                return self.game.get_legal_actions(state)
            except Exception:
                pass
        return self.game.get_legal_actions(self._ensure_obj(state))

    def apply_action(self, state: Any, action: Any) -> Dict[str, Any]:
        # Returns a dict to keep the interface consistent for the LLM
        if isinstance(state, dict):
            try:
                new_state = self.game.apply_action(state, action)
                if isinstance(new_state, dict):
                    return new_state
                return new_state.model_dump()
            except Exception:
                pass
        new_state = self.game.apply_action(self._ensure_obj(state), action)
        return new_state.model_dump()

    def is_terminal(self, state: Any) -> bool:
        if isinstance(state, dict):
            try:
                return self.game.is_terminal(state)
            except Exception:
                pass
        return self.game.is_terminal(self._ensure_obj(state))

    def get_reward(self, state: Any, player_id: int) -> float:
        if isinstance(state, dict):
            try:
                return self.game.get_reward(state, player_id)
            except Exception:
                pass
        return self.game.get_reward(self._ensure_obj(state), player_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.game, name)


class StrategyEvaluator:
    """
    Handles the evaluation of strategies by playing matches and updating Elo ratings.
    """

    def __init__(
        self,
        game: Any,
        elo_k_factor: float = 32.0,
        anchor_elo: float = 1200.0,
        num_matches_pop: int = 4,
        num_matches_hof: int = 4,
        num_matches_anchor: int = 2,
        time_limit: float = 0.1,
    ):
        self.game = game
        self.elo_evaluator = EloEvaluator(k_factor=elo_k_factor)
        self.anchor = RandomCandidate(elo=anchor_elo)
        self.num_matches_pop = num_matches_pop
        self.num_matches_hof = num_matches_hof
        self.num_matches_anchor = num_matches_anchor
        self.time_limit = time_limit

    def execute_with_timeout(
        self, func: Callable[..., Any], args: Tuple[Any, ...], timeout_seconds: float
    ) -> Any:
        """
        Executes a function with a wall-clock time limit using sys.settrace.
        """
        start_time = time.time()

        def trace_lines(frame: Any, event: str, arg: Any) -> Callable[..., Any]:
            if event == "line":
                if time.time() - start_time > timeout_seconds:
                    raise StrategyTimeout("Execution timed out")
            return trace_lines

        original_trace = sys.gettrace()
        try:
            sys.settrace(trace_lines)
            return func(*args)
        finally:
            sys.settrace(original_trace)

    def play_match(
        self,
        p0: StrategyCandidate,
        p1: StrategyCandidate,
    ) -> float:
        """Plays a single match between two strategies and returns the score for p0."""
        env0 = {"math": math, "random": random}
        env1 = {"math": math, "random": random}
        game_proxy = GameProxy(self.game)

        # Initialize match memory
        mem0: Dict[str, Any] = {}
        mem1: Dict[str, Any] = {}

        try:
            exec(p0.code, env0)
            select0 = env0.get("select_action") or env0.get("score_cell")
        except Exception as e:
            logger.error(f"Failed to compile P0 code: {e}")
            return 0.0

        try:
            exec(p1.code, env1)
            select1 = env1.get("select_action") or env1.get("score_cell")
        except Exception as e:
            logger.error(f"Failed to compile P1 code: {e}")
            return 1.0

        try:
            state = self.game.get_initial_state()
            while not self.game.is_terminal(state):
                moves = self.game.get_legal_actions(state)
                if not moves:
                    break

                current_player_idx = state.turn % 2
                obs_dict = self.game.get_observation(state, current_player_idx)

                current_select = select0 if current_player_idx == 0 else select1
                current_mem = mem0 if current_player_idx == 0 else mem1

                decision = Decision(moves)
                try:
                    if current_select:
                        self.execute_with_timeout(
                            current_select,
                            (obs_dict, moves, game_proxy, decision, current_mem),
                            self.time_limit,
                        )
                    best_move = decision.get()
                except (StrategyTimeout, TimeoutError, Exception):
                    # Use whatever was set in decision (initialized to random move)
                    best_move = decision.get()

                if best_move not in moves:
                    best_move = random.choice(moves)

                state = self.game.apply_action(state, best_move)

            reward = self.game.get_reward(state, 0)
            if reward > 0:
                return 1.0
            elif reward < 0:
                return 0.0
            else:
                return 0.5
        except Exception as e:
            logger.error(f"Match execution error: {e}")
            return 0.0

    def evaluate_individual(
        self,
        individual: StrategyCandidate,
        population: List[StrategyCandidate],
        hof: HallOfFame,
    ):
        """Evaluates an individual by playing matches against Population, HoF, and Anchor."""
        # 1. Matches against population
        pop_opponents = random.sample(
            population, min(self.num_matches_pop, len(population))
        )
        for opp in pop_opponents:
            if opp == individual:
                continue
            score = self.play_match(individual, opp)
            self.elo_evaluator.update_ratings(individual, opp, score)

        # 2. Matches against Hall of Fame
        hof_opponents = hof.sample(self.num_matches_hof)
        for opp in hof_opponents:
            score = self.play_match(individual, opp)
            self.elo_evaluator.update_ratings(individual, opp, score)

        # 3. Matches against Anchor
        for _ in range(self.num_matches_anchor):
            score = self.play_match(individual, self.anchor)
            self.elo_evaluator.update_ratings(
                individual, self.anchor, score, update_b=False
            )

        individual.fitness.valid = True
