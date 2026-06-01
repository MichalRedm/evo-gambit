import random
import sys
import time
from typing import Any, List, Dict, Tuple, Callable
from loguru import logger
from .engine import StrategyCandidate, EloEvaluator, RandomCandidate, HallOfFame
from .proxy import StrategyTimeout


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
        from evo_gambit.language.factory import get_language_plugin

        plugin0 = get_language_plugin(getattr(p0, "language", "python"))
        plugin1 = get_language_plugin(getattr(p1, "language", "python"))

        try:
            process0 = plugin0.spawn_match_process(p0.code, self.game)
        except Exception as e:
            logger.error(f"Failed to spawn match process for P0: {e}")
            return 0.0

        try:
            process1 = plugin1.spawn_match_process(p1.code, self.game)
        except Exception as e:
            logger.error(f"Failed to spawn match process for P1: {e}")
            process0.close()
            return 1.0

        # Initialize match memory
        mem0: Dict[str, Any] = {}
        mem1: Dict[str, Any] = {}

        try:
            state = self.game.get_initial_state()
            while not self.game.is_terminal(state):
                moves = self.game.get_legal_actions(state)
                if not moves:
                    break

                current_player_idx = state.turn % 2
                obs_dict = self.game.get_observation(state, current_player_idx)

                current_process = process0 if current_player_idx == 0 else process1
                current_mem = mem0 if current_player_idx == 0 else mem1

                try:
                    best_move = current_process.get_action(
                        observation=obs_dict,
                        legal_actions=moves,
                        memory=current_mem,
                        time_limit_ms=int(self.time_limit * 1000),
                    )
                except Exception as e:
                    logger.error(
                        f"Failed to get action from P{current_player_idx}: {e}"
                    )
                    import random

                    best_move = random.choice(moves)

                if best_move not in moves:
                    import random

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
        finally:
            process0.close()
            process1.close()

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
