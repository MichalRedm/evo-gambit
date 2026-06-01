import math
import random
import sys
from typing import Any, Dict, List, Callable

from evo_gambit.game.base import BaseGame
from evo_gambit.evolution.proxy import GameProxy, StrategyTimeout
from evo_gambit.evolution.decision import Decision
from evo_gambit.language.base import LanguagePlugin, MatchProcess, BaseValidator


class PythonMatchProcess(MatchProcess):
    def __init__(self, select_action_func: Callable, game: BaseGame):
        self.select_action = select_action_func
        self.game_proxy = GameProxy(game)

    def _execute_with_timeout(
        self, func: Callable, args: tuple, time_limit: float
    ) -> Any:
        def trace_lines(frame, event, arg):
            if event == "line":
                import time

                if time.time() - start_time > time_limit:
                    raise StrategyTimeout()
            return trace_lines

        start_time = __import__("time").time()
        original_trace = sys.gettrace()
        try:
            sys.settrace(trace_lines)
            return func(*args)
        finally:
            sys.settrace(original_trace)

    def get_action(
        self,
        observation: Dict[str, Any],
        legal_actions: List[Any],
        memory: Dict[str, Any],
        time_limit_ms: int,
    ) -> Any:
        decision = Decision(legal_actions)
        try:
            if self.select_action is not None:
                self._execute_with_timeout(
                    self.select_action,
                    (observation, legal_actions, self.game_proxy, decision, memory),
                    time_limit_ms / 1000.0,
                )
        except (StrategyTimeout, TimeoutError, Exception):
            pass

        best_move = decision.get()
        if best_move not in legal_actions:
            best_move = random.choice(legal_actions)
        return best_move

    def close(self):
        pass


class PythonPlugin(LanguagePlugin):
    def spawn_match_process(self, code: str, game: BaseGame) -> MatchProcess:
        env: Dict[str, Any] = {"math": math, "random": random}
        exec(code, env)
        select_action = env.get("select_action") or env.get("score_cell")
        if not callable(select_action):
            raise RuntimeError("Strategy code must define a 'select_action' function.")
        return PythonMatchProcess(select_action, game)

    def get_validator(self, game: BaseGame, time_limit: float) -> BaseValidator:
        from evo_gambit.evolution.validator import StrategyValidator

        return StrategyValidator(game=game, time_limit=time_limit)
