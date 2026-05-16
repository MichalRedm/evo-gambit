import asyncio
import random
import math
import copy
import sys
import time
from typing import List
from .decision import Decision


class Fitness:
    def __init__(self, values=(0.0,)):
        self.values = values
        self.valid = False


class StrategyCandidate:
    def __init__(self, code: str):
        self.code = code
        self.fitness = Fitness()
        self.source_code = code

    def __str__(self):
        return self.code


class RandomCandidate(StrategyCandidate):
    """A fixed strategy that picks random actions, used as a baseline anchor."""

    def __init__(self, elo=1200.0):
        super().__init__(
            "def select_action(observation, legal_actions, engine, decision, memory): import random; return random.choice(legal_actions)"
        )
        self.fitness.values = (float(elo),)
        self.fitness.valid = True


class EloEvaluator:
    def __init__(self, k_factor: float = 32.0):
        self.k_factor = k_factor

    def get_expected_score(self, r_a: float, r_b: float) -> float:
        return 1 / (1 + 10 ** ((r_b - r_a) / 400))

    def update_ratings(
        self,
        ind_a: StrategyCandidate,
        ind_b: StrategyCandidate,
        score_a: float,
        update_b: bool = True,
    ):
        r_a = ind_a.fitness.values[0]
        r_b = ind_b.fitness.values[0]

        e_a = self.get_expected_score(r_a, r_b)

        new_r_a = r_a + self.k_factor * (score_a - e_a)
        ind_a.fitness.values = (new_r_a,)

        if update_b:
            new_r_b = r_b + self.k_factor * ((1.0 - score_a) - (1.0 - e_a))
            ind_b.fitness.values = (new_r_b,)


class HallOfFame:
    def __init__(self, max_size: int = 20, num_all_time: int = 5):
        self.max_size = max_size
        self.num_all_time = num_all_time
        self.members: List[StrategyCandidate] = []

    def add(self, individual: StrategyCandidate):
        # Deep copy to freeze the state and code
        new_member = copy.deepcopy(individual)
        new_member.fitness.valid = True
        self.members.append(new_member)
        self._limit_size()

    def _limit_size(self):
        if len(self.members) <= self.max_size:
            return

        # Sort by Elo to identify all-time best
        self.members.sort(key=lambda x: x.fitness.values[0], reverse=True)
        top_members = self.members[: self.num_all_time]
        others = self.members[self.num_all_time :]

        # Keep the best among others to maintain a high-quality archive
        others.sort(key=lambda x: x.fitness.values[0], reverse=True)
        self.members = top_members + others[: (self.max_size - self.num_all_time)]

    def sample(self, k: int = 1) -> List[StrategyCandidate]:
        if not self.members:
            return []
        return random.sample(self.members, min(k, len(self.members)))


class GameProxy:
    """
    A proxy for the game engine that automatically converts
    dictionary-based states (from LLM code) into rich GameState objects.
    """

    def __init__(self, game):
        self.game = game

    def _ensure_obj(self, state):
        if isinstance(state, dict):
            return self.game.get_simulation_state(state)
        return state

    def get_legal_actions(self, state):
        return self.game.get_legal_actions(self._ensure_obj(state))

    def apply_action(self, state, action):
        # Returns a dict to keep the interface consistent for the LLM
        new_state = self.game.apply_action(self._ensure_obj(state), action)
        return new_state.model_dump()

    def is_terminal(self, state):
        return self.game.is_terminal(self._ensure_obj(state))

    def get_reward(self, state, player_id):
        return self.game.get_reward(self._ensure_obj(state), player_id)

    def __getattr__(self, name):
        return getattr(self.game, name)


class EvolutionEngine:
    def __init__(
        self,
        game,
        operators,
        population_size: int = 10,
        elo_k_factor: float = 32.0,
        anchor_elo: float = 1200.0,
        hof_max_size: int = 20,
        hof_num_all_time: int = 5,
        num_matches_pop: int = 4,
        num_matches_hof: int = 4,
        num_matches_anchor: int = 2,
        time_limit: float = 0.1,
    ):
        self.game = game
        self.operators = operators
        self.population_size = population_size
        self.time_limit = time_limit

        # Evaluation parameters
        self.num_matches_pop = num_matches_pop
        self.num_matches_hof = num_matches_hof
        self.num_matches_anchor = num_matches_anchor

        self.elo_evaluator = EloEvaluator(k_factor=elo_k_factor)
        self.hof = HallOfFame(max_size=hof_max_size, num_all_time=hof_num_all_time)
        self.anchor = RandomCandidate(elo=anchor_elo)

        self.population: List[StrategyCandidate] = []
        self._initial_evaluated = False

    async def evolve(self, gens: int, initial_population=None, progress=None):
        """Runs the evolutionary loop for a specified number of generations."""
        population = initial_population
        for g in range(gens):
            desc = f"Generation {g + 1}/{gens}"
            if progress:
                progress.add_task(description=desc, total=None)
            else:
                print(desc)
            population = await self.evolve_generation(population)
        return population

    def _tournament_selection(
        self, population: List[StrategyCandidate], k: int = 3
    ) -> List[StrategyCandidate]:
        selected = []
        if not population:
            return []
        for _ in range(len(population)):
            participants = random.sample(population, min(k, len(population)))
            winner = max(participants, key=lambda ind: ind.fitness.values[0])
            selected.append(StrategyCandidate(winner.code))
        return selected

    def execute_with_timeout(self, func, args, timeout_seconds):
        """
        Executes a function with a wall-clock time limit using sys.settrace.
        Note: This is a best-effort termination that raises TimeoutError from within the trace.
        """
        start_time = time.time()

        def trace_lines(frame, event, arg):
            if event == "line":
                if time.time() - start_time > timeout_seconds:
                    raise TimeoutError("Execution timed out")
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
        mem0 = {}
        mem1 = {}

        try:
            exec(p0.code, env0)
            select0 = env0.get("select_action") or env0.get("score_cell")
        except Exception:
            return 0.0

        try:
            exec(p1.code, env1)
            select1 = env1.get("select_action") or env1.get("score_cell")
        except Exception:
            return 1.0

        try:
            state = self.game.get_initial_state()
            while not self.game.is_terminal(state):
                moves = self.game.get_legal_actions(state)
                if not moves:
                    break

                current_player_idx = state.turn % 2
                # Get filtered observation instead of full state
                obs_dict = self.game.get_observation(state, current_player_idx)

                current_select = select0 if current_player_idx == 0 else select1
                current_mem = mem0 if current_player_idx == 0 else mem1

                decision = Decision(moves)
                try:
                    # Pass observation, moves, engine, decision, AND memory
                    self.execute_with_timeout(
                        current_select,
                        (obs_dict, moves, game_proxy, decision, current_mem),
                        self.time_limit,
                    )
                    best_move = decision.get()
                except (TimeoutError, Exception):
                    # Use whatever was set in decision (initialized to random move)
                    best_move = decision.get()

                # Safety fallback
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
        except Exception:
            return 0.0

    def evaluate_individual(self, individual: StrategyCandidate):
        """Evaluates an individual by playing matches against Population, HoF, and Anchor."""
        # 1. Matches against population
        pop_opponents = random.sample(
            self.population, min(self.num_matches_pop, len(self.population))
        )
        for opp in pop_opponents:
            if opp == individual:
                continue
            score = self.play_match(individual, opp)
            self.elo_evaluator.update_ratings(individual, opp, score)

        # 2. Matches against Hall of Fame
        hof_opponents = self.hof.sample(self.num_matches_hof)
        for opp in hof_opponents:
            score = self.play_match(individual, opp)
            # We update both, but HoF is code-frozen, its Elo evolves to reflect current pop strength
            self.elo_evaluator.update_ratings(individual, opp, score)

        # 3. Matches against Anchor
        for _ in range(self.num_matches_anchor):
            score = self.play_match(individual, self.anchor)
            # Anchor Elo is FIXED
            self.elo_evaluator.update_ratings(
                individual, self.anchor, score, update_b=False
            )

        individual.fitness.valid = True

    async def evolve_generation(
        self, initial_population: List[StrategyCandidate] = None
    ):
        if initial_population is not None:
            self.population = initial_population
            # Initialize Elos for initial population if not set
            for ind in self.population:
                if ind.fitness.values == (0.0,):
                    ind.fitness.values = (self.anchor.fitness.values[0],)

        # 1. Selection
        if not self._initial_evaluated:
            for ind in self.population:
                self.evaluate_individual(ind)
            self._initial_evaluated = True

        offspring_seeds = self._tournament_selection(self.population)
        new_population_tasks = []

        # 2. Variation
        for i in range(0, len(offspring_seeds), 2):
            p1 = offspring_seeds[i]
            if i + 1 < len(offspring_seeds):
                p2 = offspring_seeds[i + 1]
                if random.random() < 0.6:

                    async def cross(a, b):
                        return StrategyCandidate(await self.operators.crossover(a, b))

                    new_population_tasks.extend([cross(p1, p2), cross(p2, p1)])
                else:

                    async def mut(a):
                        return StrategyCandidate(await self.operators.mutate(a))

                    new_population_tasks.extend([mut(p1), mut(p2)])
            else:

                async def mut(a):
                    return StrategyCandidate(await self.operators.mutate(a))

                new_population_tasks.append(mut(p1))

        offspring = await asyncio.gather(*new_population_tasks)

        # 3. Initialize offspring Elo from average of parents
        avg_pop_elo = sum(ind.fitness.values[0] for ind in self.population) / len(
            self.population
        )
        for ind in offspring:
            # Start slightly below average to ensure they have to "prove" themselves
            ind.fitness.values = (avg_pop_elo - 10.0,)

        # 4. Evaluate offspring
        for ind in offspring:
            self.evaluate_individual(ind)

        # 5. ELITISM: Combine parents and children, keep the absolute best
        combined = self.population + offspring
        combined.sort(key=lambda x: x.fitness.values[0], reverse=True)
        self.population = combined[: self.population_size]

        # 6. Update Hall of Fame
        self.hof.add(self.population[0])

        return self.population
