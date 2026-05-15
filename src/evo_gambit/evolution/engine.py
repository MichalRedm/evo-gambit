import asyncio
import random
import math
from typing import List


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


class GameProxy:
    """
    A proxy for the game engine that automatically converts
    dictionary-based states (from LLM code) into rich GameState objects.
    """

    def __init__(self, game):
        self.game = game

    def _ensure_obj(self, state):
        if isinstance(state, dict):
            return self.game.get_initial_state().model_validate(state)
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
    def __init__(self, game, operators, population_size: int = 10):
        self.game = game
        self.operators = operators
        self.population_size = population_size
        self.population: List[StrategyCandidate] = []
        self._initial_evaluated = False
        self.previous_best: StrategyCandidate = None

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

    def evaluate_fitness(
        self,
        individual: StrategyCandidate,
        opponent: StrategyCandidate = None,
        num_trials: int = 5,
    ):
        # FIX: Single dictionary for globals/locals to solve 'random'/'math' scoping
        env = {"math": math, "random": random}
        length_penalty = len(individual.code) * 0.0001

        try:
            exec(individual.code, env)
            select_func = env.get("select_action")
            if select_func is None:
                # Fallback to score_cell for backward compatibility or if LLM makes a mistake
                select_func = env.get("score_cell")
        except Exception:
            individual.fitness.values = (-10.0 - length_penalty,)
            individual.fitness.valid = True
            return individual.fitness.values

        opp_select_func = None
        if opponent is not None:
            opp_env = {"math": math, "random": random}
            try:
                exec(opponent.code, opp_env)
                opp_select_func = opp_env.get("select_action") or opp_env.get(
                    "score_cell"
                )
            except Exception:
                opp_select_func = None

        total_fitness = 0.0
        game_proxy = GameProxy(self.game)
        
        for _ in range(num_trials):
            try:
                state = self.game.get_initial_state()
                while not self.game.is_terminal(state):
                    moves = self.game.get_legal_actions(state)
                    if not moves:
                        break

                    state_dict = state.model_dump()
                    
                    if state.turn % 2 == 0:
                        # Individual plays
                        try:
                            # Pass state_dict, moves, and the game proxy
                            result = select_func(state_dict, moves, game_proxy)
                            if result in moves:
                                best_move = result
                            else:
                                # Fallback to scoring logic if it didn't return an action
                                scored_moves = [
                                    (select_func(state_dict, m, game_proxy), m)
                                    for m in moves
                                ]
                                random.shuffle(scored_moves)
                                best_move = max(scored_moves, key=lambda x: x[0])[1]
                        except Exception:
                            best_move = random.choice(moves)
                    else:
                        # Opponent plays
                        if opp_select_func:
                            try:
                                result = opp_select_func(state_dict, moves, game_proxy)
                                if result in moves:
                                    best_move = result
                                else:
                                    scored_moves = [
                                        (opp_select_func(state_dict, m, game_proxy), m)
                                        for m in moves
                                    ]
                                    random.shuffle(scored_moves)
                                    best_move = max(scored_moves, key=lambda x: x[0])[1]
                            except Exception:
                                best_move = random.choice(moves)
                        else:
                            best_move = random.choice(moves)

                    state = self.game.apply_action(state, best_move)

                # Reward for Player 0
                total_fitness += self.game.get_reward(state, 0)
            except Exception:
                total_fitness -= 2.0

        avg_fitness = total_fitness / num_trials
        individual.fitness.values = (avg_fitness - length_penalty,)
        individual.fitness.valid = True
        return individual.fitness.values

    async def evolve_generation(
        self, initial_population: List[StrategyCandidate] = None
    ):
        if initial_population is not None:
            self.population = initial_population

        # Initial evaluation
        if not self._initial_evaluated:
            for ind in self.population:
                self.evaluate_fitness(ind, opponent=random.choice(self.population))
            self._initial_evaluated = True
            self.previous_best = max(
                self.population, key=lambda ind: ind.fitness.values[0]
            )

        # 1. Selection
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

        # 3. Evaluate offspring against the previous best
        for ind in offspring:
            self.evaluate_fitness(ind, opponent=self.previous_best)

        # 4. ELITISM: Combine parents and children, keep the absolute best
        combined = self.population + offspring
        combined.sort(key=lambda x: x.fitness.values[0], reverse=True)
        self.population = combined[: self.population_size]

        self.previous_best = self.population[0]
        return self.population
