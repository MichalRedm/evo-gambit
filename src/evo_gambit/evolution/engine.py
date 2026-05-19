import asyncio
import random
import copy
from typing import List, Tuple, Optional, Any, Dict
from loguru import logger

from evo_gambit.evolution.llm_operators import ResearchJournal


class Fitness:
    def __init__(self, values: Tuple[float, ...] = (0.0,)):
        self.values: Tuple[float, ...] = values
        self.valid: bool = False
        import time

        self.timestamp: float = time.time()


class StrategyCandidate:
    def __init__(
        self,
        code: str,
        archetype: str = "Unknown",
        explanation: str = "",
        generation: int = 0,
    ):
        self.code: str = code
        self.source_code: str = code
        self.fitness: Fitness = Fitness()
        self.archetype: str = archetype
        self.explanation: str = explanation
        self.generation: int = generation

    def to_dict(self) -> Dict[str, Any]:
        """Convert strategy to a serializable dictionary."""
        return {
            "code": self.code,
            "archetype": self.archetype,
            "explanation": self.explanation,
            "generation": self.generation,
            "fitness": {
                "elo": self.fitness.values[0],
                "valid": self.fitness.valid,
                "timestamp": self.fitness.timestamp,
            },
        }

    def save_json(self, path: str):
        """Save strategy as a JSON file."""
        import json
        import os

        # Ensure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4, ensure_ascii=False)
        logger.info(f"Strategy saved to {path}")

    @staticmethod
    def load_json(path: str) -> "StrategyCandidate":
        """Load a strategy from a JSON file with robust optional field handling."""
        import json

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "code" not in data:
            raise KeyError(
                f"Strategy JSON at {path} is missing the required 'code' field."
            )

        cand = StrategyCandidate(
            code=data["code"],
            archetype=data.get("archetype", "Manual Strategy"),
            explanation=data.get("explanation", "No explanation provided."),
            generation=data.get("generation", 0),
        )

        # Handle fitness optionally
        fitness_data = data.get("fitness", {})
        # Default to 1200.0 (anchor baseline) if missing
        elo = fitness_data.get("elo", 1200.0)
        cand.fitness.values = (elo,)
        cand.fitness.valid = fitness_data.get("valid", False)
        cand.fitness.timestamp = fitness_data.get("timestamp", 0.0)

        return cand

    def __str__(self) -> str:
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
        self.k_factor: float = k_factor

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


class EvolutionEngine:
    def __init__(
        self,
        game: Any,
        operators: Any,
        evaluator: Any,
        population_size: int = 10,
        hof_max_size: int = 20,
        hof_num_all_time: int = 5,
        max_concept_strikes: int = 3,
    ):
        self.game = game
        self.operators = operators
        self.evaluator = evaluator
        self.population_size = population_size

        self.hof = HallOfFame(max_size=hof_max_size, num_all_time=hof_num_all_time)

        self.population: List[StrategyCandidate] = []
        self._initial_evaluated: bool = False
        self.journal = ResearchJournal()
        self.max_concept_strikes = max_concept_strikes
        self.concept_failure_counts: Dict[str, int] = {}

    def _process_journal_failures(
        self,
        old_journal: ResearchJournal,
        new_journal: ResearchJournal,
        failed_candidate: StrategyCandidate,
    ) -> ResearchJournal:
        """
        Intercepts new entries added to failed_hypotheses by the LLM.
        If the failure count for this candidate's archetype is < max_concept_strikes,
        diverts them to hypotheses_needing_refinement to prevent premature blacklisting.
        """
        archetype = failed_candidate.archetype
        if not archetype or archetype == "Unknown":
            return new_journal

        self.concept_failure_counts[archetype] = (
            self.concept_failure_counts.get(archetype, 0) + 1
        )
        strikes = self.concept_failure_counts[archetype]

        # Identify newly added failed hypotheses
        old_failed = set(old_journal.failed_hypotheses)
        new_failed = new_journal.failed_hypotheses

        retained_failed = []
        diverted_to_refinement = []

        for hyp in new_failed:
            if hyp in old_failed:
                retained_failed.append(hyp)
            else:
                # This is a new failed hypothesis
                if strikes < self.max_concept_strikes:
                    # Strike not reached yet, divert to refinement
                    note = f" (Strike {strikes}/{self.max_concept_strikes} for archetype '{archetype}')"
                    diverted_to_refinement.append(hyp + note)
                else:
                    # Strike reached, let it be failed permanently
                    note = f" (Final Strike {strikes}/{self.max_concept_strikes} for archetype '{archetype}')"
                    retained_failed.append(hyp + note)

        # Update lists
        new_journal.failed_hypotheses = retained_failed
        # Append diverted items to hypotheses_needing_refinement
        for item in diverted_to_refinement:
            if item not in new_journal.hypotheses_needing_refinement:
                new_journal.hypotheses_needing_refinement.append(item)

        # Cleanup if maximum strikes reached (remove partial strike entries for this archetype)
        if strikes >= self.max_concept_strikes:
            new_journal.hypotheses_needing_refinement = [
                item
                for item in new_journal.hypotheses_needing_refinement
                if f"for archetype '{archetype}'" not in item
            ]

        return new_journal

    async def evolve(
        self,
        gens: int,
        initial_population: Optional[List[StrategyCandidate]] = None,
        progress: Optional[Any] = None,
    ) -> List[StrategyCandidate]:
        """Runs the evolutionary loop for a specified number of generations."""
        population = initial_population
        for g in range(gens):
            desc = f"Generation {g + 1}/{gens}"
            if progress:
                progress.add_task(description=desc, total=None)
            else:
                logger.info(desc)
            population = await self.evolve_generation(population, gen_idx=g + 1)
        return population if population is not None else []

    def _tournament_selection(
        self, population: List[StrategyCandidate], k: int = 3
    ) -> List[StrategyCandidate]:
        selected = []
        if not population:
            return []
        for _ in range(len(population)):
            participants = random.sample(population, min(k, len(population)))
            winner = max(participants, key=lambda ind: ind.fitness.values[0])
            # Create a clone that preserves metadata
            clone = StrategyCandidate(
                winner.code,
                archetype=winner.archetype,
                explanation=winner.explanation,
                generation=winner.generation,
            )
            clone.fitness.values = winner.fitness.values
            clone.fitness.valid = winner.fitness.valid
            selected.append(clone)
        return selected

    def evaluate_individual(self, individual: StrategyCandidate):
        """Evaluates an individual using the injected evaluator."""
        self.evaluator.evaluate_individual(individual, self.population, self.hof)

    async def evolve_generation(
        self, initial_population: List[StrategyCandidate] = None, gen_idx: int = 0
    ):
        if initial_population is not None:
            self.population = initial_population
            # Initialize Elos for initial population if not set
            for ind in self.population:
                if ind.fitness.values == (0.0,):
                    ind.fitness.values = (self.evaluator.anchor.fitness.values[0],)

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

                    async def cross(
                        a: StrategyCandidate, b: StrategyCandidate
                    ) -> StrategyCandidate:
                        try:
                            res = await self.operators.crossover(
                                a, b, journal=self.journal
                            )
                            return StrategyCandidate(
                                res.code,
                                archetype=res.archetype_name,
                                explanation=res.explanation,
                                generation=gen_idx,
                            )
                        except Exception as e:
                            logger.error(f"Crossover failed: {e}")
                            return copy.deepcopy(a)

                    new_population_tasks.extend([cross(p1, p2), cross(p2, p1)])
                else:

                    async def mut(a: StrategyCandidate) -> StrategyCandidate:
                        try:
                            res = await self.operators.mutate(a, journal=self.journal)
                            return StrategyCandidate(
                                res.code,
                                archetype=res.archetype_name,
                                explanation=res.explanation,
                                generation=gen_idx,
                            )
                        except Exception as e:
                            logger.error(f"Mutation failed: {e}")
                            return copy.deepcopy(a)

                    new_population_tasks.extend([mut(p1), mut(p2)])
            else:

                async def mut(a: StrategyCandidate) -> StrategyCandidate:
                    try:
                        res = await self.operators.mutate(a, journal=self.journal)
                        return StrategyCandidate(
                            res.code,
                            archetype=res.archetype_name,
                            explanation=res.explanation,
                            generation=gen_idx,
                        )
                    except Exception as e:
                        logger.error(f"Mutation failed: {e}")
                        return copy.deepcopy(a)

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

        # 7. Update Research Journal based on this generation's offspring
        if offspring and hasattr(self.operators, "update_evolution_journal"):
            offspring_sorted = sorted(
                offspring, key=lambda x: x.fitness.values[0], reverse=True
            )
            best_offspring = offspring_sorted[0]
            worst_offspring = offspring_sorted[-1]
            try:
                new_journal = await self.operators.update_evolution_journal(
                    journal=self.journal,
                    best_candidate=best_offspring,
                    worst_candidate=worst_offspring,
                )
                self.journal = self._process_journal_failures(
                    old_journal=self.journal,
                    new_journal=new_journal,
                    failed_candidate=worst_offspring,
                )
                logger.info(
                    f"Evolutionary Journal updated. Lessons: {self.journal.lessons_learned}"
                )
            except Exception as e:
                logger.error(f"Failed to update evolutionary journal: {e}")

        return self.population
