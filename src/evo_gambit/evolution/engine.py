import asyncio
import random
import copy
from typing import List, Tuple, Optional, Any, Dict
from loguru import logger

from evo_gambit.evolution.llm_operators import ResearchJournal
from evo_gambit.llm.stats import global_usage_tracker


def process_journal_failures(
    old_journal: ResearchJournal,
    new_journal: ResearchJournal,
    failed_archetype: str,
    concept_failure_counts: Dict[str, int],
    max_concept_strikes: int,
) -> ResearchJournal:
    """
    Intercepts new entries added to failed_hypotheses by the LLM.
    If the failure count for this archetype is < max_concept_strikes,
    diverts them to hypotheses_needing_refinement to prevent premature blacklisting.
    """
    if not failed_archetype or failed_archetype == "Unknown":
        return new_journal

    concept_failure_counts[failed_archetype] = (
        concept_failure_counts.get(failed_archetype, 0) + 1
    )
    strikes = concept_failure_counts[failed_archetype]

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
            if strikes < max_concept_strikes:
                # Strike not reached yet, divert to refinement
                note = f" (Strike {strikes}/{max_concept_strikes} for archetype '{failed_archetype}')"
                diverted_to_refinement.append(hyp + note)
            else:
                # Strike reached, let it be failed permanently
                note = f" (Final Strike {strikes}/{max_concept_strikes} for archetype '{failed_archetype}')"
                retained_failed.append(hyp + note)

    # Update lists
    new_journal.failed_hypotheses = retained_failed
    # Append diverted items to hypotheses_needing_refinement
    for item in diverted_to_refinement:
        if item not in new_journal.hypotheses_needing_refinement:
            new_journal.hypotheses_needing_refinement.append(item)

    # Cleanup if maximum strikes reached (remove partial strike entries for this archetype)
    if strikes >= max_concept_strikes:
        new_journal.hypotheses_needing_refinement = [
            item
            for item in new_journal.hypotheses_needing_refinement
            if f"for archetype '{failed_archetype}'" not in item
        ]

    return new_journal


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
        age: int = 0,
        last_improved_generation: int = 0,
        language: str = "python",
    ):
        self.code: str = code
        self.language: str = language
        self.source_code: str = code
        self.fitness: Fitness = Fitness()
        self.archetype: str = archetype
        self.explanation: str = explanation
        self.generation: int = generation
        self.age: int = age
        self.last_improved_generation: int = last_improved_generation
        self._old_elo: float = 0.0
        self._origin: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        """Convert strategy to a serializable dictionary."""
        return {
            "code": self.code,
            "language": self.language,
            "archetype": self.archetype,
            "explanation": self.explanation,
            "generation": self.generation,
            "age": self.age,
            "last_improved_generation": self.last_improved_generation,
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
            language=data.get("language", "python"),
            archetype=data.get("archetype", "Manual Strategy"),
            explanation=data.get("explanation", "No explanation provided."),
            generation=data.get("generation", 0),
            age=data.get("age", 0),
            last_improved_generation=data.get("last_improved_generation", 0),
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

    async def evolve(
        self,
        gens: int,
        initial_population: Optional[List[StrategyCandidate]] = None,
        progress_callback: Optional[Any] = None,
        candidate_callback: Optional[Any] = None,
        max_tokens: Optional[int] = None,
    ) -> List[StrategyCandidate]:
        """Runs the evolutionary loop for a specified number of generations.

        Updates the live progress via progress_callback and structured candidate logs
        via candidate_callback. Handles max_tokens limits and generation transitions.
        """
        population = initial_population
        if population is not None:
            self.population = population

        # Initialize Elos for initial population if not set
        for ind in self.population:
            if ind.fitness.values == (0.0,):
                ind.fitness.values = (self.evaluator.anchor.fitness.values[0],)

        if not self._initial_evaluated and self.population:
            logger.info("Evaluating initial population...")
            for ind in self.population:
                self.evaluate_individual(ind)
            self.population.sort(key=lambda x: x.fitness.values[0], reverse=True)
            self.hof.add(self.population[0])
            self._initial_evaluated = True

        for g in range(gens):
            if (
                max_tokens is not None
                and global_usage_tracker.total_tokens >= max_tokens
            ):
                logger.info(
                    f"Token limit reached ({global_usage_tracker.total_tokens} >= {max_tokens}). "
                    f"Terminating evolutionary loop."
                )
                break

            desc = f"Generation {g + 1}/{gens}"
            if max_tokens is not None:
                desc += f" | Tokens: {global_usage_tracker.total_tokens}/{max_tokens}"
            else:
                desc += f" | Tokens: {global_usage_tracker.total_tokens}"

            best_elo = (
                self.population[0].fitness.values[0]
                if self.population and self.population[0].fitness.valid
                else None
            )
            best_name = self.population[0].archetype if self.population else None
            if progress_callback:
                progress_callback(
                    f"Generation {g + 1}/{gens}", best_elo=best_elo, best_name=best_name
                )
            logger.info(desc)

            population = await self.evolve_generation(
                population, gen_idx=g + 1, candidate_callback=candidate_callback
            )

            # Update best Elo after the generation evaluation finishes
            best_elo = (
                self.population[0].fitness.values[0]
                if self.population and self.population[0].fitness.valid
                else None
            )
            best_name = self.population[0].archetype if self.population else None
            if progress_callback:
                progress_callback(
                    f"Completed Generation {g + 1}/{gens}",
                    best_elo=best_elo,
                    best_name=best_name,
                )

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
                age=winner.age,
                last_improved_generation=winner.last_improved_generation,
                language=winner.language,
            )
            clone.fitness.values = winner.fitness.values
            clone.fitness.valid = winner.fitness.valid
            selected.append(clone)
        return selected

    def evaluate_individual(self, individual: StrategyCandidate):
        """Evaluates an individual using the injected evaluator."""
        self.evaluator.evaluate_individual(individual, self.population, self.hof)

    async def evolve_generation(
        self,
        initial_population: Optional[List[StrategyCandidate]] = None,
        gen_idx: int = 0,
        candidate_callback: Optional[Any] = None,
    ):
        """Evolves the population for a single generation.

        Handles crossover, mutation, candidate callbacks, evaluation, elitism,
        and journal updates.
        """
        if initial_population is not None:
            self.population = initial_population
            # Initialize Elos for initial population if not set
            for ind in self.population:
                if ind.fitness.values == (0.0,):
                    ind.fitness.values = (self.evaluator.anchor.fitness.values[0],)

        # Update ages for current population
        for ind in self.population:
            ind.age += 1
            ind._old_elo = ind.fitness.values[0]

        # 1. Selection
        if not self._initial_evaluated:
            for ind in self.population:
                self.evaluate_individual(ind)
            self._initial_evaluated = True

        # Sort population to establish accurate Elo-based ranks and tiers
        self.population.sort(key=lambda x: x.fitness.values[0], reverse=True)
        pop_elos = [ind.fitness.values[0] for ind in self.population]

        # Calculate Elo thresholds safely
        if pop_elos:
            top_tier_idx = max(0, int(len(pop_elos) * 0.3) - 1)
            top_tier_threshold = pop_elos[top_tier_idx]
            median_idx = len(pop_elos) // 2
            median_elo = pop_elos[median_idx]
        else:
            top_tier_threshold = 1200.0
            median_elo = 1200.0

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
                            cand = StrategyCandidate(
                                res.code,
                                archetype=res.archetype_name,
                                explanation=res.explanation,
                                generation=gen_idx,
                                age=0,
                                last_improved_generation=gen_idx,
                                language=self.operators.language,
                            )
                            cand._origin = "crossover"
                            return cand
                        except Exception as e:
                            logger.error(f"Crossover failed: {e}")
                            if candidate_callback:
                                dummy = StrategyCandidate(
                                    "",
                                    archetype="Hybrid Play",
                                    explanation=f"Crossover failed: {e}",
                                    generation=gen_idx,
                                )
                                candidate_callback(
                                    dummy,
                                    origin="crossover",
                                    status="invalid",
                                    err=str(e),
                                )
                            return copy.deepcopy(a)

                    new_population_tasks.extend([cross(p1, p2), cross(p2, p1)])
                else:

                    async def mut(a: StrategyCandidate) -> StrategyCandidate:
                        try:
                            # Segment parents into Elo tiers and check stagnation
                            is_low_elo = a.fitness.values[0] < median_elo
                            is_high_elo = a.fitness.values[0] >= top_tier_threshold
                            is_stagnant = (gen_idx - a.generation) >= 2

                            if is_high_elo:
                                mutation_type = "micro"
                            elif is_low_elo or is_stagnant:
                                mutation_type = "macro"
                            else:
                                mutation_type = "micro"

                            res = await self.operators.mutate(
                                a, journal=self.journal, mutation_type=mutation_type
                            )
                            cand = StrategyCandidate(
                                res.code,
                                archetype=res.archetype_name,
                                explanation=res.explanation,
                                generation=gen_idx,
                                age=0,
                                last_improved_generation=gen_idx,
                                language=self.operators.language,
                            )
                            cand._origin = "mutation"
                            return cand
                        except Exception as e:
                            logger.error(f"Mutation failed: {e}")
                            if candidate_callback:
                                dummy = StrategyCandidate(
                                    "",
                                    archetype=a.archetype or "Mutated Play",
                                    explanation=f"Mutation failed: {e}",
                                    generation=gen_idx,
                                )
                                candidate_callback(
                                    dummy,
                                    origin="mutation",
                                    status="invalid",
                                    err=str(e),
                                )
                            return copy.deepcopy(a)

                    new_population_tasks.extend([mut(p1), mut(p2)])
            else:

                async def mut(a: StrategyCandidate) -> StrategyCandidate:
                    try:
                        # Segment parents into Elo tiers and check stagnation
                        is_low_elo = a.fitness.values[0] < median_elo
                        is_high_elo = a.fitness.values[0] >= top_tier_threshold
                        is_stagnant = (gen_idx - a.generation) >= 2

                        if is_high_elo:
                            mutation_type = "micro"
                        elif is_low_elo or is_stagnant:
                            mutation_type = "macro"
                        else:
                            mutation_type = "micro"

                        res = await self.operators.mutate(
                            a, journal=self.journal, mutation_type=mutation_type
                        )
                        cand = StrategyCandidate(
                            res.code,
                            archetype=res.archetype_name,
                            explanation=res.explanation,
                            generation=gen_idx,
                            age=0,
                            last_improved_generation=gen_idx,
                        )
                        cand._origin = "mutation"
                        return cand
                    except Exception as e:
                        logger.error(f"Mutation failed: {e}")
                        if candidate_callback:
                            dummy = StrategyCandidate(
                                "",
                                archetype=a.archetype or "Mutated Play",
                                explanation=f"Mutation failed: {e}",
                                generation=gen_idx,
                            )
                            candidate_callback(
                                dummy, origin="mutation", status="invalid", err=str(e)
                            )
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
            ind._old_elo = ind.fitness.values[0]

        # 4. Evaluate offspring
        for ind in offspring:
            self.evaluate_individual(ind)
            if candidate_callback and getattr(ind, "_origin", None) is not None:
                candidate_callback(ind, origin=ind._origin, status="valid")

        # Track Elo improvements
        combined = self.population + offspring
        for ind in combined:
            if hasattr(ind, "_old_elo"):
                if ind.fitness.values[0] > ind._old_elo:
                    ind.last_improved_generation = gen_idx

        # 5. ELITISM with Age-Based Grace Period
        combined.sort(key=lambda x: x.fitness.values[0], reverse=True)

        survivors = []
        protected_slots = 2
        protected_count = 0

        # First pass: Protect brand new strategies (age == 0) up to protected_slots
        for ind in combined:
            if ind.age == 0 and protected_count < protected_slots:
                survivors.append(ind)
                protected_count += 1

        # Second pass: Fill remaining slots with the highest Elo strategies not already selected
        for ind in combined:
            if len(survivors) >= self.population_size:
                break
            if ind not in survivors:
                survivors.append(ind)

        self.population = survivors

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
                self.journal = process_journal_failures(
                    old_journal=self.journal,
                    new_journal=new_journal,
                    failed_archetype=worst_offspring.archetype,
                    concept_failure_counts=self.concept_failure_counts,
                    max_concept_strikes=self.max_concept_strikes,
                )
                logger.info(
                    f"Evolutionary Journal updated. Lessons: {self.journal.lessons_learned}"
                )
            except Exception as e:
                logger.error(f"Failed to update evolutionary journal: {e}")

        return self.population
