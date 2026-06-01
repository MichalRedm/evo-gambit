from typing import Optional, Any, Dict
from loguru import logger

from evo_gambit.evolution.engine import (
    StrategyCandidate,
    HallOfFame,
    process_journal_failures,
)
from evo_gambit.evolution.llm_operators import (
    LLMGeneticOperators,
    StrategyOutput,
    ResearchJournal,
)
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.llm.stats import global_usage_tracker


class LLMAutoresearchOperators(LLMGeneticOperators):
    """
    Implements structured strategy generation and research journal updates
    using Instructor. Reuses safety, dry-run, and self-correction checks
    inherited from LLMGeneticOperators.
    """

    async def brainstorm_initial_journal(self) -> ResearchJournal:
        """
        Analyzes game rules and brainstorms 5 initial strategic ideas.
        """
        logger.info("Brainstorming initial research hypotheses...")
        template = self.jinja_env.get_template("autoresearch_init_journal.j2")
        prompt = template.render(game_context=self.game_context, language=self.language)

        result: ResearchJournal = await self.llm.generate_structured(
            prompt=prompt,
            response_model=ResearchJournal,
            system_prompt="You are a strategic research director initializing a research project.",
        )
        return result

    async def generate_autoresearch_strategy(
        self,
        best_strategy: StrategyCandidate,
        journal: ResearchJournal,
    ) -> StrategyOutput:
        """
        Generates a new strategy candidate using the game rules, current best strategy,
        and current research journal.
        """
        logger.info("Formulating new candidate strategy...")
        template = self.jinja_env.get_template("autoresearch_generate.j2")
        prompt = template.render(
            game_context=self.game_context,
            journal=self._apply_journal_dropout(journal),
            best_strategy=best_strategy,
            time_limit=self.validator.time_limit,
            language=self.language,
        )

        # Use the first next idea as the target archetype/name, fallback to generic
        archetype = "Autoresearch Candidate"
        if journal.next_ideas_to_try:
            archetype = journal.next_ideas_to_try[0][:50]  # Limit length for logging

        result: StrategyOutput = await self._generate_and_validate_strategy(
            prompt=prompt,
            system_prompt="You are an expert game strategy developer implementing a new hypothesis.",
            archetype=archetype,
            initial_explanation=f"Testing hypothesis: {archetype}",
        )
        return result

    async def update_research_journal(
        self,
        journal: ResearchJournal,
        candidate: StrategyCandidate,
        best_strategy: StrategyCandidate,
        win_rate: float,
        is_new_best: bool,
    ) -> ResearchJournal:
        """
        Updates the research journal with outcomes and lessons learned from
        the latest strategy evaluation iteration.
        """
        logger.info("Reflecting on experiment results to update the journal...")
        template = self.jinja_env.get_template("autoresearch_update_journal.j2")
        prompt = template.render(
            game_context=self.game_context,
            journal=journal,
            candidate=candidate,
            best_strategy=best_strategy,
            win_rate=win_rate,
            is_new_best=is_new_best,
            language=self.language,
        )

        result: ResearchJournal = await self.llm.generate_structured(
            prompt=prompt,
            response_model=ResearchJournal,
            system_prompt="You are a strategic research director updating the research journal based on experiment results.",
        )
        return result


class AutoresearchEngine:
    """
    Orchestrates the baseline loop-based Autoresearch strategy discovery process.
    """

    def __init__(
        self,
        game: Any,
        operators: LLMAutoresearchOperators,
        evaluator: StrategyEvaluator,
        hof_max_size: int = 20,
        hof_num_all_time: int = 5,
        max_concept_strikes: int = 3,
    ):
        self.game = game
        self.operators = operators
        self.evaluator = evaluator
        self.hof = HallOfFame(max_size=hof_max_size, num_all_time=hof_num_all_time)
        self.journal = ResearchJournal()
        self.best_strategy: Optional[StrategyCandidate] = None
        self.max_concept_strikes = max_concept_strikes
        self.concept_failure_counts: Dict[str, int] = {}

    async def search(
        self,
        iters: int,
        progress_callback: Optional[Any] = None,
        candidate_callback: Optional[Any] = None,
        max_tokens: Optional[int] = None,
    ) -> StrategyCandidate:
        """Runs the Autoresearch loop for a specified number of iterations.

        Brainstorms initial hypotheses, initializes seed, evaluates it, and performs
        iterative strategy generation, reflection, and updates.
        """
        # 1. Initialize research journal with brainstormed ideas
        self.journal = await self.operators.brainstorm_initial_journal()
        logger.info(
            f"Initial hypotheses brainstormed: {self.journal.next_ideas_to_try}"
        )
        if progress_callback:
            progress_callback("Brainstormed initial hypotheses")

        # 2. Generate and validate the initial Seed strategy
        seed_archetype = (
            self.journal.next_ideas_to_try[0]
            if self.journal.next_ideas_to_try
            else "Balanced Baseline"
        )
        logger.info(
            f"Generating initial seed strategy for archetype: '{seed_archetype}'..."
        )

        try:
            seed_output = await self.operators.initialize(archetype=seed_archetype)
            self.best_strategy = StrategyCandidate(
                seed_output.code,
                archetype=seed_output.archetype_name,
                explanation=seed_output.explanation,
                generation=0,
            )
        except Exception as e:
            if candidate_callback:
                dummy = StrategyCandidate(
                    "",
                    archetype=seed_archetype,
                    explanation=f"Seed strategy initialization failed: {e}",
                    generation=0,
                )
                candidate_callback(
                    dummy, origin="initial", status="invalid", err=str(e)
                )
            raise e

        # Establish seed base rating
        self.best_strategy.fitness.values = (self.evaluator.anchor.fitness.values[0],)
        self.best_strategy.fitness.valid = True

        # 3. Establish base ELO for seed strategy against Random Anchor
        logger.info("Evaluating seed strategy to establish its base rating...")
        num_initial_anchor = 4
        for i in range(num_initial_anchor):
            if i % 2 == 0:
                score = self.evaluator.play_match(
                    self.best_strategy, self.evaluator.anchor
                )
                self.evaluator.elo_evaluator.update_ratings(
                    self.best_strategy, self.evaluator.anchor, score, update_b=False
                )
            else:
                score_rev = self.evaluator.play_match(
                    self.evaluator.anchor, self.best_strategy
                )
                self.evaluator.elo_evaluator.update_ratings(
                    self.best_strategy,
                    self.evaluator.anchor,
                    1.0 - score_rev,
                    update_b=False,
                )

        self.hof.add(self.best_strategy)
        logger.info(
            f"Seed strategy rating established at ELO: {self.best_strategy.fitness.values[0]:.2f}"
        )
        if candidate_callback:
            candidate_callback(self.best_strategy, origin="initial", status="valid")

        # Record seed in successful concepts list
        self.journal.successful_concepts.append(
            f"Seed: {self.best_strategy.archetype} - {self.best_strategy.explanation}"
        )

        # 4. Iterative Loop
        for i in range(iters):
            if (
                max_tokens is not None
                and global_usage_tracker.total_tokens >= max_tokens
            ):
                logger.info(
                    f"Token limit reached ({global_usage_tracker.total_tokens} >= {max_tokens}). "
                    f"Terminating autoresearch loop."
                )
                break

            desc = f"Iteration {i + 1}/{iters}"
            if max_tokens is not None:
                desc += f" | Tokens: {global_usage_tracker.total_tokens}/{max_tokens}"
            else:
                desc += f" | Tokens: {global_usage_tracker.total_tokens}"

            best_elo = (
                self.best_strategy.fitness.values[0]
                if self.best_strategy and self.best_strategy.fitness.valid
                else None
            )
            best_name = self.best_strategy.archetype if self.best_strategy else None
            if progress_callback:
                progress_callback(
                    f"Iteration {i + 1}/{iters}", best_elo=best_elo, best_name=best_name
                )
            logger.info(desc)

            # A. Generate new candidate
            logger.info("Generating next candidate strategy...")
            try:
                candidate_output = await self.operators.generate_autoresearch_strategy(
                    best_strategy=self.best_strategy,
                    journal=self.journal,
                )
                candidate = StrategyCandidate(
                    candidate_output.code,
                    archetype=candidate_output.archetype_name,
                    explanation=candidate_output.explanation,
                    generation=i + 1,
                )
            except Exception as e:
                logger.error(f"Candidate generation failed: {e}. Skipping iteration.")

                # POP current idea if it failed generation, to prevent infinite loop
                if self.journal.next_ideas_to_try:
                    failed_idea = self.journal.next_ideas_to_try.pop(0)
                    logger.warning(
                        f"Removing failed hypothesis from queue: {failed_idea}"
                    )
                    self.journal.failed_hypotheses.append(
                        f"{failed_idea} (Generation Failed: {e})"
                    )

                if candidate_callback:
                    dummy = StrategyCandidate(
                        "",
                        archetype="Generation Failure",
                        explanation=f"Candidate generation failed: {e}",
                        generation=i + 1,
                    )
                    candidate_callback(
                        dummy, origin="autoresearch", status="invalid", err=str(e)
                    )
                continue

            # B. Evaluate candidate
            logger.info(f"Evaluating candidate: [Archetype: {candidate.archetype}]")
            # Candidate starts slightly below best strategy Elo
            candidate.fitness.values = (self.best_strategy.fitness.values[0] - 10.0,)
            candidate.fitness.valid = True

            # Play alternating matchups against current best
            num_matches_best = 6
            best_wins = 0
            candidate_wins = 0
            draws = 0

            for m in range(num_matches_best):
                if m % 2 == 0:
                    score = self.evaluator.play_match(candidate, self.best_strategy)
                    self.evaluator.elo_evaluator.update_ratings(
                        candidate, self.best_strategy, score
                    )
                    if score == 1.0:
                        candidate_wins += 1
                    elif score == 0.0:
                        best_wins += 1
                    else:
                        draws += 1
                else:
                    score_rev = self.evaluator.play_match(self.best_strategy, candidate)
                    self.evaluator.elo_evaluator.update_ratings(
                        self.best_strategy, candidate, score_rev
                    )
                    if score_rev == 1.0:
                        best_wins += 1
                    elif score_rev == 0.0:
                        candidate_wins += 1
                    else:
                        draws += 1

            win_rate = ((candidate_wins + 0.5 * draws) / num_matches_best) * 100.0

            # Play HoF matches to check against regression
            num_matches_hof = 4
            if self.hof.members:
                opponents = self.hof.sample(num_matches_hof)
                for opp in opponents:
                    # Alternate roles
                    score1 = self.evaluator.play_match(candidate, opp)
                    self.evaluator.elo_evaluator.update_ratings(candidate, opp, score1)
                    score2 = self.evaluator.play_match(opp, candidate)
                    self.evaluator.elo_evaluator.update_ratings(
                        candidate, opp, 1.0 - score2, update_b=False
                    )

            # Play Anchor matches to maintain consistent anchor Elo scale
            num_matches_anchor = 4
            for m in range(num_matches_anchor):
                if m % 2 == 0:
                    score = self.evaluator.play_match(candidate, self.evaluator.anchor)
                    self.evaluator.elo_evaluator.update_ratings(
                        candidate, self.evaluator.anchor, score, update_b=False
                    )
                else:
                    score_rev = self.evaluator.play_match(
                        self.evaluator.anchor, candidate
                    )
                    self.evaluator.elo_evaluator.update_ratings(
                        candidate,
                        self.evaluator.anchor,
                        1.0 - score_rev,
                        update_b=False,
                    )

            candidate_elo = candidate.fitness.values[0]
            best_elo = self.best_strategy.fitness.values[0]
            logger.info(
                f"Candidate evaluation complete. "
                f"Candidate Elo: {candidate_elo:.2f} | Best Elo: {best_elo:.2f} | "
                f"Head-to-Head Win Rate: {win_rate:.1f}%"
            )
            if candidate_callback:
                candidate_callback(candidate, origin="autoresearch", status="valid")

            is_new_best = candidate_elo > best_elo
            if is_new_best:
                logger.info(
                    f"New Best Strategy Found! Elo {best_elo:.2f} -> {candidate_elo:.2f}"
                )
                self.best_strategy = candidate
                self.hof.add(candidate)
            else:
                logger.info("Candidate did not beat the best strategy.")

            # C. Update the research journal with outcomes
            try:
                new_journal = await self.operators.update_research_journal(
                    journal=self.journal,
                    candidate=candidate,
                    best_strategy=self.best_strategy,
                    win_rate=win_rate,
                    is_new_best=is_new_best,
                )
                if not is_new_best:
                    self.journal = process_journal_failures(
                        old_journal=self.journal,
                        new_journal=new_journal,
                        failed_archetype=candidate.archetype,
                        concept_failure_counts=self.concept_failure_counts,
                        max_concept_strikes=self.max_concept_strikes,
                    )
                else:
                    self.journal = new_journal
                logger.info(f"Lessons learned so far: {self.journal.lessons_learned}")
                logger.info(f"Next hypotheses queued: {self.journal.next_ideas_to_try}")
            except Exception as e:
                logger.error(f"Failed to update research journal: {e}")

            # Update best Elo after the iteration evaluation and journal update finishes
            best_elo = (
                self.best_strategy.fitness.values[0]
                if self.best_strategy and self.best_strategy.fitness.valid
                else None
            )
            best_name = self.best_strategy.archetype if self.best_strategy else None
            if progress_callback:
                progress_callback(
                    f"Completed Iteration {i + 1}/{iters}",
                    best_elo=best_elo,
                    best_name=best_name,
                )

        # Return final best strategy
        return self.best_strategy
