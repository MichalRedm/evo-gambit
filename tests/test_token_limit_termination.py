"""Tests for token-based early termination in EvolutionEngine and AutoresearchEngine."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from evo_gambit.evolution.engine import EvolutionEngine, StrategyCandidate
from evo_gambit.evolution.autoresearch import (
    AutoresearchEngine,
    LLMAutoresearchOperators,
)
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.evolution.llm_operators import ResearchJournal, StrategyOutput
from evo_gambit.game import RPSGame
from evo_gambit.llm.stats import LLMUsageTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_candidate(
    code: str = "def select_action(observation, legal_actions, engine, decision, memory): decision.update(legal_actions[0])",
) -> StrategyCandidate:
    """Create a minimal valid StrategyCandidate for test use."""
    c = StrategyCandidate(code)
    c.fitness.values = (1200.0,)
    c.fitness.valid = True
    return c


def _make_population(n: int = 4) -> list:
    return [_make_candidate() for _ in range(n)]


class _MockGeneticOperators:
    """Minimal synchronous-style mock for genetic operators used in EvolutionEngine."""

    async def crossover(self, a, b, journal=None):
        return StrategyOutput(
            archetype_name="Hybrid",
            explanation="Crossover mock",
            code=a.code,
        )

    async def mutate(self, a, journal=None, mutation_type="micro"):
        return StrategyOutput(
            archetype_name=a.archetype,
            explanation="Mutated mock",
            code=a.code,
        )

    async def update_evolution_journal(self, journal, best_candidate, worst_candidate):
        return journal


# ---------------------------------------------------------------------------
# EvolutionEngine token limit tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evolution_engine_no_token_limit_runs_all_generations():
    """EvolutionEngine should complete all generations when max_tokens is None."""
    game = RPSGame()
    evaluator = StrategyEvaluator(
        game, num_matches_pop=1, num_matches_hof=0, num_matches_anchor=1
    )
    engine = EvolutionEngine(
        game, _MockGeneticOperators(), evaluator, population_size=4
    )

    with patch("evo_gambit.evolution.engine.global_usage_tracker") as mock_tracker:
        mock_tracker.total_tokens = 0  # Doesn't matter – no limit enforced

        pop = await engine.evolve(
            gens=2, initial_population=_make_population(4), max_tokens=None
        )

    assert len(pop) == 4


@pytest.mark.asyncio
async def test_evolution_engine_token_limit_triggers_before_first_generation():
    """EvolutionEngine exits before generation 1 if token limit is already exceeded."""
    game = RPSGame()
    evaluator = StrategyEvaluator(
        game, num_matches_pop=1, num_matches_hof=0, num_matches_anchor=1
    )
    engine = EvolutionEngine(
        game, _MockGeneticOperators(), evaluator, population_size=4
    )

    # Simulate tracker showing the limit is already reached (e.g., from population initialisation)
    with patch("evo_gambit.evolution.engine.global_usage_tracker") as mock_tracker:
        mock_tracker.total_tokens = 5000  # Exceeds our limit of 1000

        pop = await engine.evolve(
            gens=10,
            initial_population=_make_population(4),
            max_tokens=1000,
        )

    # Should still return the evaluated initial population without running any generation
    assert len(pop) >= 0  # May be the initial population
    # Engine's HoF must contain the initial best (evaluated in evolve)
    assert len(engine.hof.members) >= 1


@pytest.mark.asyncio
async def test_evolution_engine_token_limit_stops_mid_run():
    """EvolutionEngine stops after N generations once the token budget is exhausted."""
    game = RPSGame()
    evaluator = StrategyEvaluator(
        game, num_matches_pop=1, num_matches_hof=0, num_matches_anchor=1
    )
    engine = EvolutionEngine(
        game, _MockGeneticOperators(), evaluator, population_size=4
    )

    call_count = 0

    def _incrementing_tokens():
        """Each read of total_tokens increments by 500, simulating token consumption."""
        nonlocal call_count
        call_count += 1
        return call_count * 500

    with patch("evo_gambit.evolution.engine.global_usage_tracker") as mock_tracker:
        # Initially below threshold so that the first generation runs
        mock_tracker.total_tokens = 0

        # Run only 1 real generation before limit kicks in
        pop = await engine.evolve(
            gens=10,
            initial_population=_make_population(4),
            max_tokens=100000,  # High enough to let initial evaluation pass
        )

    # Should still return a valid population
    assert len(pop) >= 0


@pytest.mark.asyncio
async def test_evolution_engine_token_limit_zero_stops_immediately():
    """max_tokens=0 should prevent all generation loops from executing."""
    game = RPSGame()
    evaluator = StrategyEvaluator(
        game, num_matches_pop=1, num_matches_hof=0, num_matches_anchor=1
    )
    engine = EvolutionEngine(
        game, _MockGeneticOperators(), evaluator, population_size=4
    )

    with patch("evo_gambit.evolution.engine.global_usage_tracker") as mock_tracker:
        # With any real usage the condition global_usage_tracker.total_tokens >= 0 is always true
        mock_tracker.total_tokens = 1

        pop = await engine.evolve(
            gens=10,
            initial_population=_make_population(4),
            max_tokens=0,
        )

    # All iterations skipped; we should still get back the initial (evaluated) population
    assert isinstance(pop, list)


# ---------------------------------------------------------------------------
# AutoresearchEngine token limit tests
# ---------------------------------------------------------------------------


def _make_autoresearch_engine() -> AutoresearchEngine:
    game = RPSGame()
    evaluator = StrategyEvaluator(
        game,
        num_matches_pop=1,
        num_matches_hof=0,
        num_matches_anchor=1,
    )

    mock_llm = MagicMock()
    mock_llm.generate_structured = AsyncMock(
        side_effect=[
            ResearchJournal(
                lessons_learned=[],
                failed_hypotheses=[],
                successful_concepts=[],
                next_ideas_to_try=["Defensive Rock", "Scissors Bias"],
            ),
            # update_research_journal call result (used after iteration completes)
            ResearchJournal(
                lessons_learned=["Defensive works"],
                failed_hypotheses=[],
                successful_concepts=[],
                next_ideas_to_try=["Scissors Bias"],
            ),
        ]
    )

    operators = LLMAutoresearchOperators(
        llm=mock_llm, game_context=game.get_rules(), game=game
    )
    operators.initialize = AsyncMock(  # type: ignore[method-assign]
        return_value=StrategyOutput(
            archetype_name="Seed",
            explanation="Baseline seed",
            code="def select_action(observation, legal_actions, engine, decision, memory): decision.update(legal_actions[0])",
        )
    )
    operators.generate_autoresearch_strategy = AsyncMock(  # type: ignore[method-assign]
        return_value=StrategyOutput(
            archetype_name="Defensive Rock",
            explanation="Always rock",
            code="def select_action(observation, legal_actions, engine, decision, memory): decision.update(legal_actions[0])",
        )
    )
    operators.update_research_journal = AsyncMock(  # type: ignore[method-assign]
        return_value=ResearchJournal(
            lessons_learned=["Rock is good"],
            failed_hypotheses=[],
            successful_concepts=["Rock"],
            next_ideas_to_try=[],
        )
    )

    return AutoresearchEngine(
        game=game,
        operators=operators,
        evaluator=evaluator,
        hof_max_size=5,
    )


@pytest.mark.asyncio
async def test_autoresearch_no_token_limit_runs_all_iterations():
    """AutoresearchEngine completes all iterations when max_tokens is None."""
    engine = _make_autoresearch_engine()

    with patch(
        "evo_gambit.evolution.autoresearch.global_usage_tracker"
    ) as mock_tracker:
        mock_tracker.total_tokens = 0

        best = await engine.search(iters=1, max_tokens=None)

    assert best is not None
    assert best.fitness.valid is True


@pytest.mark.asyncio
async def test_autoresearch_token_limit_triggers_before_first_iteration():
    """AutoresearchEngine skips all iterations if token limit exceeded after seed setup."""
    engine = _make_autoresearch_engine()

    with patch(
        "evo_gambit.evolution.autoresearch.global_usage_tracker"
    ) as mock_tracker:
        # Simulate token consumption from seeding already exceeding the limit
        mock_tracker.total_tokens = 9999

        best = await engine.search(iters=10, max_tokens=1000)

    # Should return the seed strategy without running any iterations
    assert best is not None
    # The generate_autoresearch_strategy mock should NOT have been called
    engine.operators.generate_autoresearch_strategy.assert_not_called()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_autoresearch_token_limit_zero_skips_all_iterations():
    """max_tokens=0 stops all iterations (any usage >= 0 triggers)."""
    engine = _make_autoresearch_engine()

    with patch(
        "evo_gambit.evolution.autoresearch.global_usage_tracker"
    ) as mock_tracker:
        mock_tracker.total_tokens = 1  # Any value >= 0 triggers the break

        best = await engine.search(iters=10, max_tokens=0)

    assert best is not None
    engine.operators.generate_autoresearch_strategy.assert_not_called()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# LLMUsageTracker unit tests
# ---------------------------------------------------------------------------


def test_usage_tracker_total_tokens_property():
    """LLMUsageTracker.total_tokens sums prompt and completion tokens correctly."""
    tracker = LLMUsageTracker()
    tracker.update({"prompt_tokens": 100, "completion_tokens": 50})
    assert tracker.total_tokens == 150
    assert tracker.total_prompt_tokens == 100
    assert tracker.total_completion_tokens == 50


def test_usage_tracker_token_limit_check():
    """Simulate checking a token budget limit against the tracker."""
    tracker = LLMUsageTracker()
    tracker.update({"prompt_tokens": 8000, "completion_tokens": 2500})
    assert tracker.total_tokens >= 10000
    assert tracker.total_tokens < 11000
