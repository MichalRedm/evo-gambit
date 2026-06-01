import pytest
from unittest.mock import AsyncMock, MagicMock
from evo_gambit.evolution.autoresearch import (
    ResearchJournal,
    LLMAutoresearchOperators,
    AutoresearchEngine,
)
from evo_gambit.evolution.engine import StrategyCandidate
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.game import RPSGame
from evo_gambit.evolution.llm_operators import StrategyOutput


def test_research_journal_init():
    """
    Test that ResearchJournal initializes with empty lists by default.
    """
    journal = ResearchJournal()
    assert isinstance(journal.lessons_learned, list)
    assert len(journal.lessons_learned) == 0
    assert len(journal.failed_hypotheses) == 0
    assert len(journal.successful_concepts) == 0
    assert len(journal.next_ideas_to_try) == 0


@pytest.mark.asyncio
async def test_autoresearch_engine_search():
    """
    Test AutoresearchEngine's search loop with mock operators and LLM.
    """
    game = RPSGame()
    evaluator = StrategyEvaluator(
        game,
        num_matches_pop=1,
        num_matches_hof=0,
        num_matches_anchor=1,
    )

    # 1. Setup mock LLM provider
    mock_llm = MagicMock()
    mock_llm.generate_structured = AsyncMock()

    # Initial brainstorm result
    mock_init_journal = ResearchJournal(
        lessons_learned=[],
        failed_hypotheses=[],
        successful_concepts=[],
        next_ideas_to_try=["Defensive Rock", "Scissors Bias", "Paper Storm"],
    )

    # Candidate generation result
    mock_candidate_output = StrategyOutput(
        # Implementing a simple tie-breaker to avoid Flatline Detection
        archetype_name="Defensive Rock",
        explanation="Prioritizes playing Rock as a defensive option.",
        code="""def select_action(observation, legal_actions, engine, decision, memory):
    # Tie-breaker to prevent flatline detection
    my_move = "R" if "R" in legal_actions else legal_actions[hash(str(observation)) % len(legal_actions)]
    decision.update(my_move)""",
    )

    # Iteration update result
    mock_updated_journal = ResearchJournal(
        lessons_learned=["Defensive Rock is solid against random anchor"],
        failed_hypotheses=[],
        successful_concepts=["Seed: Defensive Rock"],
        next_ideas_to_try=["Scissors Bias", "Paper Storm"],
    )

    # Configure side effects for sequential structured generation calls
    mock_llm.generate_structured.side_effect = [
        mock_init_journal,  # First call: brainstorm_initial_journal
        mock_candidate_output,  # Second call inside generate_autoresearch_strategy
        mock_updated_journal,  # Third call: update_research_journal
    ]

    # 2. Setup Operators
    operators = LLMAutoresearchOperators(
        llm=mock_llm, game_context=game.get_rules(), game=game
    )

    # Mock operators.initialize to bypass standard concept initialization call
    operators.initialize = AsyncMock(  # type: ignore[method-assign]
        return_value=StrategyOutput(
            archetype_name="Seed strategy",
            explanation="Initial random/balanced seed",
            code="""def select_action(observation, legal_actions, engine, decision, memory):
    my_move = legal_actions[hash(str(observation)) % len(legal_actions)]
    decision.update(my_move)""",
        )
    )

    # 3. Setup and execute Engine search
    engine = AutoresearchEngine(
        game=game,
        operators=operators,
        evaluator=evaluator,
        hof_max_size=5,
    )

    best_strategy = await engine.search(iters=1)

    # 4. Assertions to verify correct workflow execution
    assert best_strategy is not None
    assert isinstance(best_strategy, StrategyCandidate)
    assert best_strategy.fitness.valid is True

    # Best strategy should either be the seed or the successfully generated candidate
    assert best_strategy.archetype in ("Seed strategy", "Defensive Rock")
    assert len(engine.hof.members) >= 1

    # Verify research memory state has transitioned
    assert len(engine.journal.lessons_learned) > 0
    assert "solid against random anchor" in engine.journal.lessons_learned[0]
    assert len(engine.journal.next_ideas_to_try) == 2
