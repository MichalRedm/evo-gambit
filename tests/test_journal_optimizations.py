from unittest.mock import MagicMock
from typing import cast
from evo_gambit.evolution.llm_operators import ResearchJournal, LLMGeneticOperators
from evo_gambit.evolution.engine import (
    EvolutionEngine,
    StrategyCandidate,
    process_journal_failures,
)
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.game import RPSGame


def test_journal_dropout_deterministic():
    # Setup LLM mock
    llm = MagicMock()

    # 1. Test dropout rate 0.0 (nothing dropped)
    ops_no_dropout = LLMGeneticOperators(llm=llm, journal_dropout_rate=0.0)
    journal = ResearchJournal(
        lessons_learned=["lesson1", "lesson2"],
        failed_hypotheses=["failed1", "failed2"],
    )
    res_no_dropout = cast(
        ResearchJournal, ops_no_dropout._apply_journal_dropout(journal)
    )
    assert res_no_dropout.lessons_learned == ["lesson1", "lesson2"]
    assert res_no_dropout.failed_hypotheses == ["failed1", "failed2"]

    # 2. Test dropout rate 1.0 (everything dropped)
    ops_full_dropout = LLMGeneticOperators(llm=llm, journal_dropout_rate=1.0)
    res_full_dropout = cast(
        ResearchJournal, ops_full_dropout._apply_journal_dropout(journal)
    )
    assert res_full_dropout.lessons_learned == []
    assert res_full_dropout.failed_hypotheses == []

    # Check that successful_concepts are not dropped
    journal_with_success = ResearchJournal(
        successful_concepts=["success1"],
        next_ideas_to_try=["next1"],
    )
    res_success = cast(
        ResearchJournal, ops_full_dropout._apply_journal_dropout(journal_with_success)
    )
    assert res_success.successful_concepts == ["success1"]
    assert res_success.next_ideas_to_try == ["next1"]


def test_three_strikes_automatic():
    game = RPSGame()
    operators = MagicMock()
    evaluator = StrategyEvaluator(game)

    # Instantiate engine with max_concept_strikes = 2
    engine = EvolutionEngine(
        game=game,
        operators=operators,
        evaluator=evaluator,
        max_concept_strikes=2,
    )

    # Initial state
    old_journal = ResearchJournal()
    failed_cand = StrategyCandidate("pass", archetype="Aggressive Play")

    # Strike 1: LLM adds a failed hypothesis
    new_journal_1 = ResearchJournal(
        failed_hypotheses=["Aggressive rushing fails because of early defense."]
    )

    processed_1 = process_journal_failures(
        old_journal=old_journal,
        new_journal=new_journal_1,
        failed_archetype=failed_cand.archetype,
        concept_failure_counts=engine.concept_failure_counts,
        max_concept_strikes=engine.max_concept_strikes,
    )

    # Since strikes (1) < max (2), it should be diverted to refinement
    assert len(processed_1.failed_hypotheses) == 0
    assert len(processed_1.hypotheses_needing_refinement) == 1
    assert (
        "Aggressive rushing fails because of early defense. (Strike 1/2 for archetype 'Aggressive Play')"
        in processed_1.hypotheses_needing_refinement
    )

    # Strike 2: Candidate fails again. LLM adds a failed hypothesis again
    old_journal_2 = processed_1
    new_journal_2 = ResearchJournal(
        failed_hypotheses=[
            "Aggressive rushing fails because of early defense.",
            "Rushing is absolutely too risky.",
        ],
        hypotheses_needing_refinement=old_journal_2.hypotheses_needing_refinement,
    )

    processed_2 = process_journal_failures(
        old_journal=old_journal_2,
        new_journal=new_journal_2,
        failed_archetype=failed_cand.archetype,
        concept_failure_counts=engine.concept_failure_counts,
        max_concept_strikes=engine.max_concept_strikes,
    )

    # Since strikes (2) >= max (2), the new failed hypotheses stay in failed_hypotheses (permanently blacklisted)
    assert len(processed_2.failed_hypotheses) == 2
    assert any(
        "Aggressive rushing fails because of early defense. (Final Strike 2/2 for archetype 'Aggressive Play')"
        in h
        for h in processed_2.failed_hypotheses
    )
    assert any(
        "Rushing is absolutely too risky. (Final Strike 2/2 for archetype 'Aggressive Play')"
        in h
        for h in processed_2.failed_hypotheses
    )

    # Partial strike entries for this archetype should have been cleaned up from hypotheses_needing_refinement
    assert len(processed_2.hypotheses_needing_refinement) == 0
