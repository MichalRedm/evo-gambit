import pytest
import os
import json
import tempfile
from typer.testing import CliRunner
from unittest.mock import MagicMock, AsyncMock

from evo_gambit.cli import app, configure_logging
from evo_gambit.evolution.engine import EvolutionEngine, StrategyCandidate
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.game import RPSGame


def test_configure_logging():
    """Verify configure_logging properly separates console output and populates log file."""
    from loguru import logger

    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test_run.log")
        try:
            # Should execute successfully without throwing errors
            configure_logging(log_file=log_file, log_level="DEBUG")
            logger.info("Test logging message")

            # Verify log file is created and contains the message
            assert os.path.exists(log_file)
            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()
                assert "Test logging message" in content
        finally:
            logger.remove()


def test_view_command():
    """Verify that the view CLI command successfully loads, parses and displays strategy data with Rich panels."""
    runner = CliRunner()

    with tempfile.TemporaryDirectory() as tmpdir:
        strat_path = os.path.join(tmpdir, "test_strat.json")

        # Generate a test strategy JSON
        strat_data = {
            "code": "def select_action(observation, legal_actions, engine, decision, memory): return legal_actions[0]",
            "archetype": "Test Strategy",
            "explanation": "A dummy strategy for testing the view command.",
            "generation": 2,
            "age": 1,
            "fitness": {"elo": 1250.0, "valid": True, "timestamp": 123456789.0},
        }
        with open(strat_path, "w", encoding="utf-8") as f:
            json.dump(strat_data, f)

        # Test loading and printing strategy details
        result = runner.invoke(app, ["view", strat_path])
        assert result.exit_code == 0
        assert "Test Strategy" in result.stdout
        assert "1250.0" in result.stdout
        assert "select_action" in result.stdout


@pytest.mark.asyncio
async def test_evolution_engine_callbacks():
    """Verify that EvolutionEngine correctly triggers progress and candidate strategy callbacks during evolution."""
    game = RPSGame()

    # Mock operators
    mock_operators = MagicMock()
    mock_operators.crossover = AsyncMock(
        return_value=MagicMock(
            code="def crossover_strat(): pass",
            archetype_name="Crossover Hybrid",
            explanation="Crossover strategic hypothesis.",
        )
    )
    mock_operators.mutate = AsyncMock(
        return_value=MagicMock(
            code="def mutate_strat(): pass",
            archetype_name="Mutation Mutant",
            explanation="Mutated strategic hypothesis.",
        )
    )

    evaluator = StrategyEvaluator(game)
    engine = EvolutionEngine(game, mock_operators, evaluator, population_size=2)

    # Set up some dummy candidates
    c1 = StrategyCandidate("def p1(): pass", archetype="P1")
    c2 = StrategyCandidate("def p2(): pass", archetype="P2")
    initial_pop = [c1, c2]

    progress_calls = []
    candidate_calls = []

    def progress_cb(description, best_elo=None, best_name=None):
        progress_calls.append((description, best_elo, best_name))

    def candidate_cb(candidate, origin, status, err=None):
        candidate_calls.append((candidate, origin, status, err))

    # Evolve 1 generation
    engine.population = initial_pop
    # Pre-evaluate so engine doesn't re-run first pass
    for ind in engine.population:
        engine.evaluate_individual(ind)
    engine._initial_evaluated = True

    await engine.evolve(
        gens=1,
        initial_population=initial_pop,
        progress_callback=progress_cb,
        candidate_callback=candidate_cb,
    )

    # Assertions
    assert len(progress_calls) > 0
    # Generation and Completed Generation calls
    assert any("Generation 1" in desc for desc, _, _ in progress_calls)
    assert any("Completed Generation 1" in desc for desc, _, _ in progress_calls)

    # Candidate callbacks should be invoked for crossover and mutation offspring
    assert len(candidate_calls) > 0
    # Validate crossover and mutation statuses
    origins = [origin for _, origin, status, _ in candidate_calls if status == "valid"]
    assert "crossover" in origins or "mutation" in origins


@pytest.mark.asyncio
async def test_autoresearch_engine_callbacks():
    """Verify that AutoresearchEngine triggers progress and candidate callbacks during strategic search runs."""
    game = RPSGame()
    evaluator = StrategyEvaluator(
        game,
        num_matches_pop=1,
        num_matches_hof=0,
        num_matches_anchor=1,
    )

    # Mock LLM and operators
    mock_llm = MagicMock()
    mock_llm.generate_structured = AsyncMock()

    from evo_gambit.evolution.autoresearch import (
        ResearchJournal,
        LLMAutoresearchOperators,
        AutoresearchEngine,
    )
    from evo_gambit.evolution.llm_operators import StrategyOutput

    mock_init_journal = ResearchJournal(
        lessons_learned=[],
        failed_hypotheses=[],
        successful_concepts=[],
        next_ideas_to_try=["Idea One"],
    )

    mock_candidate_output = StrategyOutput(
        archetype_name="Idea One Modified",
        explanation="Candidate strategy generated by Autoresearch.",
        code="""def select_action(observation, legal_actions, engine, decision, memory):
    # Dynamic tie-breaker to prevent flatline detection
    my_move = legal_actions[hash(str(observation)) % len(legal_actions)]
    decision.update(my_move)""",
    )

    mock_updated_journal = ResearchJournal(
        lessons_learned=["Learned that Idea One is good"],
        failed_hypotheses=[],
        successful_concepts=["Idea One"],
        next_ideas_to_try=[],
    )

    mock_llm.generate_structured.side_effect = [
        mock_init_journal,
        mock_candidate_output,
        mock_updated_journal,
    ]

    operators = LLMAutoresearchOperators(
        llm=mock_llm, game_context=game.get_rules(), game=game
    )

    operators.initialize = AsyncMock(  # type: ignore[method-assign]
        return_value=StrategyOutput(
            archetype_name="Seed strategy",
            explanation="Initial random seed",
            code="""def select_action(observation, legal_actions, engine, decision, memory):
    my_move = legal_actions[hash(str(observation)) % len(legal_actions)]
    decision.update(my_move)""",
        )
    )

    engine = AutoresearchEngine(
        game=game,
        operators=operators,
        evaluator=evaluator,
        hof_max_size=5,
    )

    progress_calls = []
    candidate_calls = []

    def progress_cb(description, best_elo=None, best_name=None):
        progress_calls.append((description, best_elo, best_name))

    def candidate_cb(candidate, origin, status, err=None):
        candidate_calls.append((candidate, origin, status, err))

    best_strategy = await engine.search(
        iters=1, progress_callback=progress_cb, candidate_callback=candidate_cb
    )

    # Verify callbacks
    assert best_strategy is not None
    assert len(progress_calls) > 0
    assert any(
        "Brainstormed initial hypotheses" in desc for desc, _, _ in progress_calls
    )
    assert any("Iteration 1" in desc for desc, _, _ in progress_calls)

    assert len(candidate_calls) > 0
    # Seed strategy candidate callback
    assert any(
        origin == "initial" and status == "valid"
        for _, origin, status, _ in candidate_calls
    )
    # Autoresearch generated strategy candidate callback
    assert any(
        origin == "autoresearch" and status == "valid"
        for _, origin, status, _ in candidate_calls
    )


def test_dashboard_render_with_group():
    """Verify that Dashboard does not convert rich group to raw string and renders without error."""
    from evo_gambit.cli import Dashboard

    db = Dashboard("tictactoe", "ollama/phi3")
    db.update_stats(generation=1, best_elo=1200.0, best_name="TestStrat")
    db.log_activity("Test Activity Message")

    # Refresh the layout to trigger panel construction
    db.refresh_layout()

    # Retrieve the footer panel content and verify it doesn't contain "<rich.console.Group" string
    footer = db.layout["footer"].renderable
    assert footer is not None

    # Render the layout or footer to text to ensure no Group object representation is printed
    from rich.console import Console

    console = Console(color_system=None)
    with console.capture() as capture:
        console.print(footer)

    rendered_text = capture.get()
    assert "Test Activity Message" in rendered_text
    assert "<rich.console.Group" not in rendered_text
