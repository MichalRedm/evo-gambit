import pytest
from unittest.mock import AsyncMock, MagicMock
from evo_gambit.evolution.engine import EvolutionEngine, StrategyCandidate
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.game import RPSGame


@pytest.mark.asyncio
async def test_mutation_selection_tiers_and_stagnation():
    game = RPSGame()

    # Mock operators to capture the mutation_type argument
    mock_operators = MagicMock()
    mock_operators.mutate = AsyncMock(
        return_value=MagicMock(
            code="def select_action(): pass",
            archetype_name="Test",
            explanation="Test",
        )
    )

    # Mock evaluator to not actually play matches but keep population intact
    evaluator = StrategyEvaluator(game)
    evaluator.evaluate_individual = MagicMock()  # type: ignore[method-assign]

    engine = EvolutionEngine(
        game=game,
        operators=mock_operators,
        evaluator=evaluator,
        population_size=10,
    )

    # Create 10 candidates with specific Elo values and birth generations
    # Elos: 1500 (Top 1), 1400 (Top 2), 1300 (Top 3), 1250, 1200, 1150, 1100, 1050, 1000, 900
    # Birth generations:
    # 0 (generation 0, at gen 2 is stagnant: 2 - 0 = 2 >= 2)
    # 1 (generation 1, at gen 2 is NOT stagnant: 2 - 1 = 1 < 2)

    population = [
        StrategyCandidate(
            "code0", archetype="A", generation=0
        ),  # 0: Elo 1500, stagnant, but top 30% -> micro
        StrategyCandidate(
            "code1", archetype="B", generation=0
        ),  # 1: Elo 1400, stagnant, but top 30% -> micro
        StrategyCandidate(
            "code2", archetype="C", generation=0
        ),  # 2: Elo 1300, stagnant, but top 30% -> micro
        StrategyCandidate(
            "code3", archetype="D", generation=0
        ),  # 3: Elo 1250, stagnant -> macro
        StrategyCandidate(
            "code4", archetype="E", generation=1
        ),  # 4: Elo 1200, not stagnant, middle -> micro
        StrategyCandidate(
            "code5", archetype="F", generation=1
        ),  # 5: Elo 1150, not stagnant, middle -> micro
        StrategyCandidate(
            "code6", archetype="G", generation=1
        ),  # 6: Elo 1100, not stagnant, bottom 50% -> macro
        StrategyCandidate(
            "code7", archetype="H", generation=1
        ),  # 7: Elo 1050, not stagnant, bottom 50% -> macro
        StrategyCandidate(
            "code8", archetype="I", generation=1
        ),  # 8: Elo 1000, not stagnant, bottom 50% -> macro
        StrategyCandidate(
            "code9", archetype="J", generation=1
        ),  # 9: Elo 900, not stagnant, bottom 50% -> macro
    ]

    elos = [
        1500.0,
        1400.0,
        1300.0,
        1250.0,
        1200.0,
        1150.0,
        1100.0,
        1050.0,
        1000.0,
        900.0,
    ]
    for ind, elo in zip(population, elos):
        ind.fitness.values = (elo,)
        ind.fitness.valid = True

    engine.population = population
    engine._initial_evaluated = True

    # We will trigger the evolve_generation method with gen_idx=2
    # In order to test specific mutation selection, we can mock random.random to always mutate
    import random

    original_random = random.random
    random.random = lambda: 0.9  # type: ignore[method-assign] # > 0.6, so it selects mutation instead of crossover

    try:
        # Mock _tournament_selection to return all of them in order
        engine._tournament_selection = MagicMock(return_value=population)  # type: ignore[method-assign]

        await engine.evolve_generation(gen_idx=2)

        # Check that mock_operators.mutate was called with correct mutation_types
        calls = mock_operators.mutate.call_args_list
        assert len(calls) == 10

        # Map parent to call arguments
        # each call is: mutate(a, journal=..., mutation_type=...)
        for i, call in enumerate(calls):
            parent = call[0][0]
            mut_type = call[1]["mutation_type"]
            elo = parent.fitness.values[0]
            stagnant = (2 - parent.generation) >= 2

            # Verify tiers
            if elo >= 1300.0:  # Top 30%
                assert mut_type == "micro", f"Expected micro for top tier Elo {elo}"
            elif elo < 1150.0:  # Bottom 50%
                assert mut_type == "macro", f"Expected macro for bottom tier Elo {elo}"
            elif stagnant:  # Middle tier but stagnant
                assert mut_type == "macro", (
                    f"Expected macro for stagnant parent Elo {elo}"
                )
            else:  # Middle tier and not stagnant
                assert mut_type == "micro", (
                    f"Expected micro for middle tier, non-stagnant Elo {elo}"
                )

    finally:
        random.random = original_random
