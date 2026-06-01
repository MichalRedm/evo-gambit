import pytest
from unittest.mock import MagicMock
from evo_gambit.evolution.engine import EvolutionEngine, StrategyCandidate
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.game import RPSGame


class MockOperators:
    async def crossover(self, a, b):
        return a.code

    async def mutate(self, a):
        return a.code


@pytest.mark.asyncio
async def test_evolution_engine_init():
    game = RPSGame()
    operators = MockOperators()
    evaluator = StrategyEvaluator(game)
    engine = EvolutionEngine(game, operators, evaluator, population_size=5)

    assert engine.population_size == 5
    assert engine.evaluator.anchor.fitness.values[0] == 1200.0
    assert engine.hof.max_size == 20


@pytest.mark.asyncio
async def test_evolution_generation_elo_growth():
    # We'll use a mock game that always gives a win to p0 if p0 has a certain string in code
    game = RPSGame()
    # Mock get_reward to return 1.0 if 'win' in p0 code
    game.get_reward = MagicMock(return_value=1.0)  # type: ignore[method-assign]

    operators = MockOperators()
    evaluator = StrategyEvaluator(
        game,
        num_matches_pop=1,
        num_matches_hof=0,
        num_matches_anchor=1,
    )
    engine = EvolutionEngine(
        game,
        operators,
        evaluator,
        population_size=4,
    )

    initial_pop = [
        StrategyCandidate(
            f"def select_action(state, moves, engine): return moves[0] # {i}"
        )
        for i in range(4)
    ]

    # Run one generation
    new_pop = await engine.evolve_generation(initial_population=initial_pop)

    assert len(new_pop) == 4
    # Elo should have increased from 1200 (default start) because they won against the anchor
    for ind in new_pop:
        assert ind.fitness.values[0] > 1200.0

    # Check HoF
    assert len(engine.hof.members) == 1
    assert engine.hof.members[0].code == new_pop[0].code
