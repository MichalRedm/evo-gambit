import pytest
from unittest.mock import AsyncMock, MagicMock

from evo_gambit.evolution.validator import StrategyValidator, StrategyValidationError
from evo_gambit.evolution.llm_operators import LLMGeneticOperators, StrategyOutput
from evo_gambit.game.tictactoe import TicTacToeGame
from evo_gambit.game.cheater import CheaterGame


def test_clean_code():
    validator = StrategyValidator()

    # 1. Test markdown stripping
    code_with_md = "```python\ndef select_action():\n    pass\n```"
    assert validator.clean_code(code_with_md) == "def select_action():\n    pass"

    # 2. Test nonexistent decision method fixes
    code_with_bugs = """
def select_action():
    decision.set(5)
    decision.current = 10
    decision.set_best_move(12)
    decision.select(3)
"""
    cleaned = validator.clean_code(code_with_bugs)
    assert "decision.update(5)" in cleaned
    assert "decision.update(10)" in cleaned
    assert "decision.update(12)" in cleaned
    assert "decision.update(3)" in cleaned


def test_check_ast_valid():
    validator = StrategyValidator()
    valid_code = """
def select_action(observation, legal_actions, engine, decision, memory):
    import math
    x = math.sin(1.0)
    decision.update(legal_actions[0])
"""
    # Should not raise
    validator.check_ast(valid_code)


def test_check_ast_syntax_error():
    validator = StrategyValidator()
    invalid_syntax = """
def select_action():
    if True
        pass
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.check_ast(invalid_syntax)
    assert "Syntax Error" in str(exc.value)


def test_check_ast_missing_select_action():
    validator = StrategyValidator()
    missing_func = """
def helper_func():
    pass
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.check_ast(missing_func)
    assert "API Violation" in str(exc.value)


def test_check_ast_security_import_violation():
    validator = StrategyValidator()
    bad_import = """
def select_action():
    import os
    os.system("ls")
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.check_ast(bad_import)
    assert "Security Violation" in str(exc.value)
    assert "module 'os' is prohibited" in str(exc.value)


def test_check_ast_security_from_import_violation():
    validator = StrategyValidator()
    bad_from_import = """
def select_action():
    from subprocess import Popen
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.check_ast(bad_from_import)
    assert "Security Violation" in str(exc.value)
    assert "from module 'subprocess' is prohibited" in str(exc.value)


def test_check_ast_security_builtin_violation():
    validator = StrategyValidator()
    bad_builtin = """
def select_action():
    eval("1 + 1")
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.check_ast(bad_builtin)
    assert "Security Violation" in str(exc.value)
    assert "dangerous built-in function 'eval'" in str(exc.value)


def test_check_static_types_mismatch():
    game = CheaterGame()
    validator = StrategyValidator(game=game)

    # pending_check is bool, comparing to "yes" (str) is a type mismatch
    mismatch_code = """
def select_action(observation, legal_actions, engine, decision, memory):
    if observation["pending_check"] == "yes":
        decision.update(legal_actions[0])
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.check_static_types(mismatch_code)
    assert "Static Type-Checking Failed" in str(exc.value)
    assert "comparison-overlap" in str(exc.value)


def test_dry_run_success():
    game = TicTacToeGame()
    validator = StrategyValidator(game=game)

    valid_code = """
def select_action(observation, legal_actions, engine, decision, memory):
    my_move = legal_actions[hash(str(observation)) % len(legal_actions)]
    decision.update(my_move)
"""
    # Should compile and execute on states without error
    validator.dry_run(valid_code)


def test_dry_run_runtime_exception():
    game = TicTacToeGame()
    validator = StrategyValidator(game=game)

    # Using an undefined variable
    buggy_code = """
def select_action(observation, legal_actions, engine, decision, memory):
    x = undefined_variable
    my_move = legal_actions[hash(str(observation)) % len(legal_actions)]
    decision.update(my_move)
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.dry_run(buggy_code)
    assert "Runtime Exception" in str(exc.value)
    assert "NameError" in str(exc.value)


def test_dry_run_logic_error():
    game = TicTacToeGame()
    validator = StrategyValidator(game=game)

    # Selecting an illegal move not in moves list
    bad_move_code = """
def select_action(observation, legal_actions, engine, decision, memory):
    decision.update(999) # 999 is never a legal move
"""
    with pytest.raises(StrategyValidationError) as exc:
        validator.dry_run(bad_move_code)
    assert "Logic Error" in str(exc.value)
    assert "selected an illegal move" in str(exc.value)


@pytest.mark.asyncio
async def test_operator_self_correction_retry():
    # Setup mock LiteLLM
    mock_llm = MagicMock()

    # First response: buggy syntax error
    output1 = StrategyOutput(
        archetype_name="Buggy Archetype",
        explanation="Trying initial generate",
        code="def select_action():\n    if True\n        pass",  # missing colon
    )

    # Second response: correct strategy
    output2 = StrategyOutput(
        archetype_name="Fixed Archetype",
        explanation="Repaired syntax error",
        code="def select_action(observation, legal_actions, engine, decision, memory):\n    my_move = legal_actions[hash(str(observation)) % len(legal_actions)]\n    decision.update(my_move)",
    )

    # LiteLLM generate_structured is async
    mock_llm.generate_structured = AsyncMock(side_effect=[output1, output2])

    game = TicTacToeGame()
    operators = LLMGeneticOperators(
        llm=mock_llm, game_context=game.get_rules(), game=game
    )

    # Run initialize. It should run once, fail validation, trigger self-correction,
    # succeed on second run, and return the repaired StrategyOutput candidate!
    result = await operators.initialize(archetype="Fixed Archetype")

    assert result.archetype_name == "Fixed Archetype"
    assert "decision.update" in result.code
    # generate_structured should have been called twice
    assert mock_llm.generate_structured.call_count == 2


def test_dry_run_anytime_strategy_success():
    game = TicTacToeGame()
    # Use a tiny time limit to trigger timeout quickly
    validator = StrategyValidator(game=game, time_limit=0.01)

    # Strategy that registers a move immediately, then loops to exceed time limit
    anytime_code = """
def select_action(observation, legal_actions, engine, decision, memory):
    import time
    my_move = legal_actions[hash(str(observation)) % len(legal_actions)]
    decision.update(my_move)
    start = time.time()
    while time.time() - start < 0.1:
        pass
"""
    # This should pass without raising StrategyValidationError
    # because decision.update() was called!
    validator.dry_run(anytime_code)


def test_dry_run_anytime_strategy_failure_no_update():
    game = TicTacToeGame()
    # Use a tiny time limit to trigger timeout quickly
    validator = StrategyValidator(game=game, time_limit=0.01)

    # Strategy that loops to exceed time limit without registering any move
    buggy_code = """
def select_action(observation, legal_actions, engine, decision, memory):
    import time
    start = time.time()
    while time.time() - start < 0.1:
        pass
"""
    # This should raise StrategyValidationError since decision.update was never called
    with pytest.raises(StrategyValidationError) as exc:
        validator.dry_run(buggy_code)
    assert "Performance Error" in str(exc.value)
    assert "took too long to select an action" in str(exc.value)
