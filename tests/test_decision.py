import pytest
from evo_gambit.evolution.decision import Decision


def test_decision_initial_random():
    legal_actions = [0, 1, 2]
    d = Decision(legal_actions)
    assert d.get() in legal_actions


def test_decision_update_legal():
    legal_actions = [0, 1, 2]
    d = Decision(legal_actions)
    assert d.update(1) is True
    assert d.get() == 1


def test_decision_update_illegal():
    legal_actions = [0, 1, 2]
    d = Decision(legal_actions)
    initial_move = d.get()
    assert d.update(5) is False
    assert d.get() == initial_move


def test_decision_empty_actions():
    d = Decision([])
    assert d.get() is None
    assert d.update(1) is False
