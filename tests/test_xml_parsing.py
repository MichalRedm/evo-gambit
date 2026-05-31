from evo_gambit.evolution.llm_operators import parse_xml_strategy, StrategyOutput


def test_parse_xml_strategy_valid():
    raw_content = """
Here is my strategy:

<archetype_name>
Aggressive Tempo Rush
</archetype_name>

<explanation>
This strategy prioritizes attacking moves and planning.
</explanation>

<code>
def select_action(observation, legal_actions, engine, decision, memory):
    decision.update(legal_actions[0])
</code>
"""
    result = parse_xml_strategy(raw_content)
    assert isinstance(result, StrategyOutput)
    assert result.archetype_name == "Aggressive Tempo Rush"
    assert (
        result.explanation == "This strategy prioritizes attacking moves and planning."
    )
    assert (
        result.code
        == "def select_action(observation, legal_actions, engine, decision, memory):\n    decision.update(legal_actions[0])"
    )


def test_parse_xml_strategy_missing_tags():
    raw_content = """
<code>
def select_action(observation, legal_actions, engine, decision, memory):
    pass
</code>
"""
    result = parse_xml_strategy(raw_content)
    assert result.archetype_name == "Adaptive Strategy"
    assert result.explanation == "Evolved Strategy Candidate."
    assert (
        result.code
        == "def select_action(observation, legal_actions, engine, decision, memory):\n    pass"
    )


def test_parse_xml_strategy_markdown_fallback():
    raw_content = """
<archetype_name>Defensive Play</archetype_name>
<explanation>Wait and watch.</explanation>

```python
def select_action(observation, legal_actions, engine, decision, memory):
    return None
```
"""
    result = parse_xml_strategy(raw_content)
    assert result.archetype_name == "Defensive Play"
    assert result.explanation == "Wait and watch."
    assert (
        result.code
        == "def select_action(observation, legal_actions, engine, decision, memory):\n    return None"
    )


def test_parse_xml_strategy_raw_fallback():
    raw_content = "def select_action(observation):\n    pass"
    result = parse_xml_strategy(raw_content)
    assert result.archetype_name == "Adaptive Strategy"
    assert result.explanation == "Evolved Strategy Candidate."
    assert result.code == "def select_action(observation):\n    pass"
