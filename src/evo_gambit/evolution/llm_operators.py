import re


class LLMGeneticOperators:
    """
    Implements genetic operators using an LLM as the engine.
    """

    def __init__(self, llm, game_context: str = ""):
        self.llm = llm
        self.game_context = game_context

    async def crossover(self, ind1, ind2) -> str:
        prompt = f"""
        You are an expert AI programmer. You are evolving a game strategy.
        {self.game_context}
        
        Your task is to perform a "crossover" by combining logic from two existing strategies into a new, superior strategy.
        
        Strategy 1:
        {ind1.source_code}

        Strategy 2:
        {ind2.source_code}

        Output ONLY the raw python code for a new function named `select_action(observation, legal_actions, engine, decision, memory)`.
        The function must take:
        - `observation`: A dictionary of visible game state. (Hidden info like opponent cards is MASKED).
        - `legal_actions`: A list of valid actions.
        - `engine`: The game engine instance for simulation.
          Available methods:
          - `engine.get_legal_actions(state_dict)`
          - `engine.apply_action(state_dict, move)` -> returns NEW state_dict
          - `engine.is_terminal(state_dict)` -> bool
          - `engine.get_reward(state_dict, player_id)` -> float
          **IMPORTANT**: To simulate, you must provide a FULL state dictionary. If the `observation` is missing fields, you must "patch" or "guess" them first!
        - `decision`: Object to store your best move (`decision.update(move)`).
          **ANYTIME PATTERN**: The `decision` object is PRE-INITIALIZED with a random legal move. Update it as soon as you find a better move.
        - `memory`: A dictionary that persists across all turns of a SINGLE match. Use it to track opponent patterns or count cards!
        
        Example Pattern:
        ```python
        def select_action(observation, legal_actions, engine, decision, memory):
            import random
            if 'count' not in memory: memory['count'] = 0
            # ... update memory, patch observation for simulation, call decision.update() ...
            return random.choice(legal_actions)
        ```
        """
        response = await self.llm.generate(prompt)
        return self._clean_code(response.content)

    async def mutate(self, ind) -> str:
        prompt = f"""
        You are an expert AI programmer. You are evolving a game strategy.
        {self.game_context}
        
        Perform a "mutation" by slightly modifying or improving the following logic.
        Original Strategy:
        {ind.source_code}

        Output ONLY the raw python code for a new function named `select_action(observation, legal_actions, engine, decision, memory)`.
        The function must take:
        - `observation`: A dictionary of visible game state. (Hidden info like opponent cards is MASKED).
        - `legal_actions`: A list of valid actions.
        - `engine`: The game engine instance for simulation.
          Available methods:
          - `engine.get_legal_actions(state_dict)`
          - `engine.apply_action(state_dict, move)` -> returns NEW state_dict
          - `engine.is_terminal(state_dict)` -> bool
          - `engine.get_reward(state_dict, player_id)` -> float
          **IMPORTANT**: To simulate, you must provide a FULL state dictionary. If the `observation` is missing fields, you must "patch" or "guess" them first!
        - `decision`: Object to store your best move (`decision.update(move)`).
          **ANYTIME PATTERN**: The `decision` object is PRE-INITIALIZED with a random legal move. Update it as soon as you find a better move.
        - `memory`: A dictionary that persists across all turns of a SINGLE match. Use it to track opponent patterns or count cards!

        Example Pattern:
        ```python
        def select_action(observation, legal_actions, engine, decision, memory):
            import random
            if 'count' not in memory: memory['count'] = 0
            # ... update memory, patch observation for simulation, call decision.update() ...
            return random.choice(legal_actions)
        ```
        """
        response = await self.llm.generate(prompt)
        return self._clean_code(response.content)

    def _clean_code(self, code: str) -> str:
        clean_code = code.strip()
        if "```python" in clean_code:
            match = re.search(r"```python(.*?)```", clean_code, re.DOTALL)
            if match:
                clean_code = match.group(1).strip()
        elif "```" in clean_code:
            clean_code = clean_code.replace("```", "").strip()
        return clean_code
