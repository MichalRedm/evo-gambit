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

        Output ONLY the raw python code for a new function named `select_action(state, legal_actions, engine, decision)`.
        The function must take:
        - `state`: A dictionary representing the current game state. (Contains `current_player`, `turn`, etc.).
        - `legal_actions`: A list of valid actions you can choose from.
        - `engine`: The game engine instance. Use these methods for simulation:
          * `engine.get_legal_actions(state_dict)` -> list of moves
          * `engine.apply_action(state_dict, move)` -> returns NEW state_dict
          * `engine.is_terminal(state_dict)` -> bool
          * `engine.get_reward(state_dict, player_id)` -> float (1.0 = win, -1.0 = loss)
        - `decision`: A special object to store your best move.
          * `decision.update(move)` -> Returns True if move is legal and updated.
          * `decision.get()` -> Returns current best move.

        **CRITICAL**: This is an Anytime Algorithm. You might be terminated at any moment if you take too long. 
        Always call `decision.update(move)` as soon as you find a reasonable move, then continue searching for better ones (e.g., using iterative deepening).
        
        The function must return EXACTLY one element from the `legal_actions` list (as a fallback).
        Do not include markdown blocks or explanations.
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

        Output ONLY the raw python code for a new function named `select_action(state, legal_actions, engine, decision)`.
        The function must take:
        - `state`: A dictionary representing the current game state. (Contains `current_player`, `turn`, etc.).
        - `legal_actions`: A list of valid actions you can choose from.
        - `engine`: The game engine instance for simulation.
        - `decision`: A special object to store your best move.
          Methods:
          - `decision.update(move)` -> Returns True if move is legal and updated, False otherwise.
          - `decision.get()` -> Returns the current best move.

        **CRITICAL**: This is an Anytime Algorithm. You might be terminated at any moment if you take too long. 
        Always call `decision.update(move)` as soon as you find a reasonable move, then continue searching for better ones (e.g., using iterative deepening).
        
        The function must return EXACTLY one element from the `legal_actions` list (as a fallback).
        Do not include markdown blocks or explanations.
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
