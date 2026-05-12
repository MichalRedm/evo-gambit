import re
import asyncio
from typing import List, Any

class LLMGeneticOperators:
    """
    Implements genetic operators using an LLM as the engine.
    """
    def __init__(self, llm):
        # We remove the strict BaseLLM type hint or import it 
        # to ensure it accepts your OllamaLLM instance.
        self.llm = llm

    async def crossover(self, ind1, ind2) -> str:
        prompt = f"""
        You are an expert AI programmer. You will be given two Python functions for a Tic-Tac-Toe/Gomoku strategy.
        Your task is to perform a "crossover" by combining their logic into a new, third function.
        
        Function 1:
        {ind1.source_code}

        Function 2:
        {ind2.source_code}

        Output ONLY the raw python code for the new function named `score_cell(board_state, cell_index)`.
        Do not include markdown blocks or explanations.
        """
        response = await self.llm.generate(prompt)
        return self._clean_code(response.content)

    async def mutate(self, ind) -> str:
        prompt = f"""
        You are an expert AI programmer. Perform a "mutation" by slightly modifying the following logic.
        Original Function:
        {ind.source_code}

        Output ONLY the raw python code for the new function named `score_cell(board_state, cell_index)`.
        """
        response = await self.llm.generate(prompt)
        return self._clean_code(response.content)

    def _clean_code(self, code: str) -> str:
        clean_code = code.strip()
        if "```python" in clean_code:
            match = re.search(r'```python(.*?)```', clean_code, re.DOTALL)
            if match:
                clean_code = match.group(1).strip()
        elif "```" in clean_code:
            clean_code = clean_code.replace("```", "").strip()
        return clean_code