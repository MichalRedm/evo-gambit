import re
from typing import Any, Dict
from dataclasses import dataclass, field
from openai import OpenAI


@dataclass
class LLMResponse:
    content: str
    model_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class OllamaLLM:
    """LLM implementation using Ollama's OpenAI-compatible API."""

    def __init__(self, model_name: str, base_url: str = ""):
        self.model_name = model_name
        self.client = OpenAI(
            base_url=base_url,
            api_key="ollama",
        )

    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )

            content = response.choices[0].message.content
            return LLMResponse(
                content=content,
                model_name=self.model_name,
                metadata={
                    "usage": response.usage.model_dump()
                    if hasattr(response, "usage") and response.usage
                    else {}
                },
            )
        except Exception as e:
            raise RuntimeError(f"Ollama generation failed: {str(e)}")


class LLMStrategyLoader:
    def __init__(self, llm: OllamaLLM):
        self.llm = llm

    async def get_seed_from_llm(self) -> str:
        prompt = """
        You are an expert AI algorithm designer for a 9x9 Tic-Tac-Toe / Gomoku game.
        Write a Python function named `score_cell(board_state, cell_index)` that returns a float.
        Higher scores mean the cell is a better move.
        
        Inputs:
        - board_state: A list of 81 values representing the 9x9 board (None=empty, "X"=you, "O"=opponent).
        - cell_index: An integer from 0 to 80 representing the current cell to evaluate.
        
        Output ONLY the raw python code. Do not include markdown blocks, explanations, or print statements.
        """

        response = await self.llm.generate(prompt, temperature=0.2)
        clean_code = response.content.strip()

        # Regex to handle various markdown code block hallucinations
        if "```python" in clean_code:
            match = re.search(r"```python(.*?)```", clean_code, re.DOTALL)
            if match:
                clean_code = match.group(1).strip()
        elif "```" in clean_code:
            clean_code = clean_code.replace("```", "").strip()

        return clean_code
