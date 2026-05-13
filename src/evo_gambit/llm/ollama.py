import re
from openai import OpenAI
from .base import BaseLLM, LLMResponse


class OllamaLLM(BaseLLM):
    """LLM implementation using Ollama's OpenAI-compatible API."""

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434/v1"):
        super().__init__(model_name)
        self.client = OpenAI(
            base_url=base_url,
            api_key="ollama",
        )

    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        try:
            # Note: client.chat.completions.create is synchronous in standard OpenAI client,
            # but we can wrap it or use AsyncOpenAI.
            # For simplicity in this demo, we'll keep it synchronous for now or assume a threaded call if needed.
            # In a real async app, we should use AsyncOpenAI.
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
    """Helper to load initial strategies using an LLM."""

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    async def get_seed_from_llm(self, game_description: str = "") -> str:
        prompt = f"""
        You are an expert AI algorithm designer for a game.
        {game_description}
        
        Write a Python function named `score_cell(board_state, cell_index)` that returns a float.
        Higher scores mean the cell is a better move.
        
        Inputs:
        - board_state: A list representing the board state (indices match the game's logic).
        - cell_index: An integer representing the current cell to evaluate.
        
        Output ONLY the raw python code. Do not include markdown blocks, explanations, or print statements.
        """

        response = await self.llm.generate(prompt, temperature=0.2)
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
