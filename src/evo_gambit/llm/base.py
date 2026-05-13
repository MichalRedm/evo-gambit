from abc import ABC, abstractmethod
from pydantic import BaseModel
from typing import Any, Dict


class LLMResponse(BaseModel):
    """Container for LLM output."""

    content: str
    model_name: str
    metadata: Dict[str, Any] = {}


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate a completion for the given prompt.

        Args:
            prompt: The input text for the LLM.
            **kwargs: Provider-specific arguments (temperature, max_tokens, etc.).

        Returns:
            An LLMResponse object.
        """
        pass

    @abstractmethod
    async def generate_weights(
        self, population_size: int, board_size: int, seed_prompt: str = ""
    ) -> LLMResponse:
        """
        Generate initial strategy weights as a JSON array of arrays.
        """
        pass
