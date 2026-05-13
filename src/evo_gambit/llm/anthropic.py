import os
from anthropic import Anthropic
from .base import BaseLLM, LLMResponse


class AnthropicLLM(BaseLLM):
    """LLM implementation using Anthropic's Claude API."""

    def __init__(
        self, model_name: str = "claude-3-haiku-20240307", api_key: str = None
    ):
        super().__init__(model_name)
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY must be provided or set in environment."
            )
        self.client = Anthropic(api_key=api_key)

    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=kwargs.get("max_tokens", 1024),
                temperature=kwargs.get("temperature", 0.7),
                messages=[{"role": "user", "content": prompt}],
            )

            return LLMResponse(
                content=response.content[0].text,
                model_name=self.model_name,
                metadata={
                    "usage": response.usage.model_dump()
                    if hasattr(response, "usage")
                    else {}
                },
            )
        except Exception as e:
            raise RuntimeError(f"Anthropic generation failed: {str(e)}")
