import litellm
from .base import BaseLLM, LLMResponse


class LiteLLM(BaseLLM):
    """
    Unified LLM provider using LiteLLM.
    Supports 100+ providers (OpenAI, Anthropic, Gemini, Ollama, etc.)
    using a standardized interface.
    """

    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate a completion using LiteLLM's acompletion.

        Args:
            prompt: The input text.
            **kwargs: Model-specific arguments (temperature, max_tokens, etc.).
        """
        try:
            response = await litellm.acompletion(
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
                    if hasattr(response, "usage")
                    else {},
                    "finish_reason": response.choices[0].finish_reason,
                },
            )
        except Exception as e:
            raise RuntimeError(
                f"LiteLLM generation failed for {self.model_name}: {str(e)}"
            )
