import asyncio
import litellm
from .base import BaseLLM, LLMResponse


class LiteLLM(BaseLLM):
    """
    Unified LLM provider using LiteLLM.
    Supports 100+ providers (OpenAI, Anthropic, Gemini, Ollama, etc.)
    using a standardized interface.
    """

    def __init__(self, model_name: str, max_concurrency: int = 5):
        super().__init__(model_name)
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate a completion using LiteLLM's acompletion.

        Args:
            prompt: The input text.
            **kwargs: Model-specific arguments (temperature, max_tokens, etc.).
        """
        max_retries = 3
        retry_delay = 2

        for attempt in range(max_retries):
            async with self.semaphore:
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
                    # Check for rate limit error (status 429)
                    is_rate_limit = (
                        "429" in str(e) or "rate_limit_exceeded" in str(e).lower()
                    )

                    if is_rate_limit and attempt < max_retries - 1:
                        wait_time = retry_delay * (2**attempt)
                        await asyncio.sleep(wait_time)
                        continue

                    raise RuntimeError(
                        f"LiteLLM generation failed for {self.model_name}: {str(e)}"
                    )
