import asyncio
import litellm
import random
import re
from .base import BaseLLM, LLMResponse
from .stats import global_usage_tracker


def litellm_success_callback(kwargs, response_obj, start_time, end_time):
    """Callback for successful LiteLLM requests."""
    print(f"DEBUG: Success callback triggered for {kwargs.get('model')}")
    usage = getattr(response_obj, "usage", {})
    usage_dict = {}
    if usage:
        usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else usage
    
    global_usage_tracker.update(usage_dict)
    print(f"DEBUG: Usage updated: {usage_dict}")


def litellm_failure_callback(kwargs, completion_obj, start_time, end_time):
    """Callback for failed LiteLLM requests."""
    print(f"DEBUG: Failure callback triggered for {kwargs.get('model')}")
    global_usage_tracker.mark_failure()


# Register global callbacks
litellm.success_callback = [litellm_success_callback]
litellm.async_success_callback = [litellm_success_callback]
litellm.failure_callback = [litellm_failure_callback]
litellm.async_failure_callback = [litellm_failure_callback]


class LiteLLM(BaseLLM):
    """
    Unified LLM provider using LiteLLM.
    Supports 100+ providers (OpenAI, Anthropic, Gemini, Ollama, etc.)
    using a standardized interface.
    """

    def __init__(
        self, model_name: str, max_concurrency: int = 5, request_delay: float = 0.0
    ):
        super().__init__(model_name)
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.request_delay = request_delay

    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate a completion using LiteLLM's acompletion.

        Args:
            prompt: The input text.
            **kwargs: Model-specific arguments (temperature, max_tokens, etc.).
        """
        max_retries = 5
        base_delay = 2.0

        for attempt in range(max_retries):
            async with self.semaphore:
                # Apply fixed per-request delay if specified
                if self.request_delay > 0:
                    await asyncio.sleep(self.request_delay)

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
                    error_msg = str(e).lower()
                    is_rate_limit = (
                        "429" in error_msg or "rate_limit_exceeded" in error_msg
                    )

                    if is_rate_limit and attempt < max_retries - 1:
                        # Exponential backoff with jitter
                        wait_time = (base_delay * (2**attempt)) + (random.random() * 2)

                        # Try to extract wait time from message if possible (e.g. "try again in 682.5ms")
                        match = re.search(r"try again in ([\d\.]+)s", error_msg)
                        if match:
                            wait_time = max(wait_time, float(match.group(1)) + 0.5)
                        elif "ms" in error_msg:
                            ms_match = re.search(r"try again in ([\d\.]+)ms", error_msg)
                            if ms_match:
                                wait_time = max(
                                    wait_time, (float(ms_match.group(1)) / 1000.0) + 0.5
                                )

                        await asyncio.sleep(wait_time)
                        continue

                    raise RuntimeError(
                        f"LiteLLM generation failed for {self.model_name}: {str(e)}"
                    )
