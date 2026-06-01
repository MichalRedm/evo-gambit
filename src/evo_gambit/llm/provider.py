import asyncio
import litellm
import random
import re
import hashlib
import json
import os
import instructor
from typing import Any, Dict, Type, TypeVar, Optional
from loguru import logger
from pydantic import BaseModel
from .base import BaseLLM, LLMResponse
from .stats import global_usage_tracker

T = TypeVar("T", bound=BaseModel)

CACHE_DIR = ".cache/llm"


def litellm_success_callback(
    kwargs: Dict[str, Any], response_obj: Any, start_time: Any, end_time: Any
):
    """Callback for successful LiteLLM requests."""
    logger.debug(f"LiteLLM Success: {kwargs.get('model')}")
    usage = getattr(response_obj, "usage", {})
    usage_dict: Dict[str, Any] = {}
    if usage:
        usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else usage

    global_usage_tracker.update(usage_dict)
    logger.debug(f"Usage updated: {usage_dict}")


def litellm_failure_callback(
    kwargs: Dict[str, Any], completion_obj: Any, start_time: Any, end_time: Any
):
    """Callback for failed LiteLLM requests."""
    logger.error(f"LiteLLM Failure: {kwargs.get('model')}")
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

        # Initialize Instructor client
        self.client = instructor.from_provider(
            "litellm/any",
            async_client=True,
            mode=instructor.Mode.MD_JSON,
        )

        # Ensure cache directory exists
        if not os.path.exists(CACHE_DIR):
            os.makedirs(CACHE_DIR, exist_ok=True)

    def _get_cache_path(self, prompt: str, **kwargs: Any) -> str:
        """Generates a unique cache path for a given prompt and parameters."""
        data = {"prompt": prompt, "model": self.model_name, **kwargs}
        cache_key = hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest()
        return os.path.join(CACHE_DIR, f"{cache_key}.json")

    async def generate(
        self, prompt: str, system_prompt: Optional[str] = None, **kwargs: Any
    ) -> LLMResponse:
        """
        Generate a completion using LiteLLM's acompletion with disk-based caching.
        """
        cache_path = self._get_cache_path(prompt, system_prompt=system_prompt, **kwargs)

        # Try loading from cache
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                logger.debug(f"Cache hit for prompt: {cache_path}")
                response = LLMResponse(**cached_data)

                # Update global stats for cache hit
                global_usage_tracker.update(
                    response.metadata.get("usage", {}), is_cache=True
                )

                return response
            except Exception as e:
                logger.warning(f"Failed to load cache from {cache_path}: {e}")

        max_retries = 5
        base_delay = 2.0

        for attempt in range(max_retries):
            async with self.semaphore:
                # Apply fixed per-request delay if specified
                if self.request_delay > 0:
                    await asyncio.sleep(self.request_delay)

                try:
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": prompt})

                    response = await litellm.acompletion(
                        model=self.model_name,
                        messages=messages,
                        **kwargs,
                    )

                    content = response.choices[0].message.content
                    result = LLMResponse(
                        content=content,
                        model_name=self.model_name,
                        metadata={
                            "usage": response.usage.model_dump()
                            if hasattr(response, "usage")
                            else {},
                            "finish_reason": response.choices[0].finish_reason,
                        },
                    )

                    # Save to cache
                    try:
                        with open(cache_path, "w", encoding="utf-8") as f:
                            json.dump(
                                result.model_dump(), f, ensure_ascii=False, indent=2
                            )
                        logger.debug(f"Saved response to cache: {cache_path}")
                    except Exception as e:
                        logger.warning(f"Failed to save cache to {cache_path}: {e}")

                    return result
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
        raise RuntimeError(
            f"LiteLLM generation failed for {self.model_name}: Max retries exceeded"
        )

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "You are a game theory expert.",
        **kwargs: Any,
    ) -> T:
        """
        Generate a structured completion using Instructor with disk-based caching.
        """
        cache_path = self._get_cache_path(
            prompt, response_model=str(response_model), **kwargs
        )

        # Try loading from cache
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                logger.debug(f"Structured Cache hit: {cache_path}")

                # Update global stats for cache hit
                global_usage_tracker.update(
                    cached_data.get("_usage", {}), is_cache=True
                )

                return response_model.model_validate(cached_data["data"])
            except Exception as e:
                logger.warning(
                    f"Failed to load structured cache from {cache_path}: {e}"
                )

        async with self.semaphore:
            if self.request_delay > 0:
                await asyncio.sleep(self.request_delay)

            try:
                result, completion = await self.client.create_with_completion(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    response_model=response_model,
                    **kwargs,
                )

                # Extract usage dict from completion
                usage = getattr(completion, "usage", {})
                usage_dict: Dict[str, Any] = (
                    usage.model_dump() if hasattr(usage, "model_dump") else usage
                )

                # Update global usage tracker
                global_usage_tracker.update(usage_dict)

                # Save to cache with real usage statistics
                cache_entry = {
                    "data": result.model_dump(),
                    "_usage": usage_dict,
                }

                try:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(cache_entry, f, ensure_ascii=False, indent=2)
                except Exception as e:
                    logger.warning(f"Failed to save structured cache: {e}")

                return result
            except Exception as e:
                raise RuntimeError(
                    f"Instructor generation failed for {self.model_name}: {str(e)}"
                )
