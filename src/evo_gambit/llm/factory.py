from typing import Any, Dict, Optional
from loguru import logger
from .provider import LiteLLM

class LLMProviderFactory:
    """
    Factory for creating LLM provider instances.
    Centralizes configuration and instantiation logic.
    """

    @staticmethod
    def create(
        provider_type: str,
        model_name: str,
        max_concurrency: int = 5,
        request_delay: float = 0.0,
        **kwargs: Any
    ) -> Any:
        """
        Create an LLM provider instance.

        Args:
            provider_type: Type of provider (currently only 'litellm' is supported).
            model_name: Name of the model to use.
            max_concurrency: Maximum number of concurrent requests.
            request_delay: Delay between requests in seconds.
            **kwargs: Additional provider-specific configuration.
        """
        logger.info(f"Creating LLM provider: {provider_type} (model: {model_name})")
        
        if provider_type.lower() == "litellm":
            return LiteLLM(
                model_name=model_name,
                max_concurrency=max_concurrency,
                request_delay=request_delay,
                **kwargs
            )
        else:
            raise ValueError(f"Unsupported LLM provider type: {provider_type}")
