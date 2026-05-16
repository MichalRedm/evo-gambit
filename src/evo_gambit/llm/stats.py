from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class LLMUsageTracker:
    """
    A simple observer class to track LLM usage statistics.
    """

    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost: float = 0.0
    failed_requests: int = 0
    cached_requests: int = 0

    def update(self, usage_data: Dict[str, Any], is_cache: bool = False):
        """Updates the counters with data from a successful LiteLLM response."""
        self.total_requests += 1
        if is_cache:
            self.cached_requests += 1

        self.total_prompt_tokens += usage_data.get("prompt_tokens", 0)
        self.total_completion_tokens += usage_data.get("completion_tokens", 0)

        # LiteLLM sometimes provides cost
        self.total_cost += usage_data.get("total_cost", 0.0)

    def mark_failure(self):
        """Increments the failure counter."""
        self.failed_requests += 1

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens


# Global singleton for the session
global_usage_tracker = LLMUsageTracker()
