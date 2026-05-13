import os
import google.generativeai as genai
from .base import BaseLLM, LLMResponse


class GeminiLLM(BaseLLM):
    """LLM implementation using Google's Gemini API."""

    def __init__(self, model_name: str = "gemini-1.5-flash", api_key: str = None):
        super().__init__(model_name)
        api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY must be provided or set in environment.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        try:
            # Note: genai.GenerativeModel.generate_content is blocking,
            # should use async version in production.
            generation_config = genai.types.GenerationConfig(
                temperature=kwargs.get("temperature", 0.7),
                max_output_tokens=kwargs.get("max_tokens", 2048),
            )

            response = self.model.generate_content(
                prompt, generation_config=generation_config
            )

            return LLMResponse(
                content=response.text,
                model_name=self.model_name,
                metadata={
                    "candidates": len(response.candidates),
                    "prompt_feedback": str(response.prompt_feedback)
                    if hasattr(response, "prompt_feedback")
                    else {},
                },
            )
        except Exception as e:
            raise RuntimeError(f"Gemini generation failed: {str(e)}")
