import os
import instructor
from typing import List, Any
from pydantic import BaseModel, Field
from loguru import logger
from jinja2 import Environment, FileSystemLoader


class StrategyOutput(BaseModel):
    """Structured output for a strategy generation."""

    archetype_name: str = Field(description="Short name for the strategy archetype.")
    explanation: str = Field(description="Brief explanation of the strategy's logic.")
    code: str = Field(
        description="The raw Python code for the select_action function. No markdown blocks."
    )


class ConceptList(BaseModel):
    """A list of strategic concepts for a game."""

    concepts: List[str] = Field(
        description="A list of unique strategic archetypes as plain strings. DO NOT return objects."
    )


class LLMGeneticOperators:
    """
    Implements genetic operators using Instructor for structured, model-agnostic workflows.
    """

    def __init__(self, llm: Any, game_context: str = ""):
        self.llm = llm  # This is the LiteLLM provider instance
        self.game_context = game_context

        # Setup Jinja2 environment
        template_dir = os.path.join(os.path.dirname(__file__), "..", "llm", "prompts")
        self.jinja_env = Environment(loader=FileSystemLoader(template_dir))

        # Initialize Instructor client with LiteLLM provider
        # Using MD_JSON mode for better compatibility across diverse models (e.g. Groq, Gemini)
        # that might not support Tool Calling 'required' mode perfectly.
        self.client = instructor.from_provider(
            "litellm/any",
            async_client=True,
            mode=instructor.Mode.MD_JSON,
        )

    async def generate_concepts(self, n: int) -> List[str]:
        """Generates N unique strategic archetypes for the game."""
        template = self.jinja_env.get_template("concepts.j2")
        prompt = template.render(n=n, game_context=self.game_context)

        result = await self.client.create(
            model=self.llm.model_name,
            messages=[
                {"role": "system", "content": "You are a game theory expert."},
                {"role": "user", "content": prompt},
            ],
            response_model=ConceptList,
            max_retries=3,
        )
        return result.concepts[:n]

    async def initialize(self, archetype: str = "Balanced play") -> str:
        """Generates a new strategy from scratch based on a specific archetype."""
        template = self.jinja_env.get_template("initialize.j2")
        prompt = template.render(archetype=archetype, game_context=self.game_context)

        result = await self.client.create(
            model=self.llm.model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert game strategy developer.",
                },
                {"role": "user", "content": prompt},
            ],
            response_model=StrategyOutput,
            max_retries=3,
        )
        # Log the archetype generated
        logger.info(
            f"Initialized strategy: [Archetype: {result.archetype_name}] {result.explanation}"
        )
        return result.code

    async def crossover(self, ind1: Any, ind2: Any) -> str:
        """Combines two strategies into a new one."""
        template = self.jinja_env.get_template("crossover.j2")
        prompt = template.render(code1=ind1.source_code, code2=ind2.source_code)

        result = await self.client.create(
            model=self.llm.model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert game strategy developer.",
                },
                {"role": "user", "content": prompt},
            ],
            response_model=StrategyOutput,
            max_retries=3,
        )
        logger.info(
            f"Crossover complete: [Archetype: {result.archetype_name}] {result.explanation}"
        )
        return result.code

    async def mutate(self, ind: Any) -> str:
        """Mutates an existing strategy."""
        template = self.jinja_env.get_template("mutate.j2")
        prompt = template.render(code=ind.source_code)

        result = await self.client.create(
            model=self.llm.model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert game strategy developer.",
                },
                {"role": "user", "content": prompt},
            ],
            response_model=StrategyOutput,
            max_retries=3,
        )
        logger.info(
            f"Mutation complete: [Archetype: {result.archetype_name}] {result.explanation}"
        )
        return result.code

