import instructor
from typing import List
from pydantic import BaseModel, Field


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

    def __init__(self, llm, game_context: str = ""):
        self.llm = llm  # This is the LiteLLM provider instance
        self.game_context = game_context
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
        prompt = f"""
        Analyze the following game rules and brainstorm {n} distinct, high-level strategic archetypes.
        Each archetype should have a clear goal (e.g., 'Defensive counter-play', 'Greedy resource capture').
        
        Game Rules:
        {self.game_context}
        """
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
        prompt = f"""
        Create a high-performance strategy for the following game.
        
        Strategy Archetype: {archetype}
        
        Game Context:
        {self.game_context}
        
        {self._strategy_interface_prompt}
        """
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
        print(f"  [Archetype: {result.archetype_name}] {result.explanation}")
        return result.code

    async def crossover(self, ind1, ind2) -> str:
        """Combines two strategies into a new one."""
        prompt = f"""
        Perform a 'crossover' by combining logic from two existing strategies into a new, superior strategy.
        
        Strategy 1:
        {ind1.source_code}

        Strategy 2:
        {ind2.source_code}

        {self._strategy_interface_prompt}
        """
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
        return result.code

    async def mutate(self, ind) -> str:
        """Mutates an existing strategy."""
        prompt = f"""
        Perform a 'mutation' by slightly modifying or improving the following logic.
        
        Original Strategy:
        {ind.source_code}

        {self._strategy_interface_prompt}
        """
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
        return result.code

    @property
    def _strategy_interface_prompt(self) -> str:
        """Standardized instructions for the select_action signature and behavior."""
        return """
        Your goal is to implement the `select_action(observation, legal_actions, engine, decision, memory)` function.
        
        Function Signature Rules:
        - `observation`: Visible game state dictionary.
        - `legal_actions`: List of valid moves.
        - `engine`: Game engine for simulation (apply_action, is_terminal, etc.).
        - `decision`: Anytime decision object. Use `decision.update(move)`.
        - `memory`: Persistent dictionary for the match duration.

        Implementation Requirements:
        - The `decision` object is PRE-INITIALIZED with a random move.
        - Call `decision.update(move)` as soon as you find an improvement.
        - Do NOT return early if you use loops; let the execution time limit handle it.
        - You must provide ONLY the code for the function.
        """
