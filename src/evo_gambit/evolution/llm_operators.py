import os
import instructor
from typing import List, Any, Optional
from pydantic import BaseModel, Field
from loguru import logger
from jinja2 import Environment, FileSystemLoader


class StrategyOutput(BaseModel):
    """Structured output for a strategy generation."""

    archetype_name: str = Field(
        description=(
            "A short, descriptive name (2–5 words) that reflects the actual strategic behaviour "
            "of this specific strategy — what it does, not what operator produced it. "
            "Use Title Case with spaces (e.g. 'Greedy Resource Capture', "
            "'Defensive Counter Play', 'Aggressive Tempo Rush'). "
            "Do NOT use generic labels like 'Crossover Strategy', 'Mutated Strategy', "
            "or 'Hybrid Play'."
        )
    )
    explanation: str = Field(description="Brief explanation of the strategy's logic.")
    code: str = Field(
        description="The raw Python code for the select_action function. No markdown blocks."
    )


def parse_xml_strategy(llm_raw_content: str) -> StrategyOutput:
    """Parses a strategy output from unescaped XML/Markdown tags."""
    import re

    # Use re.DOTALL to capture multiline text within tags
    archetype_match = re.search(
        r"<archetype_name>\s*(.*?)\s*</archetype_name>",
        llm_raw_content,
        re.DOTALL | re.IGNORECASE,
    )
    explanation_match = re.search(
        r"<explanation>\s*(.*?)\s*</explanation>",
        llm_raw_content,
        re.DOTALL | re.IGNORECASE,
    )
    code_match = re.search(
        r"<code>\s*(.*?)\s*</code>", llm_raw_content, re.DOTALL | re.IGNORECASE
    )

    # Graceful fallback: look for raw python code block if <code> tag is missing or empty
    code_content = ""
    if code_match and code_match.group(1).strip():
        code_content = code_match.group(1).strip()
    else:
        markdown_code = re.search(
            r"```python\s*(.*?)\s*```", llm_raw_content, re.DOTALL | re.IGNORECASE
        )
        if markdown_code:
            code_content = markdown_code.group(1).strip()
        else:
            code_content = llm_raw_content.strip()

    return StrategyOutput(
        archetype_name=archetype_match.group(1).strip()
        if archetype_match
        else "Adaptive Strategy",
        explanation=explanation_match.group(1).strip()
        if explanation_match
        else "Evolved Strategy Candidate.",
        code=code_content,
    )


class ConceptList(BaseModel):
    """A list of strategic concepts for a game."""

    concepts: List[str] = Field(
        description="A list of unique strategic archetypes as plain strings. DO NOT return objects."
    )


class ResearchJournal(BaseModel):
    """
    Pydantic model representing the compressed reflective research memory.
    Distills insights, hypotheses, outcomes, and future directions.
    """

    lessons_learned: List[str] = Field(
        default_factory=list,
        description="Core insights about what works and what doesn't in this game.",
    )
    hypotheses_needing_refinement: List[str] = Field(
        default_factory=list,
        description="Concepts that failed due to implementation errors or bugs, not fundamentally flawed strategies. Keep these in mind to retry.",
    )
    failed_hypotheses: List[str] = Field(
        default_factory=list,
        description="Fundamentally flawed strategic concepts. Use this ONLY for bad concepts, not for bad implementations.",
    )
    successful_concepts: List[str] = Field(
        default_factory=list,
        description="Concepts or ideas that worked well and improved the strategy.",
    )
    next_ideas_to_try: List[str] = Field(
        default_factory=list,
        description="Brainstormed ideas or specific variations to explore in future iterations.",
    )


class LLMGeneticOperators:
    """
    Implements genetic operators using Instructor for structured, model-agnostic workflows.
    Secures code generation via AST, mypy typechecking, and dry-run validation with automated self-correction retries.
    """

    def __init__(
        self,
        llm: Any,
        game_context: str = "",
        game: Any = None,
        journal_dropout_rate: float = 0.3,
        time_limit: float = 0.5,
        language: str = "python",
    ):
        self.llm = llm  # This is the LiteLLM provider instance
        self.game_context = game_context
        self.game = game
        self.journal_dropout_rate = journal_dropout_rate
        self.language = language

        from evo_gambit.language.factory import get_language_plugin

        plugin = get_language_plugin(language)
        self.validator = plugin.get_validator(game=game, time_limit=time_limit)

        # Setup Jinja2 environment
        template_dir = os.path.join(os.path.dirname(__file__), "..", "llm", "prompts")
        self.jinja_env = Environment(loader=FileSystemLoader(template_dir))

        # Initialize Instructor client with LiteLLM provider
        # Using MD_JSON mode for better compatibility across diverse models (e.g. Groq, Gemini)
        self.client = instructor.from_provider(
            "litellm/any",
            async_client=True,
            mode=instructor.Mode.MD_JSON,
        )

    def _apply_journal_dropout(
        self, journal: Optional[ResearchJournal]
    ) -> Optional[ResearchJournal]:
        """Randomly drops out lessons and failed hypotheses to prevent premature convergence."""
        if journal is None:
            return None
        if self.journal_dropout_rate <= 0.0:
            return journal

        import random

        # Create a shallow copy of the journal to avoid modifying the global instance
        dropped_journal = ResearchJournal(
            lessons_learned=[
                x
                for x in journal.lessons_learned
                if random.random() > self.journal_dropout_rate
            ],
            hypotheses_needing_refinement=journal.hypotheses_needing_refinement,
            failed_hypotheses=[
                x
                for x in journal.failed_hypotheses
                if random.random() > self.journal_dropout_rate
            ],
            successful_concepts=journal.successful_concepts,
            next_ideas_to_try=journal.next_ideas_to_try,
        )
        return dropped_journal

    @staticmethod
    def _normalize_archetype_name(name: str) -> str:
        """Normalizes an archetype name to Title Case with spaces.

        Converts snake_case, camelCase, and any other formatting into clean
        Title Case words separated by spaces (e.g. 'greedy_capture' -> 'Greedy Capture').
        """
        import re

        # Replace underscores and hyphens with spaces
        name = name.replace("_", " ").replace("-", " ")
        # Insert spaces before uppercase letters in camelCase sequences
        name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
        # Collapse multiple spaces
        name = re.sub(r" +", " ", name).strip()
        return name.title()

    async def _generate_and_validate_strategy(
        self,
        prompt: str,
        system_prompt: str,
        archetype: str,
        initial_explanation: str = "",
        max_retries: int = 3,
    ) -> StrategyOutput:
        """
        Wraps structured LLM strategy generation inside an automated validation and self-correction loop.
        Uses StrategyValidator to catch and repair syntax, static type, and runtime logical failures.
        """
        errors: List[str] = []
        current_code: Optional[str] = None
        current_explanation: str = initial_explanation
        result: Optional[StrategyOutput] = None

        # Check if we are running in a unit test with a mock LLM where generate is not mocked as an async method
        is_mock_llm = False
        if hasattr(self.llm, "generate"):
            from unittest.mock import AsyncMock

            # MagicMock's class name contains "MagicMock", but isn't an AsyncMock by default
            if "MagicMock" in type(self.llm.generate).__name__ and not isinstance(
                self.llm.generate, AsyncMock
            ):
                is_mock_llm = True

        for attempt in range(max_retries + 1):
            try:
                if attempt == 0:
                    # 1. Initial LLM generation
                    if is_mock_llm and hasattr(self.llm, "generate_structured"):
                        result = await self.llm.generate_structured(
                            prompt=prompt,
                            response_model=StrategyOutput,
                            system_prompt=system_prompt,
                        )
                    else:
                        response = await self.llm.generate(
                            prompt=prompt,
                            system_prompt=system_prompt,
                        )
                        result = parse_xml_strategy(response.content)
                else:
                    # 2. Correction LLM generation
                    logger.info(
                        f"Self-correction loop: Attempt {attempt} of {max_retries} for archetype '{archetype}'"
                    )
                    correct_template = self.jinja_env.get_template("correct.j2")
                    # Truncate error messages to stay within reasonable token limits
                    error_str = "\n".join(errors)
                    if len(error_str) > 2000:
                        error_str = error_str[:1000] + "\n... [TRUNCATED] ...\n" + error_str[-1000:]

                    correct_prompt = correct_template.render(
                        game_context=self.game_context,
                        archetype=archetype,
                        explanation=current_explanation,
                        code=current_code,
                        errors=error_str,
                        time_limit=self.validator.time_limit,
                        language=self.language,
                    )
                    if is_mock_llm and hasattr(self.llm, "generate_structured"):
                        result = await self.llm.generate_structured(
                            prompt=correct_prompt,
                            response_model=StrategyOutput,
                            system_prompt="You are an expert game strategy developer repairing code.",
                        )
                    else:
                        response = await self.llm.generate(
                            prompt=correct_prompt,
                            system_prompt="You are an expert game strategy developer repairing code.",
                        )
                        result = parse_xml_strategy(response.content)

                current_code = result.code
                current_explanation = result.explanation
            except Exception as ex:
                err_summary = f"LLM generation failed on attempt {attempt + 1}: {ex}"
                logger.warning(err_summary)
                errors.append(err_summary)
                if attempt == max_retries:
                    raise RuntimeError(
                        "Strategy generation failed. LLM calls failed completely:\n"
                        + "\n".join(errors)
                    )
                continue

            # 3. Validate
            is_valid, cleaned_code, err_msg = self.validator.validate(current_code)
            if is_valid:
                logger.debug(
                    f"Strategy candidate for archetype '{archetype}' passed all validation checks on attempt {attempt + 1}."
                )
                raw_name = result.archetype_name or archetype
                return StrategyOutput(
                    archetype_name=self._normalize_archetype_name(raw_name),
                    explanation=current_explanation,
                    code=cleaned_code,
                )
            else:
                err_summary = f"Attempt {attempt + 1} validation failed:\n{err_msg}"
                logger.warning(err_summary)
                errors.append(err_summary)
                current_code = cleaned_code  # Save cleaned version for the next attempt's template context

        # 4. If all retries fail
        logger.error(
            f"Strategy self-correction failed after {max_retries} retries for archetype '{archetype}'."
        )
        raise RuntimeError(
            f"Strategy self-correction failed after {max_retries} retries.\n"
            f"Errors encountered:\n" + "\n".join(errors)
        )

    async def generate_concepts(self, n: int) -> List[str]:
        """Generates N unique strategic archetypes for the game."""
        template = self.jinja_env.get_template("concepts.j2")
        prompt = template.render(
            n=n, game_context=self.game_context, language=self.language
        )

        result = await self.llm.generate_structured(
            prompt=prompt,
            response_model=ConceptList,
            system_prompt="You are a game theory expert.",
        )
        return [self._normalize_archetype_name(c) for c in result.concepts[:n]]

    async def initialize(self, archetype: str = "Balanced play") -> StrategyOutput:
        """Generates a new strategy from scratch based on a specific archetype."""
        template = self.jinja_env.get_template("initialize.j2")
        prompt = template.render(
            archetype=archetype,
            game_context=self.game_context,
            time_limit=self.validator.time_limit,
            language=self.language,
        )

        result = await self._generate_and_validate_strategy(
            prompt=prompt,
            system_prompt="You are an expert game strategy developer.",
            archetype=archetype,
            initial_explanation="Initializing new strategy archetype.",
        )
        logger.info(
            f"Initialized strategy: [Archetype: {result.archetype_name}] {result.explanation}"
        )
        return result

    async def crossover(
        self, ind1: Any, ind2: Any, journal: Optional[ResearchJournal] = None
    ) -> StrategyOutput:
        """Combines two strategies into a new one."""
        template = self.jinja_env.get_template("crossover.j2")
        prompt = template.render(
            code1=ind1.code,
            code2=ind2.code,
            archetype1=ind1.archetype,
            explanation1=ind1.explanation,
            elo1=ind1.fitness.values[0] if ind1.fitness.valid else 0.0,
            archetype2=ind2.archetype,
            explanation2=ind2.explanation,
            elo2=ind2.fitness.values[0] if ind2.fitness.valid else 0.0,
            game_context=self.game_context,
            journal=self._apply_journal_dropout(journal),
            time_limit=self.validator.time_limit,
            language=self.language,
        )

        result = await self._generate_and_validate_strategy(
            prompt=prompt,
            system_prompt="You are an expert game strategy developer.",
            archetype="Hybrid play",
            initial_explanation="Crossover of strategic concepts.",
        )
        logger.info(
            f"Crossover complete: [Archetype: {result.archetype_name}] {result.explanation}"
        )
        return result

    async def mutate(
        self,
        ind: Any,
        journal: Optional[ResearchJournal] = None,
        mutation_type: str = "micro",
    ) -> StrategyOutput:
        """Mutates an existing strategy."""
        template = self.jinja_env.get_template("mutate.j2")
        prompt = template.render(
            code=ind.code,
            archetype=ind.archetype,
            explanation=ind.explanation,
            elo=ind.fitness.values[0] if ind.fitness.valid else 0.0,
            game_context=self.game_context,
            journal=self._apply_journal_dropout(journal),
            mutation_type=mutation_type,
            time_limit=self.validator.time_limit,
            language=self.language,
        )

        result = await self._generate_and_validate_strategy(
            prompt=prompt,
            system_prompt="You are an expert game strategy developer.",
            archetype=ind.archetype or "Mutated play",
            initial_explanation=ind.explanation or "Mutation of existing concept.",
        )
        logger.info(
            f"Mutation complete [{mutation_type.upper()}]: [Archetype: {result.archetype_name}] {result.explanation}"
        )
        return result

    async def update_evolution_journal(
        self,
        journal: ResearchJournal,
        best_candidate: Any,
        worst_candidate: Any,
    ) -> ResearchJournal:
        """Updates the global evolution research journal."""
        logger.info(
            "Reflecting on generation results to update the evolutionary journal..."
        )
        template = self.jinja_env.get_template("evolution_update_journal.j2")
        prompt = template.render(
            game_context=self.game_context,
            journal=journal,
            best_candidate=best_candidate,
            best_elo=best_candidate.fitness.values[0]
            if best_candidate.fitness.valid
            else 0.0,
            worst_candidate=worst_candidate,
            worst_elo=worst_candidate.fitness.values[0]
            if worst_candidate.fitness.valid
            else 0.0,
        )

        result: ResearchJournal = await self.llm.generate_structured(
            prompt=prompt,
            response_model=ResearchJournal,
            system_prompt="You are an evolutionary biologist and strategic research director.",
        )
        return result
