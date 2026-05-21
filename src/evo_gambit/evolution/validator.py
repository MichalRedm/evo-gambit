import ast
import os
import re
import sys
import tempfile
import traceback
import subprocess
import random
import math
from typing import Any, Dict, List, Tuple, Optional, Set
from loguru import logger

from evo_gambit.evolution.decision import Decision


class StrategyValidationError(Exception):
    """Exception raised when a strategy candidate fails validation checks."""

    pass


class StrategyTimeout(BaseException):
    """Custom exception raised when a strategy's action selection times out during dry-run."""

    pass


class GameProxy:
    """
    A safe, localized proxy for the game engine used during dry-run validation.
    Mirrors the real GameProxy inside evaluator.py.
    Optimized for dictionary-based zero-overhead fast paths.
    """

    def __init__(self, game: Any):
        self.game = game

    def _ensure_obj(self, state: Any) -> Any:
        if isinstance(state, dict):
            return self.game.get_simulation_state(state)
        return state

    def get_legal_actions(self, state: Any) -> List[Any]:
        if isinstance(state, dict):
            try:
                return self.game.get_legal_actions(state)
            except Exception:
                pass
        return self.game.get_legal_actions(self._ensure_obj(state))

    def apply_action(self, state: Any, action: Any) -> Dict[str, Any]:
        if isinstance(state, dict):
            try:
                new_state = self.game.apply_action(state, action)
                if isinstance(new_state, dict):
                    return new_state
                return new_state.model_dump()
            except Exception:
                pass
        new_state = self.game.apply_action(self._ensure_obj(state), action)
        return new_state.model_dump()

    def is_terminal(self, state: Any) -> bool:
        if isinstance(state, dict):
            try:
                return self.game.is_terminal(state)
            except Exception:
                pass
        return self.game.is_terminal(self._ensure_obj(state))

    def get_reward(self, state: Any, player_id: int) -> float:
        if isinstance(state, dict):
            try:
                return self.game.get_reward(state, player_id)
            except Exception:
                pass
        return self.game.get_reward(self._ensure_obj(state), player_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.game, name)


class ValidationDecision(Decision):
    """
    Subclass of Decision that raises a StrategyValidationError if the strategy
    attempts to register an illegal move.
    """

    def __init__(self, legal_actions: List[Any]):
        super().__init__(legal_actions)
        self.updated_at_least_once = False

    def update(self, move: Any) -> bool:
        if move not in self.legal_actions:
            raise StrategyValidationError(
                f"Logic Error: The strategy selected an illegal move.\n"
                f"Selected move: {move}\n"
                f"Legal actions: {self.legal_actions}"
            )
        self.updated_at_least_once = True
        return super().update(move)


class StrategyValidator:
    """
    Provides validation and self-correction checks for generated Python strategies.
    Runs formatting, AST syntax parsing, security whitelist verification,
    mypy static type checking (with TypedDict models), and multi-state dry-run checks.
    """

    def __init__(self, game: Any = None, time_limit: float = 0.5):
        self.game = game
        self.time_limit = time_limit
        self.game_key = self._detect_game_key()

        # Security Whitelists
        self.allowed_modules: Set[str] = {
            "math",
            "random",
            "typing",
            "collections",
            "itertools",
        }
        self.forbidden_builtins: Set[str] = {
            "eval",
            "exec",
            "open",
            "compile",
            "globals",
            "locals",
            "input",
        }

    def _detect_game_key(self) -> str:
        if self.game is None:
            return "generic"
        name = self.game.__class__.__name__.lower()
        if "rps" in name:
            return "rps"
        elif "cheater" in name:
            return "cheater"
        elif "tictactoe" in name:
            return "tictactoe"
        return "generic"

    def execute_with_timeout(
        self, func: Any, args: Tuple[Any, ...], timeout_seconds: float
    ) -> Any:
        """Executes a function with a wall-clock time limit using sys.settrace."""
        import sys
        import time

        start_time = time.time()

        def trace_lines(frame: Any, event: str, arg: Any) -> Any:
            if event == "line":
                if time.time() - start_time > timeout_seconds:
                    raise StrategyTimeout("Execution timed out during dry-run")
            return trace_lines

        original_trace = sys.gettrace()
        try:
            sys.settrace(trace_lines)
            return func(*args)
        finally:
            sys.settrace(original_trace)

    def clean_code(self, code: str) -> str:
        """
        Cleans up code block fences and automatically fixes common LLM strategy API mistakes.
        """
        if not code:
            return ""

        # 1. Strip Markdown Code Blocks (```python ... ```)
        code = code.strip()
        if code.startswith("```"):
            lines = code.splitlines()
            if lines[0].startswith("```python") or lines[0] == "```":
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            code = "\n".join(lines).strip()

        # 2. Fix nonexistent decision methods automatically
        # decision.set(x) -> decision.update(x)
        code = re.sub(r"\bdecision\.set\((.*?)\)", r"decision.update(\1)", code)
        # decision.current = x -> decision.update(x)
        code = re.sub(
            r"\bdecision\.current\s*=\s*([^\n]+)", r"decision.update(\1)", code
        )
        # decision.set_best_move(x) -> decision.update(x)
        code = re.sub(
            r"\bdecision\.set_best_move\((.*?)\)", r"decision.update(\1)", code
        )
        # decision.select(x) -> decision.update(x)
        code = re.sub(r"\bdecision\.select\((.*?)\)", r"decision.update(\1)", code)

        return code

    def check_ast(self, code: str) -> None:
        """
        Parses the code using AST to check syntax errors, verify select_action exists,
        and enforce safety constraints (no forbidden imports/calls).
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as se:
            raise StrategyValidationError(
                f"Syntax Error at line {se.lineno}, column {se.offset}: {se.msg}\n"
                f"Line with error: {se.text}"
            )

        # 1. Verify select_action is defined
        has_select_action = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "select_action",
                "score_cell",
            ):
                has_select_action = True
                break

        if not has_select_action:
            raise StrategyValidationError(
                "API Violation: The strategy code must define 'select_action(observation, legal_actions, engine, decision, memory)'."
            )

        # 2. Security Check (Forbidden imports & dangerous builtins)
        for node in ast.walk(tree):
            # Check direct imports (e.g. import os)
            if isinstance(node, ast.Import):
                for name in node.names:
                    base_module = name.name.split(".")[0]
                    if base_module not in self.allowed_modules:
                        raise StrategyValidationError(
                            f"Security Violation: Import of module '{name.name}' is prohibited. "
                            f"Only standard utility modules like math, random, typing, collections, and itertools are allowed."
                        )

            # Check from imports (e.g. from os import system)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    base_module = node.module.split(".")[0]
                    if base_module not in self.allowed_modules:
                        raise StrategyValidationError(
                            f"Security Violation: Import from module '{node.module}' is prohibited."
                        )

            # Check for dangerous built-in function calls
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in self.forbidden_builtins:
                        raise StrategyValidationError(
                            f"Security Violation: Call to dangerous built-in function '{node.func.id}' is prohibited."
                        )
                # Check for attribute access like __builtins__.__dict__
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in (
                        "__subclasses__",
                        "__globals__",
                        "__builtins__",
                    ):
                        raise StrategyValidationError(
                            f"Security Violation: Access to attribute '{node.func.attr}' is prohibited."
                        )

    def check_static_types(self, code: str) -> None:
        """
        Dynamically constructs a temporary type-checking file and runs mypy
        to verify compile-time type safety within the strategy logic.
        """
        # Choose game-specific TypedDict schema
        observation_type_def = ""
        if self.game_key == "cheater":
            observation_type_def = """
class CheaterObservation(TypedDict):
    hands: List[List[Tuple[int, int]]]
    pile: List[Tuple[int, int]]
    last_declaration: Union[Tuple[int, int], None]
    current_player: int
    pending_check: bool
    last_true_card: Union[Tuple[int, int], None]
    turn: int
    history: List[Dict[str, Any]]
"""
            obs_type = "CheaterObservation"
        elif self.game_key == "tictactoe":
            observation_type_def = """
class TicTacToeObservation(TypedDict):
    board: List[Union[str, None]]
    current_player: int
    winner: Union[int, None]
    turn: int
    history: List[int]
"""
            obs_type = "TicTacToeObservation"
        elif self.game_key == "rps":
            observation_type_def = """
class RPSObservation(TypedDict):
    n: int
    decks: List[Dict[str, int]]
    scores: List[int]
    current_player: int
    pending_move: Union[str, None]
    round_number: int
    winner: Union[int, None]
    turn: int
    history: List[Dict[str, Any]]
"""
            obs_type = "RPSObservation"
        else:
            observation_type_def = "class GenericObservation(TypedDict): pass"
            obs_type = "GenericObservation"

        # Build mypy stub content
        typing_context = f"""
import math
import random
from typing import Any, Dict, List, Tuple, Union, TypedDict, Optional
from evo_gambit.evolution.decision import Decision

class GameProxy:
    def get_legal_actions(self, state: Any) -> List[Any]:
        return []
    def apply_action(self, state: Any, action: Any) -> Dict[str, Any]:
        return {{}}
    def is_terminal(self, state: Any) -> bool:
        return False
    def get_reward(self, state: Any, player_id: int) -> float:
        return 0.0

{observation_type_def}
"""

        # Replace the untyped header with a fully type-annotated header
        typed_header = f"def select_action(observation: {obs_type}, legal_actions: List[Any], engine: GameProxy, decision: Decision, memory: Dict[str, Any]) -> None:"
        code_with_typed_header = re.sub(
            r"def\s+select_action\s*\([^)]*\)\s*:", typed_header, code
        )
        full_content = typing_context + "\n" + code_with_typed_header + "\n"

        temp_dir = tempfile.gettempdir()
        temp_file_path = os.path.join(temp_dir, "temp_strategy_type_check.py")
        try:
            with open(temp_file_path, "w", encoding="utf-8") as f:
                f.write(full_content)

            cmd = [
                sys.executable,
                "-m",
                "mypy",
                "--ignore-missing-imports",
                "--check-untyped-defs",
                "--strict-equality",
                temp_file_path,
            ]

            result = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8"
            )
            if result.returncode != 0:
                # Capture and clean the mypy errors for LLM feedback
                output_lines = []
                for line in result.stdout.splitlines():
                    if "temp_strategy_type_check.py" in line:
                        # Clean up path details and shift line numbers to match user file block
                        match = re.search(r":(\d+):", line)
                        if match:
                            orig_line = int(match.group(1))
                            # Calculate mapped line number inside LLM code:
                            # typing_context length in lines:
                            context_lines = len(typing_context.splitlines())
                            user_line = max(1, orig_line - context_lines + 1)
                            cleaned_line = re.sub(
                                r"^.*temp_strategy_type_check\.py:\d+:",
                                f"Type Error at line {user_line}:",
                                line,
                            )
                            output_lines.append(cleaned_line)
                        else:
                            output_lines.append(line)

                if "No module named mypy" in result.stderr:
                    logger.warning(
                        "mypy is not installed in the virtual environment. Skipping static type checking."
                    )
                    return

                if output_lines:
                    raise StrategyValidationError(
                        "Static Type-Checking Failed (Type Mismatch Detected):\n"
                        + "\n".join(output_lines)
                    )
        except StrategyValidationError:
            raise
        except Exception as e:
            # If mypy isn't installed or is misconfigured, log and skip (graceful fallback)
            logger.warning(
                f"Static type check skipped. Mypy not available or threw an error: {e}"
            )
        finally:
            if os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except OSError:
                    pass

    def dry_run(self, code: str) -> None:
        """
        Executes the strategy inside a safe localized context against 3 distinct simulated game states
        to ensure compile-time logic compiles and runtime selections return legal moves.
        """
        if self.game is None:
            logger.warning(
                "No game instance available for StrategyValidator. Skipping dry-run."
            )
            return

        # 1. Compile the code namespace
        env = {"math": math, "random": random}
        try:
            exec(code, env)
            select_action_fn = env.get("select_action") or env.get("score_cell")
        except Exception as e:
            tb = traceback.format_exc()
            raise StrategyValidationError(
                f"Runtime Compilation Error during strategy execution:\n{e}\nTraceback:\n{tb}"
            )

        if not select_action_fn:
            raise StrategyValidationError(
                "Function 'select_action' was not defined during exec compilation."
            )

        # 2. Setup Multi-State environments: Initial, Mid-Game, Near-Terminal
        states_to_test = []

        # State 1: Initial state
        try:
            init_state = self.game.get_initial_state()
            states_to_test.append(init_state)
        except Exception as e:
            logger.warning(f"Failed to generate initial state for dry-run: {e}")
            return

        # State 2: Mid-game state (simulate random moves)
        try:
            mid_state = self.game.get_initial_state()
            for _ in range(random.randint(3, 6)):
                if self.game.is_terminal(mid_state):
                    break
                actions = self.game.get_legal_actions(mid_state)
                if not actions:
                    break
                mid_state = self.game.apply_action(mid_state, random.choice(actions))
            states_to_test.append(mid_state)
        except Exception as e:
            logger.debug(f"Failed to generate mid-game state: {e}")

        # State 3: Near-terminal/Late-game state (simulate deeper)
        try:
            late_state = self.game.get_initial_state()
            for _ in range(random.randint(10, 18)):
                if self.game.is_terminal(late_state):
                    break
                actions = self.game.get_legal_actions(late_state)
                if not actions:
                    break
                late_state = self.game.apply_action(late_state, random.choice(actions))
            states_to_test.append(late_state)
        except Exception as e:
            logger.debug(f"Failed to generate late-game state: {e}")

        # 3. Dry-run strategy on all valid gathered states
        game_proxy = GameProxy(self.game)

        for idx, state in enumerate(states_to_test):
            if self.game.is_terminal(state):
                continue

            moves = self.game.get_legal_actions(state)
            if not moves:
                continue

            obs = self.game.get_observation(state, state.current_player)
            # Use ValidationDecision to intercept and raise errors on illegal updates
            decision = ValidationDecision(moves)
            memory: Dict[str, Any] = {}

            # Execute dry-run call
            try:
                self.execute_with_timeout(
                    select_action_fn,
                    (obs, moves, game_proxy, decision, memory),
                    self.time_limit,  # Cap dry-run selection at self.time_limit seconds
                )
            except StrategyTimeout:
                if getattr(decision, "updated_at_least_once", False):
                    logger.info(
                        f"Dry-run for anytime strategy on state {idx + 1} timed out (>{self.time_limit}s), "
                        f"but successfully updated decision to '{decision.get()}' before timeout. Accepting."
                    )
                else:
                    raise StrategyValidationError(
                        f"Performance Error on state {idx + 1}: The strategy took too long to select an action (>{self.time_limit}s) "
                        f"without calling decision.update().\n"
                        f"Please ensure you call decision.update() early/iteratively with your best guess, or optimize your lookahead."
                    )
            except StrategyValidationError:
                raise
            except Exception as e:
                tb = traceback.format_exc()
                # Try to capture line numbers if available in traceback
                raise StrategyValidationError(
                    f"Runtime Exception raised during strategy execution on state {idx + 1}:\n"
                    f"Error: {e.__class__.__name__}: {str(e)}\n"
                    f"Traceback details:\n{tb}"
                )

            # Verify action chosen is legal (fallback verification)
            chosen_move = decision.get()
            if chosen_move not in moves:
                raise StrategyValidationError(
                    f"Logic Error on state {idx + 1}: The strategy did not select a valid move.\n"
                    f"Selected move: {chosen_move}\n"
                    f"Legal moves: {moves}"
                )

    def validate(self, code: str) -> Tuple[bool, str, Optional[str]]:
        """
        Runs the full clean-to-execute validation pipeline.
        Returns:
            (is_valid, cleaned_code, error_message_if_any)
        """
        cleaned = self.clean_code(code)
        try:
            # 1. AST Check (Syntax + Whitelist Safety)
            self.check_ast(cleaned)
            # 2. Static Type check (mypy)
            self.check_static_types(cleaned)
            # 3. Dynamic Execution check (Multi-state Dry-Run)
            self.dry_run(cleaned)
            return True, cleaned, None
        except StrategyValidationError as sve:
            return False, cleaned, str(sve)
        except Exception as e:
            tb = traceback.format_exc()
            return False, cleaned, f"Unexpected validation exception: {e}\n{tb}"
