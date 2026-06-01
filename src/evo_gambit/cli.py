import asyncio
from typing import Optional, Any, List, cast
import sys
import time

import typer
from rich.console import Console, Group
from rich.table import Table
from rich import box
from rich.progress import Progress, SpinnerColumn, TextColumn, TaskID
from rich.panel import Panel
from rich.syntax import Syntax
from rich.live import Live
from dotenv import load_dotenv

from evo_gambit.game import RPSGame, CheaterGame, TicTacToeGame
from evo_gambit.evolution import EvolutionEngine, LLMGeneticOperators, StrategyCandidate
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.llm.factory import LLMProviderFactory
from evo_gambit.llm.stats import global_usage_tracker

# Force UTF-8 for Windows compatibility and rich formatting
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    cast(Any, sys.stdout).reconfigure(encoding="utf-8")

app = typer.Typer(help="Evo-Gambit: Evolving game strategies using LLMs")
console = Console(force_terminal=True)


class Dashboard:
    """Manages the Rich Live dashboard for a high-level overview of the evolution process."""

    def __init__(self, game_key: str, model: str):
        self.game_key = game_key
        self.model = model
        self.start_time: float = time.time()
        self.generation: str = "N/A"
        self.best_elo: str = "N/A"
        self.tokens: int = 0
        self.requests: int = 0
        self.journal: Optional[Any] = None
        self.activities: List[str] = []
        self.current_action: str = "Initializing..."
        self.best_strategy_name: str = "None"

        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        )
        self.task_id: TaskID = self.progress.add_task("Initializing...", total=None)

        from rich.layout import Layout

        self.layout: Layout = self._create_layout()
        self.live = Live(
            self.layout, console=console, refresh_per_second=4, screen=True
        )

    def _create_layout(self):
        from rich.layout import Layout

        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
            Layout(name="footer", size=6),
        )
        layout["body"].split_row(
            Layout(name="stats", ratio=1),
            Layout(name="journal", ratio=2),
        )
        return layout

    def update_stats(self, generation=None, best_elo=None, best_name=None):
        if generation is not None:
            self.generation = str(generation)
        if best_elo is not None:
            self.best_elo = f"{best_elo:.1f}"
        if best_name is not None:
            self.best_strategy_name = best_name
        self.tokens = global_usage_tracker.total_tokens
        self.requests = global_usage_tracker.total_requests

    def log_activity(self, msg: str):
        # Filter for high-signal messages
        clean_msg = msg.split("\n")[0]  # Only first line
        self.activities.append(clean_msg)
        if len(self.activities) > 8:
            self.activities.pop(0)

    def update_journal(self, journal):
        self.journal = journal

    def refresh_layout(self):
        import time

        elapsed = time.time() - self.start_time

        # Header
        self.layout["header"].update(
            Panel(
                f"[bold blue]Evo-Gambit[/bold blue] | Game: [cyan]{self.game_key}[/cyan] | Model: [magenta]{self.model}[/magenta] | Elapsed: [yellow]{elapsed:.1f}s[/yellow]",
                box=box.HORIZONTALS,
            )
        )

        # Stats Panel
        stats_table = Table.grid(padding=(0, 1))
        stats_table.add_column(style="bold cyan")
        stats_table.add_column(style="magenta")
        stats_table.add_row("Gen/Iter:", self.generation)
        stats_table.add_row("Best Elo:", self.best_elo)
        stats_table.add_row("Best Strat:", self.best_strategy_name[:25])
        stats_table.add_row("Tokens:", f"{self.tokens:,}")
        stats_table.add_row("Requests:", str(self.requests))

        self.layout["stats"].update(
            Panel(stats_table, title="[bold]Status[/bold]", border_style="blue")
        )

        # Journal Panel
        journal_content = ""
        if self.journal:
            lessons = (
                self.journal.lessons_learned[-3:]
                if self.journal.lessons_learned
                else []
            )
            ideas = (
                self.journal.next_ideas_to_try[:3]
                if self.journal.next_ideas_to_try
                else []
            )

            if lessons:
                journal_content += "[bold green]Latest Lessons:[/bold green]\n"
                for lesson in lessons:
                    journal_content += f"• {lesson[:70]}...\n"
            if ideas:
                journal_content += "\n[bold cyan]Next Hypotheses:[/bold cyan]\n"
                for i in ideas:
                    journal_content += f"→ {i[:70]}...\n"

        if not journal_content:
            journal_content = "[dim]No research journal data yet...[/dim]"

        self.layout["journal"].update(
            Panel(
                journal_content,
                title="[bold]Research Journal[/bold]",
                border_style="cyan",
            )
        )

        # Footer (Activities + Progress)
        activity_text = "\n".join(self.activities)
        self.layout["footer"].update(
            Panel(
                Group(
                    activity_text,
                    "",
                    self.progress.get_renderable(),
                ),
                title="[bold]Activity[/bold]",
                border_style="dim",
            )
        )

    def start(self):
        self.live.start()

    def stop(self):
        self.live.stop()


_active_dashboard = None


def configure_logging(log_file: Optional[str] = None, log_level: str = "INFO"):
    from loguru import logger

    logger.remove()

    # Configure file logging if requested
    if log_file:
        import os

        log_file_dir = os.path.dirname(os.path.abspath(log_file))
        if log_file_dir:
            os.makedirs(log_file_dir, exist_ok=True)
        logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            level=log_level.upper(),
            encoding="utf-8",
        )

    # Configure clean, beautiful custom Rich console sink for Dashboard
    def custom_rich_sink(message):
        global _active_dashboard
        if not _active_dashboard:
            return

        record = message.record
        msg = record["message"]
        level = record["level"].name

        if level in ("DEBUG", "TRACE"):
            return

        if level == "ERROR":
            _active_dashboard.log_activity(f"[bold red]✗ ERROR: {msg}[/bold red]")
        elif level == "WARNING":
            _active_dashboard.log_activity(
                f"[bold yellow]⚠ WARNING: {msg}[/bold yellow]"
            )
        elif "New Best Strategy Found!" in msg or "New Best Strategy" in msg:
            _active_dashboard.log_activity(f"[bold green]★ {msg}[/bold green]")
        elif "Seed strategy rating established" in msg:
            _active_dashboard.log_activity(f"[bold green]🌱 {msg}[/bold green]")
        elif "Initialized strategy:" in msg:
            _active_dashboard.log_activity(f"[green]🚀 {msg}[/green]")
        elif "Crossover complete:" in msg:
            _active_dashboard.log_activity(f"[dim]🧬 {msg}[/dim]")
        elif "Mutation complete" in msg:
            _active_dashboard.log_activity(f"[dim]⚡ {msg}[/dim]")
        elif "Starting Evolution" in msg or "Starting Autoresearch" in msg:
            _active_dashboard.log_activity(f"[bold cyan]▶ {msg}[/bold cyan]")
        elif "Evolution Complete" in msg or "Autoresearch Loop Complete" in msg:
            _active_dashboard.log_activity(f"[bold green]🏁 {msg}[/bold green]")
        elif (
            "lessons learned" in msg.lower()
            or "hypotheses" in msg.lower()
            or "research journal" in msg.lower()
        ):
            # These are handled by the journal panel usually, but we can log them too
            pass
        elif (
            "Evaluating candidate:" in msg
            or "Evaluating seed strategy" in msg
            or "Evaluating initial population" in msg
        ):
            _active_dashboard.log_activity(f"[cyan]📊 {msg}[/cyan]")
        else:
            # Only log other info if it's short
            if len(msg) < 100:
                _active_dashboard.log_activity(f"[white]{msg}[/white]")

        _active_dashboard.refresh_layout()

    logger.add(custom_rich_sink, level="INFO")


GAMES = {
    "rps": RPSGame,
    "cheater": CheaterGame,
    "tictactoe": TicTacToeGame,
}


@app.command()
def list_games():
    """List available games for evolution."""
    table = Table(title="Available Games")
    table.add_column("Key", style="cyan")
    table.add_column("Description", style="magenta")

    table.add_row("rps", "Deck-based Rock-Paper-Scissors")
    table.add_row("cheater", "The 'Cheater' game (Inspiration from trust evolution)")
    table.add_row("tictactoe", "Tic-Tac-Toe 9x9 (5-in-a-row)")

    console.print(table)


@app.command()
def stats():
    """Display current session LLM usage statistics."""
    table = Table(title="Current Session LLM Usage", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Total Requests", str(global_usage_tracker.total_requests))
    table.add_row("Failed Requests", str(global_usage_tracker.failed_requests))
    table.add_row("Prompt Tokens", f"{global_usage_tracker.total_prompt_tokens:,}")
    table.add_row(
        "Completion Tokens", f"{global_usage_tracker.total_completion_tokens:,}"
    )
    table.add_row("Total Tokens", f"{global_usage_tracker.total_tokens:,}")
    console.print(table)


@app.command()
def run(
    game_key: str = typer.Option("tictactoe", "--game", "-g", help="Game to play"),
    model: str = typer.Option(
        "ollama/phi3", "--model", "-m", help="LiteLLM model identifier"
    ),
    language: str = typer.Option(
        "python", "--language", "-l", help="Programming language for strategies"
    ),
    pop_size: int = typer.Option(10, "--pop-size", "-p", help="Population size"),
    gens: Optional[int] = typer.Option(
        None, "--gens", "-n", help="Number of generations"
    ),
    max_tokens: Optional[int] = typer.Option(
        None, "--max-tokens", help="Max tokens before termination"
    ),
    seed_file: Optional[str] = typer.Option(
        None, "--seed-file", help="Path to a strategy JSON file to seed the population"
    ),
    concurrency: int = typer.Option(
        5, "--concurrency", "-c", help="Max concurrent LLM requests"
    ),
    delay: float = typer.Option(
        0.0, "--delay", "-d", help="Delay between requests in seconds"
    ),
    elo_k_factor: float = typer.Option(32.0, "--elo-k", help="Elo K-factor"),
    anchor_elo: float = typer.Option(
        1200.0, "--anchor-elo", help="Elo of the baseline Random strategy"
    ),
    hof_max_size: int = typer.Option(20, "--hof-size", help="Max Hall of Fame size"),
    hof_num_all_time: int = typer.Option(
        5, "--hof-all-time", help="Number of all-time best strategies to keep in HoF"
    ),
    save_dir: str = typer.Option(
        "evolved_strategies", "--save-dir", help="Directory to save evolved strategies"
    ),
    save_best: bool = typer.Option(
        True, "--save-best/--no-save-best", help="Save the best strategy"
    ),
    save_hof: bool = typer.Option(
        False, "--save-hof/--no-save-hof", help="Save the entire Hall of Fame"
    ),
    journal_dropout: float = typer.Option(
        0.3,
        "--journal-dropout",
        help="Journal dropout rate to preserve diversity (0.0 to disable)",
    ),
    max_strikes: int = typer.Option(
        3, "--max-strikes", help="Max strikes before a failed hypothesis is blacklisted"
    ),
    time_limit: float = typer.Option(
        0.1, "--time-limit", help="Execution time limit per move in seconds"
    ),
    log_file: Optional[str] = typer.Option(
        None,
        "--log-file",
        help="Path to detailed log file. Defaults to detailed_run.log in save directory.",
    ),
    log_level: str = typer.Option(
        "INFO", "--log-level", help="Log level for detailed log file (DEBUG or INFO)"
    ),
):
    """Run evolutionary strategy generation."""
    load_dotenv()

    # Ensure LiteLLM callbacks are registered
    import litellm
    from evo_gambit.llm.provider import (
        litellm_success_callback,
        litellm_failure_callback,
    )

    litellm.success_callback = [litellm_success_callback]
    litellm.failure_callback = [litellm_failure_callback]

    asyncio.run(
        async_run(
            game_key,
            model,
            language,
            pop_size,
            gens,
            max_tokens,
            seed_file,
            concurrency,
            delay,
            elo_k_factor,
            anchor_elo,
            hof_max_size,
            hof_num_all_time,
            save_dir,
            save_best,
            save_hof,
            journal_dropout,
            max_strikes,
            time_limit,
            log_file,
            log_level,
        )
    )


async def async_run(
    game_key: str,
    model: str,
    language: str,
    pop_size: int,
    gens: Optional[int],
    max_tokens: Optional[int],
    seed_file: Optional[str],
    concurrency: int,
    delay: float,
    elo_k_factor: float,
    anchor_elo: float,
    hof_max_size: int,
    hof_num_all_time: int,
    save_dir: str,
    save_best: bool,
    save_hof: bool,
    journal_dropout: float,
    max_strikes: int,
    time_limit: float,
    log_file: Optional[str],
    log_level: str,
):
    if gens is None:
        gens = 5 if max_tokens is None else 100000

    import os
    import time

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    game_save_dir = os.path.join(save_dir, game_key, timestamp)
    os.makedirs(game_save_dir, exist_ok=True)

    # Resolve log file path
    actual_log_file = (
        log_file if log_file else os.path.join(game_save_dir, "detailed_run.log")
    )
    configure_logging(actual_log_file, log_level)

    # Candidates log path
    candidates_log_path = os.path.join(game_save_dir, "candidates.jsonl")

    # Candidates logger callback
    def candidate_callback(
        candidate: StrategyCandidate,
        origin: str,
        status: str,
        err: Optional[str] = None,
    ):
        import json

        record = {
            "timestamp": time.time(),
            "archetype": candidate.archetype,
            "explanation": candidate.explanation,
            "origin": origin,
            "status": status,
            "validation_error": err,
            "elo": candidate.fitness.values[0] if candidate.fitness.valid else None,
            "code": candidate.code,
        }
        with open(candidates_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    global _active_dashboard
    _active_dashboard = Dashboard(game_key, model)
    _active_dashboard.start()

    final_population = []
    try:
        current_description = "Initializing..."
        last_best_elo = None

        def progress_callback(
            description: str,
            best_elo: Optional[float] = None,
            best_name: Optional[str] = None,
        ):
            nonlocal current_description, last_best_elo
            current_description = description
            if best_elo is not None:
                last_best_elo = best_elo

            status = f"[bold cyan]▶ {current_description}[/bold cyan]"
            if last_best_elo is not None:
                status += f" | [bold green]Best Elo: {last_best_elo:.1f}[/bold green]"
            status += (
                f" | [yellow]Tokens: {global_usage_tracker.total_tokens:,}[/yellow]"
            )

            if _active_dashboard:
                _active_dashboard.update_stats(
                    generation=current_description,
                    best_elo=last_best_elo,
                    best_name=best_name,
                )
                _active_dashboard.progress.update(
                    _active_dashboard.task_id, description=status
                )
                _active_dashboard.refresh_layout()

        # Update progress on every LLM usage update
        global_usage_tracker.register_callback(
            lambda _: progress_callback(current_description)
        )

        progress_callback("Setting up game")

        # 1. Setup Game
        if game_key not in GAMES:
            _active_dashboard.log_activity(
                f"[red]Error: Game '{game_key}' not found.[/red]"
            )
            return
        game_cls = GAMES[game_key]
        game = game_cls()

        # 2. Setup LLM & Operators
        llm = LLMProviderFactory.create(
            provider_type="litellm",
            model_name=model,
            max_concurrency=concurrency,
            request_delay=delay,
        )
        operators = LLMGeneticOperators(
            llm=llm,
            game_context=game.get_rules(),
            game=game,
            journal_dropout_rate=journal_dropout,
            time_limit=time_limit,
        )

        # 3. Initial Population (LLM-based with dynamic concepts)
        initial_population = []
        num_concepts = pop_size

        # Load seed if provided
        if seed_file:
            try:
                seed_cand = StrategyCandidate.load_json(seed_file)
                # Reset metadata for evolution
                seed_cand.generation = 0
                seed_cand.age = 0
                candidate_callback(seed_cand, origin="seed", status="valid")
                initial_population.append(seed_cand)
                num_concepts = max(0, pop_size - 1)
                _active_dashboard.log_activity(
                    f"[green]Loaded seed strategy: {seed_cand.archetype}[/green]"
                )
            except Exception as e:
                _active_dashboard.log_activity(
                    f"[red]Error loading seed file: {e}[/red]"
                )

        if num_concepts > 0:
            progress_callback("Brainstorming strategy concepts")
            concepts = await operators.generate_concepts(n=num_concepts)

            progress_callback("Initializing initial population")
            init_tasks = []
            for c in concepts:

                async def init_with_callback(arch):
                    try:
                        res = await operators.initialize(archetype=arch)
                        cand = StrategyCandidate(
                            res.code,
                            archetype=res.archetype_name,
                            explanation=res.explanation,
                        )
                        candidate_callback(cand, origin="initial", status="valid")
                        return cand
                    except Exception as e:
                        dummy = StrategyCandidate(
                            "", archetype=arch, explanation=str(e)
                        )
                        candidate_callback(
                            dummy, origin="initial", status="invalid", err=str(e)
                        )
                        return None

                init_tasks.append(init_with_callback(c))

            init_outputs = await asyncio.gather(*init_tasks)
            initial_population.extend(
                [cand for cand in init_outputs if cand is not None]
            )

        # 4. Setup Evaluator & Engine
        evaluator = StrategyEvaluator(
            game=game,
            elo_k_factor=elo_k_factor,
            anchor_elo=anchor_elo,
            time_limit=time_limit,
        )
        engine = EvolutionEngine(
            game=game,
            operators=operators,
            evaluator=evaluator,
            population_size=pop_size,
            hof_max_size=hof_max_size,
            hof_num_all_time=hof_num_all_time,
            max_concept_strikes=max_strikes,
        )

        # Link journal to dashboard
        _active_dashboard.update_journal(engine.journal)

        # 5. Evolve
        progress_callback("Starting evolution loop")
        final_population = await engine.evolve(
            gens=gens,
            initial_population=initial_population,
            progress_callback=progress_callback,
            candidate_callback=candidate_callback,
            max_tokens=max_tokens,
        )

        # 6. Saving results
        if save_best and final_population:
            best = final_population[0]
            save_path = os.path.join(game_save_dir, "best_strategy.json")
            best.save_json(save_path)
            _active_dashboard.log_activity(
                f"[green]Best strategy saved to {save_path}[/green]"
            )

        if save_hof and engine.hof.members:
            for i, member in enumerate(engine.hof.members):
                save_path = os.path.join(game_save_dir, "hof", f"strategy_{i}.json")
                member.save_json(save_path)
            _active_dashboard.log_activity(
                f"[green]Hall of Fame ({len(engine.hof.members)} strategies) saved to {os.path.join(game_save_dir, 'hof')}[/green]"
            )

    finally:
        if _active_dashboard:
            _active_dashboard.stop()
            _active_dashboard = None

        # 7. Final Results
        if max_tokens is not None and global_usage_tracker.total_tokens >= max_tokens:
            console.print(
                f"\n[yellow]Termination triggered: Token limit of {max_tokens:,} reached or exceeded "
                f"(Used: {global_usage_tracker.total_tokens:,}).[/yellow]"
            )
        console.print("\n[bold green]Evolution Complete![/bold green]")
        if final_population:
            best = final_population[0]
            console.print(
                f"\n[bold]Best Strategy (Elo: {best.fitness.values[0]:.2f}):[/bold]"
            )
            console.print(best.code)

        # 8. Usage Stats
        table = Table(title="LLM Usage Statistics", box=box.ROUNDED)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        table.add_row("Total Requests", str(global_usage_tracker.total_requests))
        table.add_row("Cached Requests", str(global_usage_tracker.cached_requests))
        table.add_row("Failed Requests", str(global_usage_tracker.failed_requests))
        table.add_row("Prompt Tokens", f"{global_usage_tracker.total_prompt_tokens:,}")
        table.add_row(
            "Completion Tokens", f"{global_usage_tracker.total_completion_tokens:,}"
        )
        table.add_row("Total Tokens", f"{global_usage_tracker.total_tokens:,}")
        console.print(table)


@app.command()
def match(
    s1: str = typer.Option(..., "--s1", help="Path to strategy 1 JSON"),
    s2: str = typer.Option(..., "--s2", help="Path to strategy 2 JSON"),
    game_key: str = typer.Option("tictactoe", "--game", "-g", help="Game to play"),
    rounds: int = typer.Option(10, "--rounds", "-r", help="Number of rounds"),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show full match output"
    ),
    time_limit: float = typer.Option(
        0.1, "--time-limit", help="Execution time limit per move in seconds"
    ),
):
    """Run a match between two saved strategies."""
    if game_key not in GAMES:
        console.print(f"[red]Error: Game '{game_key}' not found.[/red]")
        return

    try:
        strat1 = StrategyCandidate.load_json(s1)
        strat2 = StrategyCandidate.load_json(s2)
    except Exception as e:
        console.print(f"[red]Error loading strategies: {e}[/red]")
        return

    game_cls = GAMES[game_key]
    game = game_cls()
    evaluator = StrategyEvaluator(game=game, time_limit=time_limit)

    s1_wins = 0
    s2_wins = 0
    draws = 0

    console.print(
        f"\n[bold blue]Starting Match:[/bold blue]\n"
        f"S1: [cyan]{strat1.archetype}[/cyan] ({s1})\n"
        f"S2: [cyan]{strat2.archetype}[/cyan] ({s2})\n"
        f"Game: {game_key} | Rounds: {rounds}\n"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description="Playing matches...", total=rounds)
        for i in range(rounds):
            # Alternating players for fairness if rounds > 1
            if i % 2 == 0:
                score = evaluator.play_match(strat1, strat2)
            else:
                score_rev = evaluator.play_match(strat2, strat1)
                score = 1.0 - score_rev

            if score == 1.0:
                s1_wins += 1
            elif score == 0.0:
                s2_wins += 1
            else:
                draws += 1

            if verbose:
                console.print(f"Round {i + 1}: Score={score}")

    table = Table(title="Match Results")
    table.add_column("Strategy", style="cyan")
    table.add_column("Wins", style="green")
    table.add_column("Win %", style="yellow")

    total = s1_wins + s2_wins + draws
    table.add_row(strat1.archetype, str(s1_wins), f"{(s1_wins / total * 100):.1f}%")
    table.add_row(strat2.archetype, str(s2_wins), f"{(s2_wins / total * 100):.1f}%")
    table.add_row("Draws", str(draws), f"{(draws / total * 100):.1f}%")

    console.print(table)


@app.command()
def autoresearch(
    game_key: str = typer.Option("tictactoe", "--game", "-g", help="Game to play"),
    model: str = typer.Option(
        "openai/gpt-oss-120b", "--model", "-m", help="LiteLLM model identifier"
    ),
    language: str = typer.Option(
        "python", "--language", "-l", help="Programming language for strategies"
    ),
    iters: Optional[int] = typer.Option(
        None, "--iters", "-i", help="Number of search iterations"
    ),
    max_tokens: Optional[int] = typer.Option(
        None, "--max-tokens", help="Max tokens before termination"
    ),
    concurrency: int = typer.Option(
        5, "--concurrency", "-c", help="Max concurrent LLM requests"
    ),
    delay: float = typer.Option(
        2.0,
        "--delay",
        "-d",
        help="Delay between requests in seconds to avoid rate limits",
    ),
    elo_k_factor: float = typer.Option(32.0, "--elo-k", help="Elo K-factor"),
    anchor_elo: float = typer.Option(
        1200.0, "--anchor-elo", help="Elo of the baseline Random strategy"
    ),
    hof_max_size: int = typer.Option(20, "--hof-size", help="Max Hall of Fame size"),
    save_dir: str = typer.Option(
        "evolved_strategies", "--save-dir", help="Directory to save strategies"
    ),
    save_best: bool = typer.Option(
        True, "--save-best/--no-save-best", help="Save the best strategy"
    ),
    journal_dropout: float = typer.Option(
        0.3,
        "--journal-dropout",
        help="Journal dropout rate to preserve diversity (0.0 to disable)",
    ),
    max_strikes: int = typer.Option(
        3, "--max-strikes", help="Max strikes before a failed hypothesis is blacklisted"
    ),
    time_limit: float = typer.Option(
        0.1, "--time-limit", help="Execution time limit per move in seconds"
    ),
    log_file: Optional[str] = typer.Option(
        None,
        "--log-file",
        help="Path to detailed log file. Defaults to detailed_run.log in save directory.",
    ),
    log_level: str = typer.Option(
        "INFO", "--log-level", help="Log level for detailed log file (DEBUG or INFO)"
    ),
):
    """Run baseline Autoresearch strategy discovery loop."""
    load_dotenv()

    # Ensure LiteLLM callbacks are registered
    import litellm
    from evo_gambit.llm.provider import (
        litellm_success_callback,
        litellm_failure_callback,
    )

    litellm.success_callback = [litellm_success_callback]
    litellm.failure_callback = [litellm_failure_callback]

    asyncio.run(
        async_autoresearch(
            game_key,
            model,
            language,
            iters,
            max_tokens,
            concurrency,
            delay,
            elo_k_factor,
            anchor_elo,
            hof_max_size,
            save_dir,
            save_best,
            journal_dropout,
            max_strikes,
            time_limit,
            log_file,
            log_level,
        )
    )


async def async_autoresearch(
    game_key: str,
    model: str,
    language: str,
    iters: Optional[int],
    max_tokens: Optional[int],
    concurrency: int,
    delay: float,
    elo_k_factor: float,
    anchor_elo: float,
    hof_max_size: int,
    save_dir: str,
    save_best: bool,
    journal_dropout: float,
    max_strikes: int,
    time_limit: float,
    log_file: Optional[str],
    log_level: str,
):
    if iters is None:
        iters = 10 if max_tokens is None else 100000

    import os
    import time

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    game_save_dir = os.path.join(save_dir, game_key, f"autoresearch_{timestamp}")
    os.makedirs(game_save_dir, exist_ok=True)

    # Resolve log file path
    actual_log_file = (
        log_file if log_file else os.path.join(game_save_dir, "detailed_run.log")
    )
    configure_logging(actual_log_file, log_level)

    # Candidates log path
    candidates_log_path = os.path.join(game_save_dir, "candidates.jsonl")

    # Candidates logger callback
    def candidate_callback(
        candidate: StrategyCandidate,
        origin: str,
        status: str,
        err: Optional[str] = None,
    ):
        import json

        record = {
            "timestamp": time.time(),
            "archetype": candidate.archetype,
            "explanation": candidate.explanation,
            "origin": origin,
            "status": status,
            "validation_error": err,
            "elo": candidate.fitness.values[0] if candidate.fitness.valid else None,
            "code": candidate.code,
        }
        with open(candidates_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    global _active_dashboard
    _active_dashboard = Dashboard(game_key, model)
    _active_dashboard.start()

    best = None
    try:
        current_description = "Initializing..."
        last_best_elo = None

        def progress_callback(
            description: str,
            best_elo: Optional[float] = None,
            best_name: Optional[str] = None,
        ):
            nonlocal current_description, last_best_elo
            current_description = description
            if best_elo is not None:
                last_best_elo = best_elo

            status = f"[bold cyan]▶ {current_description}[/bold cyan]"
            if last_best_elo is not None:
                status += f" | [bold green]Best Elo: {last_best_elo:.1f}[/bold green]"
            status += (
                f" | [yellow]Tokens: {global_usage_tracker.total_tokens:,}[/yellow]"
            )

            if _active_dashboard:
                _active_dashboard.update_stats(
                    generation=current_description,
                    best_elo=last_best_elo,
                    best_name=best_name,
                )
                _active_dashboard.progress.update(
                    _active_dashboard.task_id, description=status
                )
                _active_dashboard.refresh_layout()

        # Update progress on every LLM usage update
        global_usage_tracker.register_callback(
            lambda _: progress_callback(current_description)
        )

        progress_callback("Setting up game")

        # 1. Setup Game
        if game_key not in GAMES:
            _active_dashboard.log_activity(
                f"[red]Error: Game '{game_key}' not found.[/red]"
            )
            return
        game_cls = GAMES[game_key]
        game = game_cls()

        # 2. Setup LLM & Operators
        llm = LLMProviderFactory.create(
            provider_type="litellm",
            model_name=model,
            max_concurrency=concurrency,
            request_delay=delay,
        )

        # Import operators dynamically
        from evo_gambit.evolution.autoresearch import (
            LLMAutoresearchOperators,
            AutoresearchEngine,
        )

        operators = LLMAutoresearchOperators(
            llm=llm,
            game_context=game.get_rules(),
            game=game,
            journal_dropout_rate=journal_dropout,
            time_limit=time_limit,
            language=language,
        )

        # 3. Setup Evaluator
        evaluator = StrategyEvaluator(
            game=game,
            elo_k_factor=elo_k_factor,
            anchor_elo=anchor_elo,
            time_limit=time_limit,
        )

        # 4. Setup Engine
        engine = AutoresearchEngine(
            game=game,
            operators=operators,
            evaluator=evaluator,
            hof_max_size=hof_max_size,
            max_concept_strikes=max_strikes,
        )

        # Link journal to dashboard
        _active_dashboard.update_journal(engine.journal)

        # 5. Run Autoresearch
        progress_callback("Starting Autoresearch Loop")

        best = await engine.search(
            iters=iters,
            progress_callback=progress_callback,
            candidate_callback=candidate_callback,
            max_tokens=max_tokens,
        )

        # 6. Save results
        if save_best and best:
            save_path = os.path.join(game_save_dir, "best_strategy.json")
            best.save_json(save_path)
            _active_dashboard.log_activity(
                f"[green]Best strategy saved to {save_path}[/green]"
            )

    finally:
        if _active_dashboard:
            _active_dashboard.stop()
            _active_dashboard = None

        # 7. Print Results
        if max_tokens is not None and global_usage_tracker.total_tokens >= max_tokens:
            console.print(
                f"\n[yellow]Termination triggered: Token limit of {max_tokens:,} reached or exceeded "
                f"(Used: {global_usage_tracker.total_tokens:,}).[/yellow]"
            )
        console.print("\n[bold green]Autoresearch Loop Complete![/bold green]")
        if best:
            console.print(
                f"\n[bold]Best Strategy (Elo: {best.fitness.values[0]:.2f}):[/bold]"
            )
            console.print(best.code)

            # 8. Print Research Journal
            console.print("\n[bold cyan]=== Final Research Journal ===[/bold cyan]")

            if engine and engine.journal:
                table_lessons = Table(title="Lessons Learned", box=box.MINIMAL)
                table_lessons.add_column("Insight", style="green")
                for lesson in engine.journal.lessons_learned:
                    table_lessons.add_row(lesson)
                console.print(table_lessons)

                table_failed = Table(title="Failed Hypotheses", box=box.MINIMAL)
                table_failed.add_column("Idea", style="red")
                for failed in engine.journal.failed_hypotheses:
                    table_failed.add_row(failed)
                console.print(table_failed)

                table_success = Table(title="Successful Concepts", box=box.MINIMAL)
                table_success.add_column("Concept", style="cyan")
                for success in engine.journal.successful_concepts:
                    table_success.add_row(success)
                console.print(table_success)

        # 9. Usage Stats
        table = Table(title="LLM Usage Statistics", box=box.ROUNDED)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        table.add_row("Total Requests", str(global_usage_tracker.total_requests))
        table.add_row("Cached Requests", str(global_usage_tracker.cached_requests))
        table.add_row("Failed Requests", str(global_usage_tracker.failed_requests))
        table.add_row("Prompt Tokens", f"{global_usage_tracker.total_prompt_tokens:,}")
        table.add_row(
            "Completion Tokens", f"{global_usage_tracker.total_completion_tokens:,}"
        )
        table.add_row("Total Tokens", f"{global_usage_tracker.total_tokens:,}")
        console.print(table)


@app.command()
def view(
    strategy_path: str = typer.Argument(..., help="Path to strategy JSON file"),
):
    """View a saved strategy with rich formatting and syntax highlighting."""
    import os

    if not os.path.exists(strategy_path):
        console.print(
            f"[bold red]Error: Strategy file not found at '{strategy_path}'[/bold red]"
        )
        sys.exit(1)

    try:
        candidate = StrategyCandidate.load_json(strategy_path)
    except Exception as e:
        console.print(f"[bold red]Error loading strategy JSON: {e}[/bold red]")
        sys.exit(1)

    # Prepare metadata panel content
    metadata_table = Table.grid(padding=(0, 2))
    metadata_table.add_column(style="bold cyan")
    metadata_table.add_column(style="magenta")

    metadata_table.add_row("Archetype:", candidate.archetype)
    metadata_table.add_row("Explanation:", candidate.explanation)
    metadata_table.add_row("Generation:", str(candidate.generation))
    metadata_table.add_row("Age:", str(candidate.age))

    elo_val = candidate.fitness.values[0] if candidate.fitness.valid else "Unevaluated"
    if isinstance(elo_val, float):
        metadata_table.add_row("Elo Rating:", f"{elo_val:.2f}")
    else:
        metadata_table.add_row("Elo Rating:", str(elo_val))

    # Syntax highlight the strategy code
    syntax_code = Syntax(
        candidate.code, "python", theme="monokai", line_numbers=True, word_wrap=True
    )

    console.print()
    console.print(
        Panel(
            metadata_table,
            title="[bold green]★ Strategy Metadata ★[/bold green]",
            box=box.ROUNDED,
            border_style="green",
        )
    )
    console.print(
        Panel(
            syntax_code,
            title=f"[bold blue]Strategy Code ({strategy_path})[/bold blue]",
            box=box.ROUNDED,
            border_style="blue",
        )
    )


@app.command()
def api(
    host: str = typer.Option("127.0.0.1", "--host", help="API server host bind"),
    port: int = typer.Option(8000, "--port", help="API server port bind"),
):
    """Launch the FastAPI Play API server directly."""
    import uvicorn

    console.print(
        f"[bold green]Starting FastAPI Play Server on http://{host}:{port}...[/bold green]"
    )
    uvicorn.run("evo_gambit.api:app", host=host, port=port, reload=False)


@app.command()
def play(
    host: str = typer.Option("127.0.0.1", "--host", help="API server host bind"),
    port: int = typer.Option(8000, "--port", help="API server port bind"),
):
    """Launch the Play API server and automatically open the Web GUI in your default browser."""
    import uvicorn
    import webbrowser
    import threading
    import time

    def run_server():
        uvicorn.run("evo_gambit.api:app", host=host, port=port, log_level="warning")

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

    # Give uvicorn time to start
    time.sleep(1.5)

    url = f"http://{host}:{port}/"
    console.print(
        f"\n[bold green]🚀 Launching Evo-Gambit Web GUI at {url}[/bold green]"
    )
    console.print(
        "[dim]Press Ctrl+C in this terminal to stop the play session.[/dim]\n"
    )

    try:
        webbrowser.open(url)
    except Exception as e:
        console.print(f"[yellow]Failed to open browser automatically: {e}[/yellow]")
        console.print(f"Please open this link manually: [cyan]{url}[/cyan]")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Stopping play session. Goodbye![/bold yellow]")


if __name__ == "__main__":
    app()
