import asyncio
from typing import Optional
import sys

import typer
from rich.console import Console
from rich.table import Table
from rich import box
from rich.progress import Progress, SpinnerColumn, TextColumn
from dotenv import load_dotenv

from evo_gambit.game import RPSGame, CheaterGame, TicTacToeGame
from evo_gambit.evolution import EvolutionEngine, LLMGeneticOperators, StrategyCandidate
from evo_gambit.evolution.evaluator import StrategyEvaluator
from evo_gambit.llm.factory import LLMProviderFactory
from evo_gambit.llm.stats import global_usage_tracker

# Force UTF-8 for Windows compatibility and rich formatting
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

app = typer.Typer(help="Evo-Gambit: Evolving game strategies using LLMs")
console = Console(force_terminal=True)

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
    pop_size: int = typer.Option(10, "--pop-size", "-p", help="Population size"),
    gens: Optional[int] = typer.Option(
        None, "--gens", "-n", help="Number of generations"
    ),
    max_tokens: Optional[int] = typer.Option(
        None, "--max-tokens", help="Max tokens before termination"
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
):
    """Run evolutionary strategy generation."""
    load_dotenv()

    # Ensure LiteLLM callbacks are registered
    import litellm
    from evo_gambit.llm.provider import (
        litellm_success_callback,
        litellm_failure_callback,
    )

    if game_key == "cheater":
        console.print(
            "[yellow]Evolution for 'cheater' is currently disabled. Use this game key for benchmarking existing strategies via 'match'.[/yellow]"
        )
        return

    litellm.success_callback = [litellm_success_callback]
    litellm.failure_callback = [litellm_failure_callback]

    asyncio.run(
        async_run(
            game_key,
            model,
            pop_size,
            gens,
            max_tokens,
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
        )
    )


async def async_run(
    game_key: str,
    model: str,
    pop_size: int,
    gens: Optional[int],
    max_tokens: Optional[int],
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
):
    if gens is None:
        gens = 5 if max_tokens is None else 100000

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ):
            # 1. Setup Game
            if game_key not in GAMES:
                console.print(f"[red]Error: Game '{game_key}' not found.[/red]")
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
            console.print(
                "[yellow]Analyzing game and brainstorming concepts...[/yellow]"
            )
            concepts = await operators.generate_concepts(n=pop_size)

            console.print(
                f"[yellow]Generating {pop_size} initial strategies...[/yellow]"
            )
            init_tasks = [operators.initialize(archetype=c) for c in concepts]
            init_outputs = await asyncio.gather(*init_tasks)
            population = [
                StrategyCandidate(
                    res.code, archetype=res.archetype_name, explanation=res.explanation
                )
                for res in init_outputs
            ]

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

            # 5. Evolve
            console.print(
                f"Starting Evolution\nGame: {game_key}\nModel: {model}\nPopulation Size: {pop_size}\nGenerations: {gens}"
            )
            final_population = await engine.evolve(
                gens=gens,
                initial_population=population,
                max_tokens=max_tokens,
            )

            # 6. Saving results
            import os
            import time

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            game_save_dir = os.path.join(save_dir, game_key, timestamp)

            if save_best and final_population:
                best = final_population[0]
                save_path = os.path.join(game_save_dir, "best_strategy.json")
                best.save_json(save_path)
                console.print(f"[green]Best strategy saved to {save_path}[/green]")

            if save_hof and engine.hof.members:
                for i, member in enumerate(engine.hof.members):
                    save_path = os.path.join(game_save_dir, "hof", f"strategy_{i}.json")
                    member.save_json(save_path)
                console.print(
                    f"[green]Hall of Fame ({len(engine.hof.members)} strategies) saved to {os.path.join(game_save_dir, 'hof')}[/green]"
                )

            # 7. Results
            if (
                max_tokens is not None
                and global_usage_tracker.total_tokens >= max_tokens
            ):
                console.print(
                    f"\n[yellow]Termination triggered: Token limit of {max_tokens:,} reached or exceeded "
                    f"(Used: {global_usage_tracker.total_tokens:,}).[/yellow]"
                )
            console.print("\n[bold green]Evolution Complete![/bold green]")
            # Best strategy is the first member of the final population
            best = final_population[0]
            console.print(
                f"\n[bold]Best Strategy (Elo: {best.fitness.values[0]:.2f}):[/bold]"
            )
            console.print(best.code)
    finally:
        # 7. Usage Stats
        # Always show the table so the user sees the monitoring is active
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
):
    """Run baseline Autoresearch strategy discovery loop."""
    load_dotenv()

    # Ensure LiteLLM callbacks are registered
    import litellm
    from evo_gambit.llm.provider import (
        litellm_success_callback,
        litellm_failure_callback,
    )

    if game_key == "cheater":
        console.print(
            "[yellow]Autoresearch for 'cheater' is currently disabled. Use this game key for benchmarking existing strategies via 'match'.[/yellow]"
        )
        return

    litellm.success_callback = [litellm_success_callback]
    litellm.failure_callback = [litellm_failure_callback]

    asyncio.run(
        async_autoresearch(
            game_key,
            model,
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
        )
    )


async def async_autoresearch(
    game_key: str,
    model: str,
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
):
    if iters is None:
        iters = 10 if max_tokens is None else 100000

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ):
            # 1. Setup Game
            if game_key not in GAMES:
                console.print(f"[red]Error: Game '{game_key}' not found.[/red]")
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

            # 5. Run Autoresearch
            console.print(
                f"Starting Autoresearch Loop\nGame: {game_key}\nModel: {model}\nIterations: {iters}"
            )

            best = await engine.search(
                iters=iters,
                max_tokens=max_tokens,
            )

            # 6. Save results
            import os
            import time

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            game_save_dir = os.path.join(
                save_dir, game_key, f"autoresearch_{timestamp}"
            )

            if save_best and best:
                save_path = os.path.join(game_save_dir, "best_strategy.json")
                best.save_json(save_path)
                console.print(f"[green]Best strategy saved to {save_path}[/green]")

            # 7. Print Results
            if (
                max_tokens is not None
                and global_usage_tracker.total_tokens >= max_tokens
            ):
                console.print(
                    f"\n[yellow]Termination triggered: Token limit of {max_tokens:,} reached or exceeded "
                    f"(Used: {global_usage_tracker.total_tokens:,}).[/yellow]"
                )
            console.print("\n[bold green]Autoresearch Loop Complete![/bold green]")
            console.print(
                f"\n[bold]Best Strategy (Elo: {best.fitness.values[0]:.2f}):[/bold]"
            )
            console.print(best.code)

            # 8. Print Research Journal
            console.print("\n[bold cyan]=== Final Research Journal ===[/bold cyan]")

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

    finally:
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


if __name__ == "__main__":
    app()
