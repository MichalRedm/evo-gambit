import asyncio
import typer
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from dotenv import load_dotenv

from evo_gambit.game import RPSGame, CheaterGame, TicTacToeGame
from evo_gambit.evolution import EvolutionEngine, LLMGeneticOperators, StrategyCandidate
from evo_gambit.llm.provider import LiteLLM

app = typer.Typer(help="Evo-Gambit: Evolving game strategies using LLMs")
# Force UTF-8 for Windows compatibility and rich formatting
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
def run(
    game_key: str = typer.Option("tictactoe", "--game", "-g", help="Game to play"),
    model: str = typer.Option(
        "ollama/phi3", "--model", "-m", help="LiteLLM model identifier"
    ),
    pop_size: int = typer.Option(10, "--pop-size", "-p", help="Population size"),
    gens: int = typer.Option(5, "--gens", "-n", help="Number of generations"),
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
):
    """Run evolutionary strategy generation."""
    load_dotenv()
    asyncio.run(
        async_run(
            game_key,
            model,
            pop_size,
            gens,
            concurrency,
            delay,
            elo_k_factor,
            anchor_elo,
            hof_max_size,
            hof_num_all_time,
        )
    )


async def async_run(
    game_key: str,
    model: str,
    pop_size: int,
    gens: int,
    concurrency: int,
    delay: float,
    elo_k_factor: float,
    anchor_elo: float,
    hof_max_size: int,
    hof_num_all_time: int,
):
    async with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # 1. Setup Game
        if game_key not in GAMES:
            console.print(f"[red]Error: Game '{game_key}' not found.[/red]")
            return
        game_cls = GAMES[game_key]
        game = game_cls()

        # 2. Setup LLM & Operators
        llm = LiteLLM(
            model_name=model,
            max_concurrent=concurrency,
            delay=delay,
        )
        operators = LLMGeneticOperators(llm=llm, game_context=game.get_rules())

        # 3. Initial Population (LLM-based with dynamic concepts)
        console.print("[yellow]Analyzing game and brainstorming concepts...[/yellow]")
        concepts = await operators.generate_concepts(n=pop_size)

        console.print(f"[yellow]Generating {pop_size} initial strategies...[/yellow]")
        init_tasks = [operators.initialize(archetype=c) for c in concepts]
        init_codes = await asyncio.gather(*init_tasks)
        population = [StrategyCandidate(code) for code in init_codes]

        # 4. Setup Engine
        engine = EvolutionEngine(
            game=game,
            operators=operators,
            pop_size=pop_size,
            elo_k_factor=elo_k_factor,
            anchor_elo=anchor_elo,
            hof_max_size=hof_max_size,
            hof_num_all_time=hof_num_all_time,
        )

        # 5. Evolve
        console.print(
            f"Starting Evolution\nGame: {game_key}\nModel: {model}\nPopulation Size: {pop_size}\nGenerations: {gens}"
        )
        await engine.evolve(
            gens=gens,
            initial_population=population,
            progress=progress,
        )

        # 6. Results
        console.print("\n[bold green]Evolution Complete![/bold green]")
        best = engine.hof.get_best_all_time(1)[0]
        console.print(f"\n[bold]Best Strategy (Elo: {best.elo:.2f}):[/bold]")
        console.print(best.source_code)


if __name__ == "__main__":
    app()
