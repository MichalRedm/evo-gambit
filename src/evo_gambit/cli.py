import asyncio
import typer
from dotenv import load_dotenv

load_dotenv()
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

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
    matches_pop: int = typer.Option(
        4, "--m-pop", help="Number of matches against population per round"
    ),
    matches_hof: int = typer.Option(
        4, "--m-hof", help="Number of matches against HoF per round"
    ),
    matches_anchor: int = typer.Option(
        2, "--m-anchor", help="Number of matches against Anchor per round"
    ),
    time_limit: float = typer.Option(
        0.1, "--time-limit", help="Execution time limit per move in seconds"
    ),
):
    """Run an evolutionary experiment."""
    if game_key not in GAMES:
        console.print(f"[red]Error: Game '{game_key}' not found.[/red]")
        raise typer.Exit(1)

    console.print("[bold green]Starting Evolution[/bold green]")
    console.print(f"Game: [cyan]{game_key}[/cyan]")
    console.print(f"Model: [magenta]{model}[/magenta]")
    console.print(f"Population Size: {pop_size}")
    console.print(f"Generations: {gens}")

    async def evolve():
        # 2. Setup Game
        game = GAMES[game_key]()

        # 1. Setup LLM and Operators
        llm = LiteLLM(
            model_name=model, max_concurrency=concurrency, request_delay=delay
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
            population_size=pop_size,
            elo_k_factor=elo_k_factor,
            anchor_elo=anchor_elo,
            hof_max_size=hof_max_size,
            hof_num_all_time=hof_num_all_time,
            num_matches_pop=matches_pop,
            num_matches_hof=matches_hof,
            num_matches_anchor=matches_anchor,
            time_limit=time_limit,
        )
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(description="Evolving...", total=gens)

            for g in range(gens):
                progress.update(task, description=f"Generation {g + 1}/{gens}")
                population = await engine.evolve_generation(
                    initial_population=population if g == 0 else None
                )

                best = population[0]
                console.print(
                    f"Gen {g + 1} Best Fitness: [yellow]{best.fitness.values[0]:.4f}[/yellow]"
                )
                progress.advance(task)

        console.print("\n[bold green]Evolution Complete![/bold green]")
        best = population[0]
        console.print(f"Best Strategy Code:\n[blue]{best.code}[/blue]")

    asyncio.run(evolve())


if __name__ == "__main__":
    app()
