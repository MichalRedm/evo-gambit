import os
import uuid
import sys
import time
import math
import random
from typing import List, Dict, Any, Callable, cast
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from evo_gambit.game import RPSGame, CheaterGame, TicTacToeGame
from evo_gambit.evolution import StrategyCandidate
from evo_gambit.evolution.decision import Decision
from evo_gambit.evolution.proxy import GameProxy, StrategyTimeout

app = FastAPI(title="Evo-Gambit Play API", version="0.1.0")

# Enable CORS for frontend development server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GAMES_MAP = {
    "rps": RPSGame,
    "cheater": CheaterGame,
    "tictactoe": TicTacToeGame,
}

# In-memory session store
# session_id -> session_dict
sessions: Dict[str, Dict[str, Any]] = {}


class SessionCreateRequest(BaseModel):
    game_key: str
    opponent_type: str  # "random" or a path to strategy json
    player_id: int = 0  # 0 or 1 (whether human is Player 0 or Player 1)
    time_limit: float = (
        0.2  # Time restriction of a strategy for making a move, in seconds
    )


class ActionRequest(BaseModel):
    action: Any


# --- Strategy Scanner Helper ---


def scan_strategies(game_key: str) -> List[Dict[str, Any]]:
    """
    Scans the evolved_strategies/{game_key} directory for candidates, and benchmarks directory.
    Returns metadata about found strategies.
    """
    strategies = []

    # Add random baseline anchor
    strategies.append(
        {
            "name": "Random Baseline (Anchor)",
            "path": "random",
            "elo": 1200.0,
            "archetype": "Random Player",
            "explanation": "Picks moves completely at random. Useful baseline.",
            "generation": 0,
            "age": 0,
            "run_timestamp": "Baseline",
        }
    )

    # Scan benchmarks/{game_key} if exists
    bench_dir = os.path.join("benchmarks", game_key)
    if os.path.exists(bench_dir):
        try:
            for item in os.listdir(bench_dir):
                if item.endswith(".json"):
                    item_path = os.path.join(bench_dir, item)
                    try:
                        cand = StrategyCandidate.load_json(item_path)
                        strategies.append(
                            {
                                "name": f"{cand.archetype} (Benchmark)",
                                "path": item_path,
                                "elo": cand.fitness.values[0]
                                if cand.fitness.valid
                                else 1300.0,
                                "archetype": cand.archetype,
                                "explanation": cand.explanation,
                                "generation": cand.generation,
                                "age": cand.age,
                                "run_timestamp": "Benchmark",
                            }
                        )
                    except Exception as e:
                        logger.error(f"Error loading benchmark {item_path}: {e}")
        except Exception as e:
            logger.error(f"Error listing benchmarks directory {bench_dir}: {e}")

    base_dir = os.path.join("evolved_strategies", game_key)
    if os.path.exists(base_dir):
        # Scan directories
        try:
            for run_dir in os.listdir(base_dir):
                run_path = os.path.join(base_dir, run_dir)
                if not os.path.isdir(run_path):
                    continue

                # Look for best_strategy.json
                best_json_path = os.path.join(run_path, "best_strategy.json")
                if os.path.exists(best_json_path):
                    try:
                        cand = StrategyCandidate.load_json(best_json_path)
                        strategies.append(
                            {
                                "name": f"Best Strat ({run_dir})",
                                "path": best_json_path,
                                "elo": cand.fitness.values[0]
                                if cand.fitness.valid
                                else 1200.0,
                                "archetype": cand.archetype,
                                "explanation": cand.explanation,
                                "generation": cand.generation,
                                "age": cand.age,
                                "run_timestamp": run_dir,
                            }
                        )
                    except Exception as e:
                        logger.error(f"Error loading {best_json_path}: {e}")

                # Also scan candidates.jsonl to find candidates if wanted
                candidates_path = os.path.join(run_path, "candidates.jsonl")
                if os.path.exists(candidates_path):
                    import json

                    try:
                        # Load up to 5 best candidates from candidates.jsonl
                        cands = []
                        with open(candidates_path, "r", encoding="utf-8") as f:
                            for line in f:
                                if not line.strip():
                                    continue
                                rec = json.loads(line)
                                if (
                                    rec.get("status") == "valid"
                                    and rec.get("elo") is not None
                                ):
                                    cands.append(rec)

                        # Sort candidates by Elo and take top unique ones
                        cands.sort(key=lambda x: x["elo"], reverse=True)
                        seen_archetypes = set()
                        added_count = 0
                        for c in cands:
                            if (
                                c["archetype"] in seen_archetypes
                                or c["archetype"] == "Random Player"
                            ):
                                continue
                            seen_archetypes.add(c["archetype"])

                            strategies.append(
                                {
                                    "name": f"{c['archetype']} (Candidate - {run_dir})",
                                    "path": f"candidate:{candidates_path}:{c['elo']}",
                                    "elo": c["elo"],
                                    "archetype": c["archetype"],
                                    "explanation": c["explanation"],
                                    "generation": 0,
                                    "age": 0,
                                    "run_timestamp": run_dir,
                                    "code": c[
                                        "code"
                                    ],  # Cache the code to load directly
                                }
                            )
                            added_count += 1
                            if added_count >= 3:
                                break
                    except Exception as e:
                        logger.error(
                            f"Error reading candidates.jsonl in {run_path}: {e}"
                        )

        except Exception as e:
            logger.error(f"Failed to scan strategies: {e}")

    # Sort all by Elo descending (putting random baseline at the end if it has low Elo)
    strategies.sort(key=lambda x: float(cast(float, x["elo"])), reverse=True)
    return strategies


# --- AI Turn Execution Helpers ---


def execute_with_timeout(
    func: Callable[..., Any], args: tuple, timeout_seconds: float
) -> Any:
    """Executes a function with a wall-clock time limit using sys.settrace."""
    start_time = time.time()

    def trace_lines(frame: Any, event: str, arg: Any) -> Callable[..., Any]:
        if event == "line":
            if time.time() - start_time > timeout_seconds:
                raise StrategyTimeout("Execution timed out")
        return trace_lines

    original_trace = sys.gettrace()
    try:
        sys.settrace(trace_lines)
        return func(*args)
    finally:
        sys.settrace(original_trace)


def run_ai_turn_if_needed(session_id: str):
    """
    Executes AI moves repeatedly as long as the current player is the AI opponent
    and the game is not terminal. Mutates the session state.
    """
    session = sessions.get(session_id)
    if not session:
        return

    game = session["game"]
    opponent_select_action = session["opponent_select_action"]
    opponent_mem = session["opponent_mem"]
    human_player_id = session["human_player_id"]
    ai_player_id = 1 - human_player_id
    time_limit = session.get("time_limit", 0.2)

    # Game loop for AI
    # Runs as long as game is not terminal and current player is the AI
    while not game.is_terminal(session["state"]):
        state = session["state"]

        # Check whose turn it is
        current_player = getattr(state, "current_player", state.turn % 2)
        if current_player == human_player_id:
            break

        # Calculate legal actions
        moves = game.get_legal_actions(state)
        if not moves:
            break

        # AI strategy select action
        obs_dict = game.get_observation(state, ai_player_id)
        decision = Decision(moves)
        game_proxy = GameProxy(game)

        t0 = time.time()
        try:
            if opponent_select_action:
                execute_with_timeout(
                    opponent_select_action,
                    (obs_dict, moves, game_proxy, decision, opponent_mem),
                    time_limit,
                )
            best_move = decision.get()
        except StrategyTimeout:
            elapsed = time.time() - t0
            logger.info(
                f"Opponent strategy reached its time limit of {time_limit}s in {elapsed:.4f}s, retrieving best anytime decision."
            )
            best_move = decision.get()
        except Exception as e:
            logger.error(f"Opponent strategy threw an exception: {e}")
            best_move = decision.get()

        # Fallback to random if decision is invalid or empty
        if best_move not in moves:
            best_move = random.choice(moves)

        # Apply move
        session["state"] = game.apply_action(session["state"], best_move)

        # Format log message
        action_desc = format_action(session["game_key"], best_move, ai_player_id)
        session["history_log"].append(f"Opponent (AI) played: {action_desc}")


def format_action(game_key: str, action: Any, player_id: int) -> str:
    """Format action values into descriptive strings."""
    if game_key == "tictactoe":
        row, col = divmod(action, 9)
        return f"Cell ({row + 1}, {col + 1}) - index {action}"
    elif game_key == "rps":
        return str(action).upper()
    elif game_key == "cheater":
        act_type = action.get("type")
        if act_type == "draw":
            return "Draw cards"
        elif act_type == "respond":
            return "CHECK!" if action.get("check") else "Pass (No check)"
        elif act_type == "put":
            card = action.get("card")
            decl = action.get("declaration")

            # Card mapping details
            vals = {11: "J", 12: "Q", 13: "K", 14: "A"}
            suits = {0: "♠", 1: "♥", 2: "♦", 3: "♣"}

            def c_str(c):
                v = vals.get(c[0], str(c[0]))
                s = suits.get(c[1], str(c[1]))
                return f"{v}{s}"

            return f"Put card [secret: {c_str(card)}] and declared: {c_str(decl)}"
    return str(action)


# --- REST API Endpoints ---


@app.get("/api/games")
def get_games():
    """List available games and their definitions."""
    return [
        {
            "key": "tictactoe",
            "name": "Tic-Tac-Toe 9x9",
            "description": "5-in-a-row Tic-Tac-Toe played on a 9x9 grid.",
            "rules": "Align 5 of your symbols (X or O) horizontally, vertically, or diagonally. Perfect information.",
        },
        {
            "key": "rps",
            "name": "Deck-based Rock-Paper-Scissors",
            "description": "Rock-Paper-Scissors with a limited deck of cards for each move.",
            "rules": "Each player has exactly n Rocks, n Papers, n Scissors. 3n rounds. Opponent's remaining counts are hidden.",
        },
        {
            "key": "cheater",
            "name": "Cheater (Bluffing Card Game)",
            "description": "Card bluffing game where players can lie about their plays.",
            "rules": "Put card declarations >= the previous card. You can lie! Check if opponent bluffs. If caught, draw 3. If wrong check, you draw 3.",
        },
    ]


@app.get("/api/strategies/{game_key}")
def get_strategies(game_key: str):
    """Scans and lists all saved evolved strategies for a game."""
    if game_key not in GAMES_MAP:
        raise HTTPException(status_code=400, detail="Invalid game key")
    return scan_strategies(game_key)


@app.post("/api/session/create")
def create_session(req: SessionCreateRequest):
    """Creates a new interactive battle session against a strategy."""
    if req.game_key not in GAMES_MAP:
        raise HTTPException(status_code=400, detail="Invalid game key")

    game_cls = GAMES_MAP[req.game_key]
    game = game_cls()

    # Load strategy candidate
    opponent_select_action = None
    opponent_cand = None

    if req.opponent_type == "random":
        opponent_cand = StrategyCandidate(
            "def select_action(observation, legal_actions, engine, decision, memory): import random; return random.choice(legal_actions)",
            archetype="Random Baseline",
        )
    elif req.opponent_type.startswith("candidate:"):
        # Re-scan to find matching candidate
        cands = scan_strategies(req.game_key)
        matched = None
        for c in cands:
            if c["path"] == req.opponent_type:
                matched = c
                break

        if matched and "code" in matched:
            opponent_cand = StrategyCandidate(
                code=matched["code"], archetype=matched["archetype"]
            )
        else:
            raise HTTPException(status_code=404, detail="Candidate strategy not found")
    else:
        # Load JSON strategy file
        if not os.path.exists(req.opponent_type):
            raise HTTPException(
                status_code=404,
                detail=f"Strategy file not found at {req.opponent_type}",
            )
        try:
            opponent_cand = StrategyCandidate.load_json(req.opponent_type)
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to load strategy file: {e}"
            )

    # Compile opponent code
    import typing

    env = {
        "math": math,
        "random": random,
        "Any": typing.Any,
        "List": typing.List,
        "Dict": typing.Dict,
        "Tuple": typing.Tuple,
        "Union": typing.Union,
        "Optional": typing.Optional,
        "Decision": Decision,
    }
    try:
        exec(opponent_cand.code, env)
        opponent_select_action = env.get("select_action") or env.get("score_cell")
        if not opponent_select_action:
            raise ValueError("No select_action or score_cell found in strategy code.")
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to compile strategy code: {e}"
        )

    # Setup session
    session_id = str(uuid.uuid4())
    state = game.get_initial_state()

    sessions[session_id] = {
        "game": game,
        "state": state,
        "opponent": opponent_cand,
        "opponent_select_action": opponent_select_action,
        "opponent_mem": {},
        "human_player_id": req.player_id,
        "token": session_id,
        "game_key": req.game_key,
        "history_log": ["Game started! Go get them."],
        "time_limit": req.time_limit,
    }

    # If AI goes first, run its turn
    run_ai_turn_if_needed(session_id)

    return {"token": session_id}


@app.get("/api/session/{token}")
def get_session(token: str):
    """Retrieve current session details."""
    session = sessions.get(token)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    game = session["game"]
    state = session["state"]
    human_id = session["human_player_id"]
    is_terminal = game.is_terminal(state)

    # Get masked observation and actions for human
    obs = game.get_observation(state, human_id)
    actions = game.get_legal_actions(state) if not is_terminal else []

    winner = getattr(state, "winner", None)
    reward = game.get_reward(state, human_id) if is_terminal else 0.0

    current_player = getattr(state, "current_player", state.turn % 2)

    import inspect

    sig = inspect.signature(game.render)
    if "viewer_id" in sig.parameters:
        rendered = game.render(state, viewer_id=human_id)
    else:
        rendered = game.render(state)

    return {
        "game_key": session["game_key"],
        "turn": state.turn,
        "current_player": current_player,
        "human_player_id": human_id,
        "is_human_turn": not is_terminal and (current_player == human_id),
        "observation": obs,
        "legal_actions": actions,
        "is_terminal": is_terminal,
        "winner": winner,
        "rendered": rendered,
        "history_log": session["history_log"],
        "reward": reward,
        "opponent_archetype": session["opponent"].archetype,
        "opponent_explanation": session["opponent"].explanation,
    }


@app.post("/api/session/{token}/action")
def apply_action(token: str, req: ActionRequest):
    """Applies human action and executes AI reaction turns."""
    session = sessions.get(token)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    game = session["game"]
    state = session["state"]
    human_id = session["human_player_id"]
    is_terminal = game.is_terminal(state)

    if is_terminal:
        raise HTTPException(status_code=400, detail="Game is already over")

    current_player = getattr(state, "current_player", state.turn % 2)
    if current_player != human_id:
        raise HTTPException(status_code=400, detail="It is not your turn")

    legal_moves = game.get_legal_actions(state)

    # Validate action matching
    human_action = req.action

    # In RPS and Cheater, legal actions might be dicts, strings, etc.
    # We do a lenient match for action legality
    def is_legal(act, legals):
        if act in legals:
            return True
        # Dict lenient matching
        if isinstance(act, dict):
            for leg in legals:
                if isinstance(leg, dict) and all(leg.get(k) == act.get(k) for k in act):
                    return True
        return False

    if not is_legal(human_action, legal_moves):
        # Allow finding closest dict match if actions are list/dict types
        # Cheater card structure handling
        matched_move = None
        if isinstance(human_action, dict) and session["game_key"] == "cheater":
            for m in legal_moves:
                if m.get("type") == human_action.get("type"):
                    if m.get("type") == "draw":
                        matched_move = m
                        break
                    elif m.get("type") == "respond" and m.get(
                        "check"
                    ) == human_action.get("check"):
                        matched_move = m
                        break
                    elif m.get("type") == "put":
                        # match tuple card and declaration list
                        c_match = tuple(human_action.get("card", []))
                        d_match = tuple(human_action.get("declaration", []))
                        if (
                            tuple(m.get("card", [])) == c_match
                            and tuple(m.get("declaration", [])) == d_match
                        ):
                            matched_move = m
                            break
        if matched_move:
            human_action = matched_move
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Illegal action: {human_action}. Legals: {legal_moves}",
            )

    # Apply human move
    session["state"] = game.apply_action(state, human_action)
    action_desc = format_action(session["game_key"], human_action, human_id)
    session["history_log"].append(f"You played: {action_desc}")

    # Run AI reaction turn
    run_ai_turn_if_needed(token)

    return get_session(token)


# --- Static Files Serving & Fallback ---

# Resolve static directory
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api", "static")

if os.path.exists(static_dir):
    logger.info(f"Serving compiled Web GUI assets from: {static_dir}")
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
else:
    logger.warning(
        f"Static directory not found at {static_dir}. Serving development placeholder."
    )

    @app.get("/", response_class=HTMLResponse)
    def serve_placeholder():
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Evo-Gambit GUI Placeholder</title>
            <style>
                body {
                    background: #0B0F19;
                    color: #FFFFFF;
                    font-family: 'Inter', sans-serif;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    justify-content: center;
                    height: 100vh;
                    margin: 0;
                }
                .card {
                    background: #1F2937;
                    border: 1px solid #374151;
                    padding: 40px;
                    border-radius: 12px;
                    text-align: center;
                    max-width: 600px;
                    box-shadow: 0 4px 20px rgba(0,0,0,0.5);
                }
                h1 { color: #00F2FE; margin-top: 0; }
                code {
                    background: #0B0F19;
                    padding: 8px 12px;
                    border-radius: 6px;
                    color: #4FACFE;
                    font-family: monospace;
                }
                p { line-height: 1.6; }
            </style>
        </head>
        <body>
            <div class="card">
                <h1>Evo-Gambit Web GUI</h1>
                <p>The FastAPI play server is successfully running!</p>
                <p>To access the visual dashboard, you must first compile the React application by running:</p>
                <p><code>cd frontend ; npm install ; npm run build</code></p>
                <p>This will output the compiled bundles into the package static folder, enabling full out-of-the-box local play.</p>
                <p><em>API base path: <a href="/api/games" style="color:#00F2FE;">/api/games</a></em></p>
            </div>
        </body>
        </html>
        """
