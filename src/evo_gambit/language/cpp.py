import json
import os
import subprocess
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger

from evo_gambit.game.base import BaseGame
from evo_gambit.language.base import LanguagePlugin, MatchProcess, BaseValidator


class CppValidator(BaseValidator):
    def __init__(self, game: BaseGame, time_limit: float, plugin: "CppPlugin"):
        super().__init__(game, time_limit)
        self.plugin = plugin

    def validate(self, code: str) -> Tuple[bool, str, Optional[str]]:
        # Remove Markdown fences if LLM included them
        cleaned = code.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if (
                lines[0].startswith("```cpp")
                or lines[0].startswith("```c++")
                or lines[0] == "```"
            ):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        game_key = self.game.__class__.__name__.replace("Game", "").lower()
        if "tictactoe" in game_key:
            game_key = "tictactoe"
        else:
            game_key = "generic"

        # 1. Compile
        try:
            exe_path = self.plugin._compile_code(cleaned, game_key)
        except RuntimeError as e:
            return False, cleaned, str(e)

        # 2. Dry run
        try:
            state = self.game.get_initial_state()
            moves = self.game.get_legal_actions(state)
            if not moves:
                return True, cleaned, None

            obs = self.game.get_observation(state, state.current_player)

            proc = subprocess.Popen(
                [exe_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            match_process = CppMatchProcess(proc)

            try:
                action = match_process.get_action(
                    obs, moves, {}, int(self.time_limit * 1000)
                )
                if action is None or action not in moves:
                    return (
                        False,
                        cleaned,
                        f"Logic Error: Selected move {action} not in legal moves {moves}",
                    )
            finally:
                match_process.close()

            return True, cleaned, None
        except Exception as e:
            import traceback

            tb = traceback.format_exc()
            return False, cleaned, f"Runtime Exception during dry-run:\n{e}\n{tb}"


class CppMatchProcess(MatchProcess):
    def __init__(self, process: subprocess.Popen):
        self.process = process

    def get_action(
        self,
        observation: Dict[str, Any],
        legal_actions: List[Any],
        memory: Dict[str, Any],
        time_limit_ms: int,
    ) -> Any:
        if not self.process.stdin or not self.process.stdout:
            raise RuntimeError("Process streams not available")

        # Prepare request
        request = {
            "observation": observation,
            "legal_actions": legal_actions,
            "memory": memory,
            "time_limit_ms": time_limit_ms,
        }

        req_str = json.dumps(request) + "\n"
        self.process.stdin.write(req_str)
        self.process.stdin.flush()

        best_action = None

        while True:
            line = self.process.stdout.readline()
            if not line:
                break

            line = line.strip()
            if line == "DONE":
                break

            try:
                msg = json.loads(line)
                if "action" in msg:
                    best_action = msg["action"]
                if "memory" in msg:
                    memory.clear()
                    memory.update(msg["memory"])
            except Exception:
                # Could be logging or error
                logger.debug(f"C++ strategy output: {line}")

        return best_action

    def close(self):
        try:
            if self.process.stdin:
                self.process.stdin.close()
            if self.process.stdout:
                self.process.stdout.close()
            self.process.terminate()
            self.process.wait(timeout=1.0)
        except Exception:
            self.process.kill()


class CppPlugin(LanguagePlugin):
    def __init__(self):
        self.cache_dir = os.path.join(".cache", "cpp_strats")
        os.makedirs(self.cache_dir, exist_ok=True)

    def _get_headers(self, game_key: str) -> str:
        return f"""
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <random>
#include "json.hpp"
#include "{game_key}.hpp"

using json = nlohmann::json;
using namespace std;

class Decision {{
public:
    int current_move;
    vector<int> legal_actions;
    
    Decision(vector<int> moves) : legal_actions(moves) {{
        if(!moves.empty()) current_move = moves[0];
        else current_move = -1;
    }}
    
    void update(int move) {{
        current_move = move;
        json out = {{"action", move}};
        cout << out.dump() << endl;
    }}
    
    int get() {{
        return current_move;
    }}
}};
"""

    def _get_main_loop(self) -> str:
        return """
int main() {
    string line;
    while (getline(cin, line)) {
        if (line.empty()) continue;
        
        try {
            json req = json::parse(line);
            json obs = req["observation"];
            vector<int> legal_actions = req["legal_actions"].get<vector<int>>();
            json memory = req["memory"];
            int time_limit_ms = req["time_limit_ms"].get<int>();
            
            GameProxy engine;
            Decision decision(legal_actions);
            
            select_action(obs, legal_actions, engine, decision, memory);
            
            json final_mem = {{"memory", memory}};
            cout << final_mem.dump() << endl;
            cout << "DONE" << endl;
        } catch (exception& e) {
            cerr << "Error: " << e.what() << endl;
            cout << "DONE" << endl;
        }
    }
    return 0;
}
"""

    def _compile_code(self, code: str, game_key: str) -> str:
        import hashlib

        code_hash = hashlib.md5(code.encode("utf-8")).hexdigest()
        exe_path = os.path.join(self.cache_dir, f"{code_hash}.exe")

        if os.path.exists(exe_path):
            return exe_path

        headers = self._get_headers(game_key)
        main_loop = self._get_main_loop()

        # The LLM code might contain its own headers or function definition.
        # We assume it ONLY provides the select_action function or logic.
        # But to be safe, we wrap it properly.
        
        full_code = headers + "\n" + code + "\n" + main_loop

        src_path = os.path.join(self.cache_dir, f"{code_hash}.cpp")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(full_code)

        include_dir = os.path.abspath(os.path.join("src", "evo_gambit", "game", "cpp"))
        try:
            # We assume g++ is in PATH
            cmd = [
                "g++",
                "-O3",
                "-std=c++17",
                "-I",
                include_dir,
                src_path,
                "-o",
                exe_path,
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            stderr = e.stderr
            if len(stderr) > 2000:
                stderr = stderr[:1000] + "\n... [TRUNCATED VERBOSE ERRORS] ...\n" + stderr[-1000:]
            logger.error(f"Compilation failed: {stderr}")
            raise RuntimeError(f"C++ Compilation failed:\n{stderr}")

        return exe_path

    def spawn_match_process(self, code: str, game: BaseGame) -> MatchProcess:
        game_key = game.__class__.__name__.replace("Game", "").lower()
        exe_path = self._compile_code(code, game_key)

        proc = subprocess.Popen(
            [exe_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return CppMatchProcess(proc)

    def get_validator(self, game: BaseGame, time_limit: float) -> BaseValidator:
        return CppValidator(game=game, time_limit=time_limit, plugin=self)
