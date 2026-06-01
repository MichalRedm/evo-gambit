#pragma once
#include <vector>
#include <string>
#include <stdexcept>
#include "json.hpp"

using json = nlohmann::json;

class GameProxy {
public:
    std::vector<int> get_legal_actions(const json& state) {
        std::vector<int> actions;
        if (!state.contains("winner") || !state["winner"].is_null()) {
            return actions;
        }
        const auto& board = state["board"];
        for (int i = 0; i < board.size(); ++i) {
            if (board[i].is_null()) {
                actions.push_back(i);
            }
        }
        return actions;
    }

    json apply_action(const json& state, int action) {
        json new_state = state;
        const auto& board = state["board"];
        if (action < 0 || action >= 81 || !board[action].is_null()) {
            throw std::invalid_argument("Invalid action");
        }

        int current_player = state["current_player"];
        std::string symbol = (current_player == 0) ? "X" : "O";
        new_state["board"][action] = symbol;

        if (new_state.contains("history")) {
            new_state["history"].push_back(action);
        } else {
            new_state["history"] = {action};
        }

        int turn = 0;
        if (state.contains("turn")) turn = state["turn"];
        new_state["turn"] = turn + 1;

        if (_check_win_localized(new_state["board"], symbol, action)) {
            new_state["winner"] = current_player;
        } else {
            bool tie = true;
            for (const auto& cell : new_state["board"]) {
                if (cell.is_null()) {
                    tie = false;
                    break;
                }
            }
            if (tie) {
                new_state["winner"] = -1;
            } else {
                new_state["current_player"] = 1 - current_player;
            }
        }
        return new_state;
    }

    bool is_terminal(const json& state) {
        return state.contains("winner") && !state["winner"].is_null();
    }

    float get_reward(const json& state, int player_id) {
        if (!state.contains("winner") || state["winner"].is_null() || state["winner"] == -1) {
            return 0.0f;
        }
        return (state["winner"] == player_id) ? 1.0f : -1.0f;
    }
    
    std::vector<std::vector<int>> get_all_lines() {
        int size = 9;
        int win_len = 5;
        std::vector<std::vector<int>> lines;

        for (int r = 0; r < size; ++r) {
            for (int c = 0; c < size - win_len + 1; ++c) {
                std::vector<int> line;
                for (int i = 0; i < win_len; ++i) line.push_back(r * size + c + i);
                lines.push_back(line);
            }
        }
        for (int c = 0; c < size; ++c) {
            for (int r = 0; r < size - win_len + 1; ++r) {
                std::vector<int> line;
                for (int i = 0; i < win_len; ++i) line.push_back((r + i) * size + c);
                lines.push_back(line);
            }
        }
        for (int r = 0; r < size - win_len + 1; ++r) {
            for (int c = 0; c < size - win_len + 1; ++c) {
                std::vector<int> line;
                for (int i = 0; i < win_len; ++i) line.push_back((r + i) * size + (c + i));
                lines.push_back(line);
            }
        }
        for (int r = 0; r < size - win_len + 1; ++r) {
            for (int c = win_len - 1; c < size; ++c) {
                std::vector<int> line;
                for (int i = 0; i < win_len; ++i) line.push_back((r + i) * size + (c - i));
                lines.push_back(line);
            }
        }
        return lines;
    }

private:
    bool _check_win_localized(const json& board, const std::string& symbol, int action) {
        int size = 9;
        int win_len = 5;
        int r = action / size;
        int c = action % size;

        int directions[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

        for (int d = 0; d < 4; ++d) {
            int dr = directions[d][0];
            int dc = directions[d][1];
            int count = 1;

            for (int step = 1; step < win_len; ++step) {
                int nr = r + dr * step;
                int nc = c + dc * step;
                if (nr >= 0 && nr < size && nc >= 0 && nc < size && board[nr * size + nc] == symbol) {
                    count++;
                } else {
                    break;
                }
            }
            for (int step = 1; step < win_len; ++step) {
                int nr = r - dr * step;
                int nc = c - dc * step;
                if (nr >= 0 && nr < size && nc >= 0 && nc < size && board[nr * size + nc] == symbol) {
                    count++;
                } else {
                    break;
                }
            }
            if (count >= win_len) return true;
        }
        return false;
    }
};
