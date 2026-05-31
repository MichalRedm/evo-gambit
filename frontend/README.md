# Evo-Gambit Battlegrounds: Visual Dashboard & Play GUI

[![CI](https://github.com/MichalRedm/evo-gambit/actions/workflows/ci.yml/badge.svg)](https://github.com/MichalRedm/evo-gambit/actions/workflows/ci.yml)

This is the interactive visual dashboard and gameplay workspace for **Evo-Gambit**, built using **React**, **TypeScript**, and **Vite**. It enables users to configure battle matchups and play games in real time against evolved Python strategy agents.

---

## 🎨 Visual Design & Aesthetics

The dashboard features a high-fidelity **Obsidian & Glassmorphism** design theme:
* **Backgrounds**: Deep Obsidian dark theme (`#080B11`) with smooth accent glows.
* **Typography**: Google Web Fonts Outfit (Titles) and Inter (Body).
* **Accents**: Neon gradients (Cyan `#00F2FE` to Blue `#4FACFE` to Purple `#7F5AF0`) signifying modern tactical interfaces.
* **Responsiveness**: Smooth micro-animations for card hovers, action submissions, and round selections.

---

## 🧩 Pluggable Component Architecture

The interface is strictly modular, allowing developers to easily add a visual interface for any new game discipline:

1. **Pluggable Game Registry (`src/components/GameRegistry.tsx`)**:
   * Exposes a registry dictionary mapping unique game keys (`tictactoe`, `rps`, `cheater`) to their dedicated React board components.
   * To add a new game interface, simply code its visual component inside `src/components/boards/` and register it in this file.
2. **Generic Battle shell (`src/App.tsx`)**:
   * Coordinates game lobby creations, scanned strategy lists, active session state loops, ASCII visualization output, victory dialogs, and real-time step logging.

### Existing Visual Boards:
* **Tic-Tac-Toe 9x9 (`src/components/boards/TicTacToeBoard.tsx`)**: Renders the 81-cell board with hover previews for valid cells and neon symbols.
* **Rock-Paper-Scissors (`src/components/boards/RPSBoard.tsx`)**: Handles simultaneous lock states, deck counts, and card selections.
* **Cheater card game (`src/components/boards/CheaterBoard.tsx`)**: Shows face-up player hands, cards in pile, bluff selection drop-downs, and checking modals.

---

## ⚙️ Development & Build Configurations

### 1. Build Compilation Output
Vite's production build target is customized inside `vite.config.ts` to output directly into:
`../src/evo_gambit/api/static`

This enables the core Python backend's FastAPI server to serve the React visual dashboard out of the box whenever a user executes `evo-gambit play`, eliminating any local Node.js or npm runtime dependencies for casual players!

### 2. Developing Locally

To start a hot-reloading development server for editing the frontend files:

```bash
# Navigate to the frontend directory
cd frontend

# Install node dependencies
npm install

# Start the Vite development server (usually runs on http://localhost:5173/)
npm run dev
```

*Note: When developing locally, ensure the Python backend is also running (via `evo-gambit api` or `python -m uvicorn evo_gambit.api:app --reload`) so that API requests are proxied correctly.*
