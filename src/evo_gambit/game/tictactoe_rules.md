# Tic-Tac-Toe 9x9 (5-in-a-row) Rules

## Overview
This is a variation of Tic-Tac-Toe played on a 9x9 grid. The goal is to be the first player to form an unbroken line of 5 of your symbols (X or O) horizontally, vertically, or diagonally.

## Gameplay
1. The game is played on a 9x9 grid.
2. Two players take turns placing their symbol (Player 0 is 'X', Player 1 is 'O') in an empty cell.
3. The first player to get 5 symbols in a row (horizontal, vertical, or diagonal) wins.
4. If the grid is full and no player has 5 in a row, the game is a draw.

## Actions
- An action is an integer from 0 to 80, representing the index in the 9x9 grid (row * 9 + col).

## Rewards
- **Win**: +1.0
- **Loss**: -1.0
- **Draw/Ongoing**: 0.0
