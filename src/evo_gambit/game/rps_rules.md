# Deck-based Rock-Paper-Scissors Rules

Deck-based Rock-Paper-Scissors (DRPS) is a strategic variant of the classic game, where players have a limited supply of each move.

## The Deck
- Each player starts with a "deck" containing:
    - **n** Rock cards
    - **n** Paper cards
    - **n** Scissors cards
- The parameter **n** is defined at the start of the game.
- Total number of rounds in a single game is **3n**.

## Gameplay
- The game consists of **3n** mini-rounds.
- in each mini-round, both players choose one card from their remaining deck to play.
- The choices are revealed simultaneously.

## Scoring
- **Rock** beats **Scissors**
- **Scissors** beats **Paper**
- **Paper** beats **Rock**
- If both players play the same card, the round is a **Tie**.
- In each round:
    - Winner gets **+1** point.
    - Loser gets **-1** point.
    - Tie results in **0** points for both.

## Winning
- The game ends after **3n** rounds when all cards have been used.
- The overall winner is the player with the highest cumulative score.

## Information
- Players know their own remaining cards.
- Players know the history of moves made by both sides in previous rounds.
- Players know the current score.
- During a round, a player does **not** know the opponent's choice for the current round until they have both committed their moves.
