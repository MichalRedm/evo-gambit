# Cheater Game Rules

Cheater is a card game for 2 players where the goal is to get rid of all your cards. It involves bluffing and deducing whether your opponent is telling the truth.

## The Deck
- The game uses a reduced deck of 24 cards.
- **Card Values**: 9, 10, 11 (Jack), 12 (Queen), 13 (King), 14 (Ace).
- **Suits/Colors**: 4 different colors (0, 1, 2, 3).
- Each combination of value and color exists exactly once.

## Setup
- Each player is dealt 8 cards at the beginning of the game.
- The remaining 8 cards are set aside (they are not used initially).
- A central **pile** is used to play cards into.

## Gameplay
Players take turns in sequence. On your turn, you must choose one of two actions:

### 1. Put a Card
- You select one card from your hand to place face-down on the pile (**True Card**).
- You announce a card value and color (**Declared Card**).
- **Rule of Ascension**: The value of the **Declared Card** must be greater than or equal to the value of the card declared by the previous player.
- If the pile is empty or has been reset, you can declare any card value.
- **Winning Constraint**: If you are playing your last card, you **cannot** cheat if the true value of the card is lower than the previous declaration. In other words, your winning move must be "legal" in terms of card values, even if you lie about the color.

### 2. Draw Cards
- Instead of playing a card, you can choose to draw from the pile.
- You take the **top 3 cards** (or fewer if the pile has less than 3) from the pile and add them to your hand.
- Drawing cards ends your turn and **resets** the pile state for declarations (the next player can play any card).

## Checking (The "Cheat!" Action)
Immediately after a player puts a card and makes a declaration, the opponent can choose to **Check** the move.

- If the opponent **Checks**:
    - The **True Card** is revealed.
    - If the player was **Cheating** (True Card != Declared Card):
        - The player who cheated must take the **top 3 cards** from the pile into their hand.
    - If the player was **Telling the Truth** (True Card == Declared Card):
        - The opponent (who checked) must take the **top 3 cards** from the pile into their hand.
    - After a check, the pile state is **reset** for declarations (the next player can play any card).
- If the opponent **does not Check**:
    - The turn ends, and the next player must play a card with a declared value $\ge$ the current declaration.

## Winning
- The first player to have **zero cards** in their hand wins the game.
- Note: A player can only win after their turn is fully processed (including potential checks from the opponent).

## Termination & Tie-Breaking
- To prevent infinite loops with certain strategies, the game has a **hard limit of 1000 turns**.
- If the game reaches 1000 turns without a winner, the player with the **fewer cards** in their hand is declared the winner.
- If both players have the same number of cards at the turn limit, the game ends in a draw (reward 0.0).

## Information
- Players know their own cards.
- Players know the history of declarations.
- Players know how many cards the opponent has.
- Players do **not** know the true values of cards in the pile (unless they check).
- Players do **not** know the opponent's cards.
