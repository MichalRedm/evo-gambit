import React, { useState } from 'react';
import { BoardProps } from '../GameRegistry';

const RPSBoard: React.FC<BoardProps> = ({
  observation,
  legalActions,
  isHumanTurn,
  onApplyAction,
}) => {
  const [selectedMove, setSelectedMove] = useState<string | null>(null);

  // Extract decks from observation
  // decks[0] is Player 0, decks[1] is Player 1
  const humanPlayerId = observation?.current_player ?? 0;
  const humanDeck = observation?.decks?.[humanPlayerId] || { rock: 0, paper: 0, scissors: 0 };
  const opponentDeck = observation?.decks?.[1 - humanPlayerId] || { rock: -1, paper: -1, scissors: -1 };

  const handlePlay = (move: string) => {
    if (!isHumanTurn) return;
    onApplyAction(move);
    setSelectedMove(null);
  };

  const getEmoji = (move: string) => {
    if (move === 'rock') return '🪨';
    if (move === 'paper') return '📄';
    return '✂️';
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '24px', width: '100%' }}>
      {/* Pending status / round cues */}
      <div style={{ textAlign: 'center' }}>
        {observation?.pending_move === 'HIDDEN' ? (
          <div style={{
            background: 'rgba(0, 242, 254, 0.1)',
            border: '1px solid var(--color-neon-teal)',
            padding: '8px 16px',
            borderRadius: '20px',
            color: 'var(--color-neon-teal)',
            fontSize: '0.85rem',
            fontWeight: 'bold',
            display: 'inline-block'
          }} className="pulse-active">
            ⚡ OPPONENT MOVED: AI has locked in its secret move!
          </div>
        ) : (
          <div style={{ fontSize: '0.85rem', color: '#9CA3AF' }}>
            Both players make simultaneous moves.
          </div>
        )}
      </div>

      {/* Opponent Masked Deck Card Section */}
      <div style={{ width: '100%' }}>
        <h4 style={{ fontSize: '0.9rem', color: '#EF4444', marginBottom: '8px', textAlign: 'center' }}>
          Opponent Deck Status (AI)
        </h4>
        <div style={{ display: 'flex', justifyContent: 'center', gap: '16px' }}>
          {['rock', 'paper', 'scissors'].map((m) => (
            <div
              key={m}
              className="game-card disabled"
              style={{ width: '75px', height: '110px', padding: '8px' }}
            >
              <div style={{ fontSize: '1.5rem' }}>{getEmoji(m)}</div>
              <div style={{ fontSize: '0.75rem', textTransform: 'capitalize', color: '#9CA3AF' }}>{m}</div>
              <div style={{
                background: 'rgba(255,255,255,0.05)',
                width: '100%',
                textAlign: 'center',
                borderRadius: '4px',
                fontSize: '0.75rem',
                color: '#6B7280',
                padding: '2px 0'
              }}>
                Count: ?
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Versus Indicator */}
      <div style={{
        fontFamily: 'var(--font-family-title)',
        fontSize: '1rem',
        color: '#6B7280',
        fontWeight: 'bold',
        textTransform: 'uppercase',
        letterSpacing: '0.2em'
      }}>
        VS
      </div>

      {/* Human Playable Deck Card Section */}
      <div style={{ width: '100%' }}>
        <h4 style={{ fontSize: '0.9rem', color: '#3B82F6', marginBottom: '12px', textAlign: 'center' }}>
          Your Available Deck {isHumanTurn && <span style={{ color: '#00F2FE' }} className="pulse-active">(Select a card to play)</span>}
        </h4>
        <div style={{ display: 'flex', justifyContent: 'center', gap: '16px' }}>
          {['rock', 'paper', 'scissors'].map((m) => {
            const count = humanDeck[m] || 0;
            const isLegal = legalActions.includes(m) && isHumanTurn && count > 0;
            const cardClass = `game-card ${isLegal ? '' : 'disabled'} ${selectedMove === m ? 'selected' : ''}`;
            
            return (
              <div
                key={m}
                className={cardClass}
                onClick={() => isLegal && handlePlay(m)}
              >
                <div style={{ fontSize: '2.5rem' }}>{getEmoji(m)}</div>
                <div style={{ fontSize: '0.85rem', textTransform: 'capitalize', fontWeight: 'bold' }}>{m}</div>
                <div style={{
                  background: isLegal ? 'rgba(0, 242, 254, 0.15)' : 'rgba(255,255,255,0.05)',
                  color: isLegal ? '#00F2FE' : '#9CA3AF',
                  width: '100%',
                  textAlign: 'center',
                  borderRadius: '4px',
                  fontSize: '0.8rem',
                  fontWeight: 'bold',
                  padding: '4px 0',
                  border: isLegal ? '1px solid rgba(0, 242, 254, 0.3)' : 'none'
                }}>
                  Count: {count}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export default RPSBoard;
