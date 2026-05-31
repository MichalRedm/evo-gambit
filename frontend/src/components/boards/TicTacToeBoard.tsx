import React from 'react';
import type { BoardProps } from '../GameRegistry';

const TicTacToeBoard: React.FC<BoardProps> = ({
  observation,
  legalActions,
  isHumanTurn,
  onApplyAction,
}) => {
  const board = observation?.board || Array(81).fill(null);

  const handleClick = (index: number) => {
    if (!isHumanTurn) return;
    if (legalActions.includes(index)) {
      onApplyAction(index);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '16px' }}>
      <div style={{ fontSize: '0.9rem', color: '#9CA3AF', marginBottom: '8px' }}>
        {isHumanTurn ? (
          <span style={{ color: '#00F2FE', fontWeight: 'bold' }} className="pulse-active">
            ★ YOUR TURN: Click any empty cell to place your move
          </span>
        ) : (
          <span>Opponent is contemplating...</span>
        )}
      </div>

      <div className="ttt-grid" style={{ width: '100%', maxWidth: '420px' }}>
        {board.map((cell: string | null, index: number) => {
          const isLegal = legalActions.includes(index);
          const cellClass = `ttt-cell ${cell ? cell.toLowerCase() : ''} ${isLegal && isHumanTurn ? 'legal' : ''}`;
          
          return (
            <div
              key={index}
              className={cellClass}
              onClick={() => handleClick(index)}
              title={`Cell ${Math.floor(index / 9) + 1}, ${(index % 9) + 1}`}
            >
              {cell}
            </div>
          );
        })}
      </div>
      
      <div style={{ display: 'flex', gap: '24px', fontSize: '0.85rem', color: '#9CA3AF', marginTop: '8px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ color: '#3B82F6', fontWeight: 'bold' }}>X</span> Player 0 (Human)
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ color: '#EF4444', fontWeight: 'bold' }}>O</span> Player 1 (AI)
        </div>
      </div>
    </div>
  );
};

export default TicTacToeBoard;
