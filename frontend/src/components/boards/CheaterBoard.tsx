import React, { useState } from 'react';
import { BoardProps } from '../GameRegistry';

const CheaterBoard: React.FC<BoardProps> = ({
  observation,
  legalActions,
  isHumanTurn,
  onApplyAction,
}) => {
  const [selectedCardIndex, setSelectedCardIndex] = useState<number | null>(null);
  
  // Declaration selections
  const [declValue, setDeclValue] = useState<number>(9);
  const [declSuit, setDeclSuit] = useState<number>(0);

  // Extract game values from observation
  const humanId = observation?.current_player ?? 0;
  const oppId = 1 - humanId;
  
  // Extract hands (opponent's hand is masked as empty [] in the observation, but we can see hand counts from state or observation structure)
  // Let's safe-read them
  const humanHand: [number, number][] = observation?.hands?.[humanId] || [];
  
  // Opponent card count (often exposed in state observations or counts, let's estimate from observation structure or fallback to 8)
  const oppCardCount = observation?.hands?.[oppId]?.length || 8; 

  const pile: [number, number][] = observation?.pile || [];
  const lastDecl: [number, number] | null = observation?.last_declaration || null;
  const pendingCheck = observation?.pending_check || false;

  const cardValuesMap: Record<number, string> = {
    9: '9', 10: '10', 11: 'J', 12: 'Q', 13: 'K', 14: 'A'
  };
  const cardSuitsMap: Record<number, { symbol: string, color: string, className: string }> = {
    0: { symbol: '♠', color: '#F3F4F6', className: 'suit-black' },
    1: { symbol: '♥', color: '#EF4444', className: 'suit-red' },
    2: { symbol: '♦', color: '#EF4444', className: 'suit-red' },
    3: { symbol: '♣', color: '#F3F4F6', className: 'suit-black' },
  };

  const getCardStr = (card: [number, number]) => {
    const val = cardValuesMap[card[0]] || str(card[0]);
    const suit = cardSuitsMap[card[1]]?.symbol || str(card[1]);
    return { val, suit, suitObj: cardSuitsMap[card[1]] };
  };

  const getMinDeclaredValue = (): number => {
    if (lastDecl) {
      return lastDecl[0];
    }
    return 9;
  };

  // Handlers
  const handleDraw = () => {
    if (!isHumanTurn) return;
    onApplyAction({ type: 'draw' });
    setSelectedCardIndex(null);
  };

  const handleRespond = (check: boolean) => {
    if (!isHumanTurn) return;
    onApplyAction({ type: 'respond', check });
  };

  const handlePutCard = () => {
    if (!isHumanTurn || selectedCardIndex === null) return;
    const trueCard = humanHand[selectedCardIndex];
    onApplyAction({
      type: 'put',
      card: trueCard,
      declaration: [declValue, declSuit]
    });
    setSelectedCardIndex(null);
  };

  // Filter legal declaration values
  const minVal = getMinDeclaredValue();
  const validDeclValues = Object.keys(cardValuesMap)
    .map(Number)
    .filter(val => val >= minVal);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', width: '100%' }}>
      
      {/* 1. OPPONENT CARD HAND BACKS */}
      <div style={{ textAlign: 'center' }}>
        <h4 style={{ fontSize: '0.85rem', color: '#EF4444', marginBottom: '8px' }}>
          Opponent Hand ({oppCardCount} cards)
        </h4>
        <div style={{ display: 'flex', justifyContent: 'center', gap: '6px', flexWrap: 'wrap' }}>
          {Array(oppCardCount).fill(0).map((_, i) => (
            <div
              key={i}
              style={{
                width: '40px',
                height: '60px',
                background: 'linear-gradient(135deg, #1E293B 0%, #0F172A 100%)',
                border: '1px solid rgba(255, 255, 255, 0.1)',
                borderRadius: '4px',
                boxShadow: '0 2px 4px rgba(0,0,0,0.3)',
                backgroundImage: 'repeating-linear-gradient(45deg, rgba(255,255,255,0.02) 0px, rgba(255,255,255,0.02) 2px, transparent 2px, transparent 10px)'
              }}
            />
          ))}
        </div>
      </div>

      {/* 2. PILE & DECLARATION DISPLAY */}
      <div className="glass-panel" style={{ 
        display: 'flex', 
        justifyContent: 'space-around', 
        alignItems: 'center', 
        padding: '16px',
        background: 'rgba(15, 23, 42, 0.6)'
      }}>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: '0.8rem', color: '#9CA3AF', marginBottom: '4px' }}>Center Pile</div>
          <div style={{ fontSize: '1.75rem', fontWeight: 'bold', color: 'var(--color-neon-blue)' }}>
            🃟 {pile.length} <span style={{ fontSize: '1rem', color: '#9CA3AF' }}>cards</span>
          </div>
        </div>

        <div style={{ borderLeft: '1px solid var(--border-glass)', height: '40px' }} />

        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: '0.8rem', color: '#9CA3AF', marginBottom: '4px' }}>Last Declaration</div>
          {lastDecl ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', justifyContent: 'center' }}>
              <span style={{ 
                fontSize: '1.25rem', 
                fontWeight: 'bold',
                color: cardSuitsMap[lastDecl[1]]?.color
              }}>
                {cardValuesMap[lastDecl[0]]}{cardSuitsMap[lastDecl[1]]?.symbol}
              </span>
              <span style={{ fontSize: '0.8rem', color: '#9CA3AF' }}>
                (Val: {lastDecl[0]})
              </span>
            </div>
          ) : (
            <div style={{ fontSize: '1rem', color: '#6B7280', fontStyle: 'italic' }}>None (Reset)</div>
          )}
        </div>
      </div>

      {/* 3. INTERACTIVE DECISION MODALS FOR PENDING CHECKS */}
      {pendingCheck && isHumanTurn && (
        <div className="glass-panel glass-panel-glow" style={{
          textAlign: 'center',
          borderWidth: '2px',
          padding: '24px',
          animation: 'slideIn 0.3s forwards'
        }}>
          <h3 style={{ color: 'var(--color-warning)', marginBottom: '8px' }}>⚠️ BLUFF RESPONSE REQUIRED</h3>
          <p style={{ fontSize: '0.9rem', color: '#F3F4F6', marginBottom: '16px' }}>
            Opponent placed a card and declared it is a <strong>{lastDecl ? `${cardValuesMap[lastDecl[0]]}${cardSuitsMap[lastDecl[1]]?.symbol}` : 'None'}</strong>.
            Do you think they are lying?
          </p>
          <div style={{ display: 'flex', justifyContent: 'center', gap: '16px' }}>
            <button className="btn-danger" onClick={() => handleRespond(true)}>
              🔍 CHECK BLUFF!
            </button>
            <button className="btn-secondary" onClick={() => handleRespond(false)}>
              ✓ PASS (NO CHECK)
            </button>
          </div>
        </div>
      )}

      {/* 4. PLAY CARD INTERFACE */}
      {!pendingCheck && isHumanTurn && (
        <div className="glass-panel" style={{ background: 'rgba(31, 41, 55, 0.25)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
            <h4 style={{ fontSize: '0.9rem', color: 'var(--color-neon-teal)' }}>
              {selectedCardIndex !== null ? 'Configure Bluff Declaration' : 'Your Action'}
            </h4>
            <button className="btn-secondary" style={{ padding: '6px 12px', fontSize: '0.75rem' }} onClick={handleDraw}>
              📥 DRAW 3 CARDS
            </button>
          </div>

          {selectedCardIndex !== null ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
                <div style={{ flex: 1, minWidth: '120px' }}>
                  <label style={{ fontSize: '0.8rem', color: '#9CA3AF', display: 'block', marginBottom: '4px' }}>
                    Declare Value (Must be ≥ {minVal})
                  </label>
                  <select 
                    className="select-input"
                    value={declValue}
                    onChange={(e) => setDeclValue(Number(e.target.value))}
                  >
                    {validDeclValues.map(v => (
                      <option key={v} value={v}>Value: {cardValuesMap[v]}</option>
                    ))}
                  </select>
                </div>

                <div style={{ flex: 1, minWidth: '120px' }}>
                  <label style={{ fontSize: '0.8rem', color: '#9CA3AF', display: 'block', marginBottom: '4px' }}>
                    Declare Suit
                  </label>
                  <select 
                    className="select-input"
                    value={declSuit}
                    onChange={(e) => setDeclSuit(Number(e.target.value))}
                  >
                    {Object.keys(cardSuitsMap).map(Number).map(s => (
                      <option key={s} value={s}>Suit: {cardSuitsMap[s].symbol}</option>
                    ))}
                  </select>
                </div>
              </div>

              <div style={{ display: 'flex', gap: '12px', marginTop: '4px' }}>
                <button className="btn-primary" style={{ flex: 1 }} onClick={handlePutCard}>
                  🚀 Play Card & Declare
                </button>
                <button className="btn-secondary" onClick={() => setSelectedCardIndex(null)}>
                  Cancel
                </button>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: '0.85rem', color: '#9CA3AF', textAlign: 'center', padding: '10px 0' }}>
              Select a card from your hand below to construct a play.
            </div>
          )}
        </div>
      )}

      {/* 5. HUMAN PLAYER HAND */}
      <div>
        <h4 style={{ fontSize: '0.9rem', color: '#3B82F6', marginBottom: '10px', textAlign: 'center' }}>
          Your Hand ({humanHand.length} cards)
        </h4>
        <div style={{ 
          display: 'flex', 
          justifyContent: 'center', 
          gap: '10px', 
          flexWrap: 'wrap',
          padding: '10px',
          background: 'rgba(255,255,255,0.02)',
          borderRadius: '12px',
          border: '1px dashed rgba(255,255,255,0.05)'
        }}>
          {humanHand.map((card, idx) => {
            const { val, suit, suitObj } = getCardStr(card);
            const isSelected = selectedCardIndex === idx;
            const canSelect = isHumanTurn && !pendingCheck;
            
            return (
              <div
                key={idx}
                className={`game-card ${!canSelect ? 'disabled' : ''} ${isSelected ? 'selected' : ''}`}
                onClick={() => canSelect && setSelectedCardIndex(idx)}
                style={{ 
                  width: '75px', 
                  height: '110px',
                  padding: '8px',
                  border: isSelected ? '2px solid var(--color-neon-purple)' : '1px solid var(--border-glass)'
                }}
              >
                {/* Top Corner */}
                <div style={{ width: '100%', display: 'flex', justifyContent: 'flex-start', fontSize: '0.9rem', fontWeight: 'bold' }}>
                  {val}
                </div>
                {/* Center Symbol */}
                <div className={suitObj.className} style={{ fontSize: '2rem', margin: '4px 0' }}>
                  {suit}
                </div>
                {/* Bottom Corner */}
                <div style={{ width: '100%', display: 'flex', justifyContent: 'flex-end', fontSize: '0.9rem', fontWeight: 'bold', transform: 'rotate(180deg)' }}>
                  {val}
                </div>
              </div>
            );
          })}
        </div>
      </div>

    </div>
  );
};

export default CheaterBoard;
