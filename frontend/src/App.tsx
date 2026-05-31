/* eslint-disable @typescript-eslint/no-explicit-any */
import { useState, useEffect, useRef } from 'react';
import { GameRegistry } from './components/GameRegistry';

interface GameMetadata {
  key: string;
  name: string;
  description: string;
  rules: string;
}

interface StrategyMetadata {
  name: string;
  path: string;
  elo: number;
  archetype: string;
  explanation: string;
  generation: number;
  age: number;
  run_timestamp: string;
}

interface SessionStatus {
  game_key: string;
  turn: number;
  current_player: number;
  human_player_id: number;
  is_human_turn: boolean;
  observation: any;
  legal_actions: any[];
  is_terminal: boolean;
  winner: number | null;
  rendered: string;
  history_log: string[];
  reward: number;
  opponent_archetype: string;
  opponent_explanation: string;
}

const API_BASE = '/api'; // Proxied/routed directly to FastAPI

function App() {
  // Lobby State
  const [games, setGames] = useState<GameMetadata[]>([]);
  const [strategies, setStrategies] = useState<StrategyMetadata[]>([]);
  const [selectedGameKey, setSelectedGameKey] = useState<string>('tictactoe');
  const [selectedStrategyPath, setSelectedStrategyPath] = useState<string>('random');
  const [humanPlayerId, setHumanPlayerId] = useState<number>(0);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Active Game State
  const [sessionToken, setSessionToken] = useState<string | null>(null);
  const [sessionStatus, setSessionStatus] = useState<SessionStatus | null>(null);
  const [isActionSubmitting, setIsActionSubmitting] = useState<boolean>(false);

  // Log scrolling ref
  const logEndRef = useRef<HTMLDivElement>(null);

  // 1. Fetch available games on startup
  useEffect(() => {
    async function loadGames() {
      try {
        const res = await fetch(`${API_BASE}/games`);
        if (!res.ok) throw new Error("Failed to fetch games");
        const data = await res.json();
        setGames(data);
        if (data.length > 0) {
          setSelectedGameKey(data[0].key);
        }
      } catch (err: any) {
        console.error(err);
        setErrorMsg("Failed to connect to play API. Please verify the Python server is running.");
      }
    }
    loadGames();
  }, []);

  // 2. Fetch available strategies when selected game changes
  useEffect(() => {
    if (!selectedGameKey) return;
    async function loadStrategies() {
      try {
        setIsLoading(true);
        const res = await fetch(`${API_BASE}/strategies/${selectedGameKey}`);
        if (!res.ok) throw new Error("Failed to fetch strategies");
        const data = await res.json();
        setStrategies(data);
        if (data.length > 0) {
          setSelectedStrategyPath(data[0].path);
        } else {
          setSelectedStrategyPath('random');
        }
      } catch (err) {
        console.error(err);
        setStrategies([]);
        setSelectedStrategyPath('random');
      } finally {
        setIsLoading(false);
      }
    }
    loadStrategies();
  }, [selectedGameKey]);

  // Scroll log panel to bottom on log updates
  useEffect(() => {
    if (logEndRef.current) {
      logEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [sessionStatus?.history_log]);

  // 3. Action Handlers
  const handleStartGame = async () => {
    try {
      setIsLoading(true);
      setErrorMsg(null);
      
      const res = await fetch(`${API_BASE}/session/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          game_key: selectedGameKey,
          opponent_type: selectedStrategyPath,
          player_id: humanPlayerId
        })
      });

      if (!res.ok) {
        const details = await res.json();
        throw new Error(details.detail || "Failed to create session");
      }

      const { token } = await res.json();
      setSessionToken(token);
      
      // Load initial state
      await refreshSession(token);
    } catch (err: any) {
      console.error(err);
      setErrorMsg(err.message || "Failed to initialize game session");
    } finally {
      setIsLoading(false);
    }
  };

  const refreshSession = async (token: string) => {
    try {
      const res = await fetch(`${API_BASE}/session/${token}`);
      if (!res.ok) throw new Error("Failed to load session details");
      const status: SessionStatus = await res.json();
      setSessionStatus(status);
    } catch (err) {
      console.error(err);
      setErrorMsg("Connection error reading session status.");
    }
  };

  const handleApplyAction = async (action: any) => {
    if (!sessionToken || isActionSubmitting) return;
    try {
      setIsActionSubmitting(true);
      setErrorMsg(null);

      const res = await fetch(`${API_BASE}/session/${sessionToken}/action`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action })
      });

      if (!res.ok) {
        const details = await res.json();
        throw new Error(details.detail || "Action rejected by game server");
      }

      const updatedStatus: SessionStatus = await res.json();
      setSessionStatus(updatedStatus);
    } catch (err: any) {
      console.error(err);
      setErrorMsg(err.message || "Action failed.");
    } finally {
      setIsActionSubmitting(false);
    }
  };

  const handleExitGame = () => {
    setSessionToken(null);
    setSessionStatus(null);
    setErrorMsg(null);
    // Reload strategies list to refresh the status if needed
    if (selectedGameKey) {
      fetch(`${API_BASE}/strategies/${selectedGameKey}`)
        .then(res => res.json())
        .then(data => setStrategies(data))
        .catch(console.error);
    }
  };

  // 4. Render Helpers
  const selectedGameMeta = games.find(g => g.key === selectedGameKey);
  const selectedStrategyMeta = strategies.find(s => s.path === selectedStrategyPath);

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      
      {/* Top Header */}
      <header className="glass-panel" style={{
        margin: '20px',
        padding: '16px 30px',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        background: 'rgba(10, 15, 30, 0.8)',
        borderColor: 'rgba(0, 242, 254, 0.15)'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <span style={{ 
            fontSize: '2rem', 
            background: 'linear-gradient(135deg, var(--color-neon-blue) 0%, var(--color-neon-teal) 100%)',
            WebkitBackgroundClip: 'text',
            WebkitTextFillColor: 'transparent',
            fontWeight: '800',
            fontFamily: 'var(--font-family-title)'
          }}>
            EVO-GAMBIT
          </span>
          <div style={{ 
            background: 'rgba(127, 90, 240, 0.15)',
            border: '1px solid var(--color-neon-purple)',
            color: '#A78BFA',
            padding: '2px 8px',
            borderRadius: '4px',
            fontSize: '0.75rem',
            fontWeight: 'bold',
            textTransform: 'uppercase',
            letterSpacing: '0.05em'
          }}>
            BATTLEGROUNDS
          </div>
        </div>
        
        {sessionToken && sessionStatus && (
          <div style={{ display: 'flex', gap: '20px', alignItems: 'center' }}>
            <div style={{ textAlign: 'right' }}>
              <div style={{ fontSize: '0.75rem', color: '#9CA3AF' }}>Opponent Agent</div>
              <div style={{ fontSize: '0.9rem', fontWeight: 'bold', color: 'var(--color-neon-teal)' }}>
                {sessionStatus.opponent_archetype}
              </div>
            </div>
            <button className="btn-secondary" style={{ padding: '8px 16px', fontSize: '0.8rem' }} onClick={handleExitGame}>
              Leave Battle
            </button>
          </div>
        )}
      </header>

      {/* Main Panel Content */}
      <main style={{ flex: 1, padding: '0 20px 20px 20px', display: 'flex', flexDirection: 'column' }}>
        
        {/* Connection/Logic Errors Alert */}
        {errorMsg && (
          <div className="glass-panel" style={{
            background: 'rgba(239, 68, 68, 0.15)',
            borderColor: 'var(--color-danger)',
            color: '#FCA5A5',
            marginBottom: '20px',
            padding: '16px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center'
          }}>
            <span>⚠️ {errorMsg}</span>
            <button style={{ background: 'none', border: 'none', color: '#FCA5A5', cursor: 'pointer', fontWeight: 'bold' }} onClick={() => setErrorMsg(null)}>
              ✕
            </button>
          </div>
        )}

        {!sessionToken ? (
          /* ========================================================================= */
          /* LOBBY VIEW                                                                */
          /* ========================================================================= */
          <div style={{ 
            display: 'grid', 
            gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', 
            gap: '24px',
            flex: 1
          }}>
            
            {/* LOBBY PANE 1: Choose Game */}
            <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
              <h2 style={{ color: 'var(--color-neon-blue)', fontSize: '1.4rem', borderBottom: '1px solid var(--border-glass)', paddingBottom: '12px' }}>
                1. Select Game Discipline
              </h2>
              
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                {games.map((g) => (
                  <div 
                    key={g.key}
                    onClick={() => setSelectedGameKey(g.key)}
                    style={{
                      background: selectedGameKey === g.key ? 'rgba(79, 172, 254, 0.15)' : 'rgba(255,255,255,0.02)',
                      border: '1px solid',
                      borderColor: selectedGameKey === g.key ? 'var(--color-neon-blue)' : 'var(--border-glass)',
                      borderRadius: '12px',
                      padding: '16px',
                      cursor: 'pointer',
                      transition: 'var(--transition-smooth)'
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                      <span style={{ fontWeight: 'bold', fontSize: '1.05rem', color: selectedGameKey === g.key ? '#FFFFFF' : 'var(--text-secondary)' }}>
                        {g.name}
                      </span>
                      {selectedGameKey === g.key && <span style={{ color: 'var(--color-neon-teal)', fontSize: '0.8rem' }}>● SELECTED</span>}
                    </div>
                    <p style={{ fontSize: '0.85rem', color: '#9CA3AF', lineHeight: '1.4' }}>
                      {g.description}
                    </p>
                  </div>
                ))}
              </div>

              {selectedGameMeta && (
                <div className="glass-panel" style={{ background: 'rgba(15, 23, 42, 0.4)', padding: '14px', fontSize: '0.85rem' }}>
                  <div style={{ color: 'var(--color-neon-teal)', fontWeight: 'bold', marginBottom: '4px' }}>Discipline Rules:</div>
                  <div style={{ color: '#E5E7EB', lineHeight: '1.5' }}>{selectedGameMeta.rules}</div>
                </div>
              )}
            </div>

            {/* LOBBY PANE 2: Choose Opponent Strategy */}
            <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
              <h2 style={{ color: 'var(--color-neon-teal)', fontSize: '1.4rem', borderBottom: '1px solid var(--border-glass)', paddingBottom: '12px' }}>
                2. Select Evolved Opponent
              </h2>

              {isLoading ? (
                <div style={{ display: 'flex', justifyContent: 'center', padding: '40px', color: '#9CA3AF' }}>
                  Scanning evolved_strategies/...
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', flex: 1, overflowY: 'auto', maxHeight: '380px', paddingRight: '4px' }}>
                  {strategies.length === 0 ? (
                    <div style={{ textAlign: 'center', padding: '20px', color: '#6B7280', fontStyle: 'italic' }}>
                      No evolved strategies found for this game. Random baseline selected automatically.
                    </div>
                  ) : (
                    strategies.map((strat) => (
                      <div
                        key={strat.path}
                        onClick={() => setSelectedStrategyPath(strat.path)}
                        style={{
                          background: selectedStrategyPath === strat.path ? 'rgba(0, 242, 254, 0.08)' : 'rgba(255,255,255,0.02)',
                          border: '1px solid',
                          borderColor: selectedStrategyPath === strat.path ? 'var(--color-neon-teal)' : 'var(--border-glass)',
                          borderRadius: '12px',
                          padding: '14px',
                          cursor: 'pointer',
                          transition: 'var(--transition-smooth)'
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                          <span style={{ fontWeight: 'bold', fontSize: '0.95rem' }}>{strat.name}</span>
                          <span style={{ 
                            background: 'rgba(0, 242, 254, 0.15)',
                            color: 'var(--color-neon-teal)',
                            padding: '2px 6px',
                            borderRadius: '4px',
                            fontSize: '0.8rem',
                            fontWeight: 'bold'
                          }}>
                            Elo: {Math.round(strat.elo)}
                          </span>
                        </div>
                        
                        <div style={{ fontSize: '0.75rem', color: '#6B7280', marginBottom: '6px' }}>
                          Archetype: <span style={{ color: 'var(--color-neon-purple)' }}>{strat.archetype}</span>
                        </div>
                        
                        <p style={{ fontSize: '0.8rem', color: '#9CA3AF', lineClamp: '2', WebkitLineClamp: 2, display: '-webkit-box', WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                          {strat.explanation}
                        </p>
                      </div>
                    ))
                  )}
                </div>
              )}

              {selectedStrategyMeta && (
                <div className="glass-panel" style={{ background: 'rgba(15, 23, 42, 0.4)', padding: '14px', fontSize: '0.85rem' }}>
                  <div style={{ color: 'var(--color-neon-purple)', fontWeight: 'bold', marginBottom: '4px' }}>Opponent Logic:</div>
                  <div style={{ color: '#E5E7EB', lineHeight: '1.4' }}>{selectedStrategyMeta.explanation}</div>
                </div>
              )}
            </div>

            {/* LOBBY PANE 3: Order Selection & Fight Trigger */}
            <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', gap: '24px', justifyContent: 'center' }}>
              <div style={{ textAlign: 'center' }}>
                <h2 style={{ color: 'var(--color-neon-purple)', fontSize: '1.6rem', marginBottom: '8px' }}>
                  3. Battle Configuration
                </h2>
                <p style={{ fontSize: '0.85rem', color: '#9CA3AF' }}>Set your side and launch the game session.</p>
              </div>

              {/* Order selector */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                <label style={{ fontSize: '0.9rem', color: '#9CA3AF', fontWeight: 'bold' }}>Player Side</label>
                <div style={{ display: 'flex', gap: '12px' }}>
                  <button 
                    className="btn-secondary" 
                    style={{ 
                      flex: 1, 
                      borderColor: humanPlayerId === 0 ? 'var(--color-neon-blue)' : 'var(--border-glass)',
                      background: humanPlayerId === 0 ? 'rgba(79, 172, 254, 0.1)' : 'transparent',
                      color: humanPlayerId === 0 ? '#FFFFFF' : '#9CA3AF'
                    }}
                    onClick={() => setHumanPlayerId(0)}
                  >
                    🚀 Player 0 (Goes First)
                  </button>
                  <button 
                    className="btn-secondary" 
                    style={{ 
                      flex: 1, 
                      borderColor: humanPlayerId === 1 ? 'var(--color-neon-blue)' : 'var(--border-glass)',
                      background: humanPlayerId === 1 ? 'rgba(79, 172, 254, 0.1)' : 'transparent',
                      color: humanPlayerId === 1 ? '#FFFFFF' : '#9CA3AF'
                    }}
                    onClick={() => setHumanPlayerId(1)}
                  >
                    🛡 Player 1 (Goes Second)
                  </button>
                </div>
              </div>

              <div style={{ borderTop: '1px solid var(--border-glass)', paddingTop: '20px' }}>
                <button 
                  className="btn-primary" 
                  style={{ width: '100%', padding: '16px 24px', fontSize: '1.1rem', justifyContent: 'center' }}
                  onClick={handleStartGame}
                  disabled={isLoading}
                >
                  ⚔️ START BATTLE
                </button>
              </div>
            </div>

          </div>
        ) : (
          /* ========================================================================= */
          /* BATTLE ROOM VIEW                                                          */
          /* ========================================================================= */
          <div style={{ 
            display: 'grid', 
            gridTemplateColumns: 'minmax(320px, 1.4fr) minmax(280px, 1fr)', 
            gap: '24px',
            flex: 1,
            height: 'calc(100vh - 120px)'
          }}>
            
            {/* BATTLE LEFT PANEL: Interactive Board */}
            <div className="glass-panel" style={{ 
              display: 'flex', 
              flexDirection: 'column', 
              justifyContent: 'center', 
              alignItems: 'center',
              position: 'relative'
            }}>
              
              {/* Load indicator Overlay */}
              {isActionSubmitting && (
                <div style={{
                  position: 'absolute',
                  top: 0, left: 0, right: 0, bottom: 0,
                  background: 'rgba(8, 11, 17, 0.7)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  borderRadius: '16px',
                  zIndex: 10,
                  fontSize: '1.25rem',
                  color: 'var(--color-neon-teal)',
                  fontWeight: 'bold'
                }} className="pulse-active">
                  💥 Processing Strategy Turn...
                </div>
              )}

              {sessionStatus && (
                (() => {
                  const GameBoard = GameRegistry[sessionStatus.game_key];
                  if (!GameBoard) {
                    return <div style={{ color: 'red' }}>Board visual not implemented for {sessionStatus.game_key}</div>;
                  }
                  return (
                    <GameBoard
                      gameKey={sessionStatus.game_key}
                      observation={sessionStatus.observation}
                      legalActions={sessionStatus.legal_actions}
                      isHumanTurn={sessionStatus.is_human_turn}
                      onApplyAction={handleApplyAction}
                    />
                  );
                })()
              )}
            </div>

            {/* BATTLE RIGHT PANEL: Logs and ASCII view */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', height: '100%' }}>
              
              {/* 1. History log */}
              <div className="glass-panel" style={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: '180px' }}>
                <h3 style={{ fontSize: '0.95rem', color: '#9CA3AF', marginBottom: '8px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Battle History Logs
                </h3>
                
                <div style={{ 
                  flex: 1, 
                  overflowY: 'auto', 
                  background: 'rgba(10, 15, 25, 0.7)', 
                  border: '1px solid var(--border-glass)',
                  borderRadius: '8px',
                  padding: '12px',
                  fontFamily: 'var(--font-family-body)',
                  fontSize: '0.85rem',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '8px'
                }}>
                  {sessionStatus?.history_log.map((log, index) => {
                    const isYou = log.startsWith("You played:");
                    const isAI = log.startsWith("Opponent (AI)");
                    const color = isYou ? '#60A5FA' : isAI ? '#F87171' : '#A78BFA';
                    
                    return (
                      <div key={index} style={{ borderBottom: '1px solid rgba(255,255,255,0.02)', paddingBottom: '4px' }}>
                        <span style={{ color, fontWeight: 'bold' }}>
                          {isYou ? '👤 ' : isAI ? '🤖 ' : '⚙️ '}
                        </span>
                        <span style={{ color: isYou || isAI ? '#E5E7EB' : 'var(--text-secondary)' }}>{log}</span>
                      </div>
                    );
                  })}
                  <div ref={logEndRef} />
                </div>
              </div>

              {/* 2. Raw ASCII visualization */}
              <div className="glass-panel" style={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: '180px' }}>
                <h3 style={{ fontSize: '0.95rem', color: '#9CA3AF', marginBottom: '8px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Raw Engine Context (ASCII Art)
                </h3>
                <pre style={{
                  flex: 1,
                  overflow: 'auto',
                  background: '#04060A',
                  border: '1px solid var(--border-glass)',
                  borderRadius: '8px',
                  padding: '12px',
                  fontFamily: 'monospace',
                  fontSize: '0.8rem',
                  color: 'var(--color-success)',
                  lineHeight: '1.4',
                  whiteSpace: 'pre'
                }}>
                  {sessionStatus?.rendered}
                </pre>
              </div>

            </div>

          </div>
        )}

      </main>

      {/* ========================================================================= */
      /* GAME OVER SPLASH OVERLAY MODAL                                            */
      /* ========================================================================= */}
      {sessionStatus?.is_terminal && (
        <div style={{
          position: 'fixed',
          top: 0, left: 0, right: 0, bottom: 0,
          background: 'rgba(3, 7, 18, 0.95)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 100,
          animation: 'slideIn 0.3s ease-out'
        }}>
          <div className="glass-panel glass-panel-glow" style={{
            maxWidth: '500px',
            width: '90%',
            textAlign: 'center',
            padding: '40px',
            borderWidth: '2px'
          }}>
            {(() => {
              const winner = sessionStatus.winner;
              const humanId = sessionStatus.human_player_id;
              
              let title = "🤝 MATCH DRAW";
              let color = 'var(--color-warning)';
              let subtitle = "An equal battle of strategies!";
              
              if (winner !== null && winner !== -1) {
                if (winner === humanId) {
                  title = "🏆 VICTORY!";
                  color = 'var(--color-success)';
                  subtitle = "You successfully defeated the evolved strategy!";
                } else {
                  title = "💀 DEFEAT";
                  color = 'var(--color-danger)';
                  subtitle = "The evolved strategy outsmarted your moves!";
                }
              }

              return (
                <>
                  <h1 style={{ color, fontSize: '3rem', marginBottom: '12px', fontWeight: '800' }}>
                    {title}
                  </h1>
                  <p style={{ color: '#F3F4F6', fontSize: '1.1rem', marginBottom: '24px' }}>
                    {subtitle}
                  </p>
                  
                  <div className="glass-panel" style={{ background: 'rgba(255,255,255,0.03)', padding: '16px', marginBottom: '30px' }}>
                    <div style={{ fontSize: '0.85rem', color: '#9CA3AF', marginBottom: '4px' }}>End Score / Reward</div>
                    <div style={{ fontSize: '2rem', fontWeight: 'bold', color }}>
                      {sessionStatus.reward > 0 ? `+${sessionStatus.reward}` : sessionStatus.reward}
                    </div>
                    <div style={{ fontSize: '0.8rem', color: '#6B7280', marginTop: '6px' }}>
                      Opponent: {sessionStatus.opponent_archetype}
                    </div>
                  </div>

                  <button className="btn-primary" style={{ padding: '14px 28px' }} onClick={handleExitGame}>
                    ⚔️ Play Another Battle
                  </button>
                </>
              );
            })()}
          </div>
        </div>
      )}

    </div>
  );
}

export default App;
