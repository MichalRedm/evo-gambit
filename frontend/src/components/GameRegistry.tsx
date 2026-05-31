/* eslint-disable @typescript-eslint/no-explicit-any */
import React from 'react';
import TicTacToeBoard from './boards/TicTacToeBoard';
import RPSBoard from './boards/RPSBoard';
import CheaterBoard from './boards/CheaterBoard';

export interface BoardProps {
  observation: any;
  legalActions: any[];
  isHumanTurn: boolean;
  onApplyAction: (action: any) => void;
  gameKey: string;
}

export const GameRegistry: Record<string, React.FC<BoardProps>> = {
  tictactoe: TicTacToeBoard,
  rps: RPSBoard,
  cheater: CheaterBoard,
};
