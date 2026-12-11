"""Minimax with alpha-beta pruning.

Same answer as minimax, fewer nodes.
    alpha = best score MAX can already guarantee
    beta  = best score MIN can already guarantee
    if alpha >= beta: stop exploring this node's remaining children

Center-first ordering ([3, 2, 4, 1, 5, 0, 6]) finds good moves early, so
more branches get pruned. The Pruning experiment compares ordered=True and
ordered=False. Everything else (move order, win scoring, evaluation) is
inherited from MinimaxAgent so the two differ only in the pruning.
"""

from __future__ import annotations

import math

from ..bitboard import Position
from .minimax import MinimaxAgent


class AlphaBetaAgent(MinimaxAgent):
    name = "alphabeta"

    def __init__(self, depth: int = 6, evaluation: str = "window", ordered: bool = True) -> None:
        super().__init__(depth, evaluation, ordered)

    def get_move(self, board, player) -> int:
        pos = Position.from_board(board)
        self.nodes += 1
        alpha, beta = -math.inf, math.inf
        best_col, best_val = None, -math.inf
        for col in self.move_order(pos):
            pos.play(col)
            value = self.alphabeta(pos, self.depth - 1, alpha, beta, False, player, 1)
            pos.undo(col)
            if value > best_val:
                best_col, best_val = col, value
            alpha = max(alpha, best_val)
        self.last_value = best_val
        return best_col

    def alphabeta(self, pos: Position, depth: int, alpha: float, beta: float,
                  maximizing: bool, root: int, ply: int) -> float:
        self.nodes += 1
        done = self.terminal_value(pos, root, ply)
        if done is not None:
            return done
        if depth == 0:
            return self.evaluate(pos, root)
        if maximizing:
            best = -math.inf
            for col in self.move_order(pos):
                pos.play(col)
                best = max(best, self.alphabeta(pos, depth - 1, alpha, beta, False, root, ply + 1))
                pos.undo(col)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break                      # MIN will never allow this line
            return best
        best = math.inf
        for col in self.move_order(pos):
            pos.play(col)
            best = min(best, self.alphabeta(pos, depth - 1, alpha, beta, True, root, ply + 1))
            pos.undo(col)
            beta = min(beta, best)
            if alpha >= beta:
                break                          # MAX already has something better
        return best
