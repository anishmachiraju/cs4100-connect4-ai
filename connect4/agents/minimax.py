"""Depth-limited minimax.

Mainly the reference that alpha-beta has to match: on every test position
both return the same root value, and the same move when both use the same
move order (ties go to the first move tried).

    minimax(board, depth, maximizing):
        if terminal or depth == 0:
            return evaluate(board)
        if maximizing:
            return max(minimax(child, depth-1, False) for each move)
        else:
            return min(minimax(child, depth-1, True) for each move)

A real win is scored WIN_SCORE - ply (a loss is the negative), so the agent
prefers faster wins and slower losses. The evaluation is always taken from
the root player's point of view.
"""

from __future__ import annotations

import math

from ..bitboard import Position
from ..evaluation import EVALUATIONS
from ..game import CENTER_ORDER
from .base import Agent

WIN_SCORE = 1_000_000


class MinimaxAgent(Agent):
    name = "minimax"

    def __init__(self, depth: int = 4, evaluation: str = "window", ordered: bool = True) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = depth
        self.evaluation = evaluation
        self.evaluate = EVALUATIONS[evaluation]
        self.ordered = ordered        # center-first instead of left-to-right
        self.last_value = None        # root value of the last search
        self.name = f"{type(self).name}(d={depth},{evaluation}{'' if ordered else ',unordered'})"

    def move_order(self, pos: Position) -> list[int]:
        cols = CENTER_ORDER if self.ordered else range(7)
        return [c for c in cols if pos.can_play(c)]

    def terminal_value(self, pos: Position, root: int, ply: int):
        """Score for a finished game, or None if the game goes on."""
        if pos.last_mover_won():
            return WIN_SCORE - ply if 3 - pos.player == root else -(WIN_SCORE - ply)
        if pos.is_full():
            return 0
        return None

    def get_move(self, board, player) -> int:
        pos = Position.from_board(board)
        self.nodes += 1                                   # the root
        best_col, best_val = None, -math.inf
        for col in self.move_order(pos):
            pos.play(col)
            value = self.minimax(pos, self.depth - 1, False, player, 1)
            pos.undo(col)
            if value > best_val:
                best_col, best_val = col, value
        self.last_value = best_val
        return best_col

    def minimax(self, pos: Position, depth: int, maximizing: bool, root: int, ply: int) -> float:
        self.nodes += 1
        done = self.terminal_value(pos, root, ply)
        if done is not None:
            return done
        if depth == 0:
            return self.evaluate(pos, root)
        best = -math.inf if maximizing else math.inf
        for col in self.move_order(pos):
            pos.play(col)
            value = self.minimax(pos, depth - 1, not maximizing, root, ply + 1)
            pos.undo(col)
            best = max(best, value) if maximizing else min(best, value)
        return best
