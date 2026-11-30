"""Baseline: win now, otherwise block now, otherwise play randomly."""

from __future__ import annotations

import random

from ..bitboard import Position
from .base import Agent


class GreedyAgent(Agent):
    name = "greedy"

    def __init__(self, seed: int | None = None) -> None:
        super().__init__()
        self.rng = random.Random(seed)

    def get_move(self, board, player) -> int:
        pos = Position.from_board(board)
        moves = pos.legal_moves()
        self.nodes += 2 * len(moves)
        for col in moves:                        # 1. win now
            if pos.wins_with(col, player):
                return col
        for col in moves:                        # 2. block the opponent's win
            if pos.wins_with(col, 3 - player):
                return col
        return self.rng.choice(moves)            # 3. anything
