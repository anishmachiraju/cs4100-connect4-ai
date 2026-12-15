"""Baseline: win now, otherwise block now, otherwise play randomly.

TODO:
    1. For each valid column, try the move. If it wins, play it.
    2. For each valid column, try the OPPONENT's move there. If it would win
       for them, play that column to block it.
    3. Otherwise pick a random valid column.
"""

from __future__ import annotations

import random

from ..game import check_win, make_move, other, valid_moves  # noqa: F401
from .base import Agent


class GreedyAgent(Agent):
    name = "greedy"

    def __init__(self, seed: int | None = None) -> None:
        super().__init__()
        self.rng = random.Random(seed)

    def get_move(self, board, player) -> int:
        moves = valid_moves(board)
        opponent = other(player)

        for col in moves:
            self.nodes += 1
            new_board = make_move(board, col, player)
            if check_win(new_board, player):
                return col

        for col in moves:
            self.nodes += 1
            new_board = make_move(board, col, opponent)
            if check_win(new_board, opponent):
                return col

        return self.rng.choice(moves)
