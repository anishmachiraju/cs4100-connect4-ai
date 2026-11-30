"""Fast board for the search agents (bitboards).

game.py keeps the readable NumPy board that the rest of the project uses.
Search agents convert it once per move into a Position, which stores each
player's pieces as one Python int, so making a move, undoing it and testing
for a win are a handful of integer operations instead of array work.

Bit layout (column-major, one spare "sentinel" bit on top of each column):

    col:   0  1  2  3  4  5  6
    row5   5 12 19 26 33 40 47      <- top
    ...
    row0   0  7 14 21 28 35 42      <- bottom
    (bits 6, 13, 20, ... are sentinels and always stay 0)

So bit = col * 7 + row, with row 0 at the bottom. The sentinel row stops a
line from wrapping from the top of one column into the next column.
tests/test_bitboard.py checks this file against game.py on random games.
"""

from __future__ import annotations

import numpy as np

from .game import COLS, PLAYER1, PLAYER2, ROWS, WINDOWS

H1 = ROWS + 1                 # bits per column, including the sentinel


def bit(col: int, row: int) -> int:
    """Bit for (col, row) where row 0 is the bottom."""
    return 1 << (col * H1 + row)


def cell_bit(r: int, c: int) -> int:
    """Bit for a NumPy (row, col) cell, where row 0 is the TOP."""
    return bit(c, ROWS - 1 - r)


BOARD_MASK = sum(bit(c, r) for c in range(COLS) for r in range(ROWS))
CENTER_MASK = sum(bit(COLS // 2, r) for r in range(ROWS))
# The 69 four-cell lines, as bitmasks (same lines as game.WINDOWS)
WINDOW_MASKS = [sum(cell_bit(r, c) for r, c in w) for w in WINDOWS]
# Rows counted from the bottom starting at 1: odd rows are 1, 3, 5
ODD_ROWS_MASK = sum(bit(c, r) for c in range(COLS) for r in range(0, ROWS, 2))
EVEN_ROWS_MASK = BOARD_MASK & ~ODD_ROWS_MASK


def is_win(b: int) -> bool:
    """True if the pieces in `b` contain four in a row."""
    for shift in (1, H1, H1 - 1, H1 + 1):   # vertical, horizontal, two diagonals
        m = b & (b >> shift)
        if m & (m >> (2 * shift)):
            return True
    return False


class Position:
    """A Connect 4 position with fast play/undo. bb[1] and bb[2] are each
    player's pieces; `player` is whose turn it is."""

    __slots__ = ("bb", "heights", "moves", "player")

    def __init__(self) -> None:
        self.bb = [0, 0, 0]           # index 0 unused so bb[player] works
        self.heights = [0] * COLS     # pieces already in each column
        self.moves = 0
        self.player = PLAYER1

    # ------------------------------------------------------------ building

    @classmethod
    def from_board(cls, board: np.ndarray) -> "Position":
        pos = cls()
        for c in range(COLS):
            for r in range(ROWS - 1, -1, -1):       # bottom to top
                v = int(board[r, c])
                if v == 0:
                    break
                pos.bb[v] |= bit(c, pos.heights[c])
                pos.heights[c] += 1
                pos.moves += 1
        ones = pos.bb[PLAYER1].bit_count()
        pos.player = PLAYER1 if ones == pos.bb[PLAYER2].bit_count() else PLAYER2
        return pos

    @classmethod
    def from_moves(cls, moves) -> "Position":
        """From a move string like "3342" or a list of 0-indexed columns."""
        pos = cls()
        for col in moves:
            pos.play(int(col))
        return pos

    def copy(self) -> "Position":
        p = Position.__new__(Position)
        p.bb = self.bb[:]
        p.heights = self.heights[:]
        p.moves = self.moves
        p.player = self.player
        return p

    def to_board(self) -> np.ndarray:
        board = np.zeros((ROWS, COLS), dtype=np.int8)
        for player in (PLAYER1, PLAYER2):
            for c in range(COLS):
                for r in range(ROWS):
                    if self.bb[player] & bit(c, r):
                        board[ROWS - 1 - r, c] = player
        return board

    # ------------------------------------------------------------ moves

    def can_play(self, col: int) -> bool:
        return self.heights[col] < ROWS

    def legal_moves(self) -> list[int]:
        return [c for c in range(COLS) if self.heights[c] < ROWS]

    def play(self, col: int) -> None:
        self.bb[self.player] |= bit(col, self.heights[col])
        self.heights[col] += 1
        self.moves += 1
        self.player = 3 - self.player

    def undo(self, col: int) -> None:
        self.player = 3 - self.player
        self.moves -= 1
        self.heights[col] -= 1
        self.bb[self.player] ^= bit(col, self.heights[col])

    # ------------------------------------------------------------ tests

    def last_mover_won(self) -> bool:
        """Did the player who just moved make four in a row?"""
        return is_win(self.bb[3 - self.player])

    def wins_with(self, col: int, who: int) -> bool:
        """Would `who` win by dropping a piece in `col` right now?"""
        return self.can_play(col) and is_win(self.bb[who] | bit(col, self.heights[col]))

    def is_full(self) -> bool:
        return self.moves == ROWS * COLS
