"""The bitboard must agree with the readable NumPy engine in game.py."""

import random

import numpy as np

from connect4.bitboard import WINDOW_MASKS, Position
from connect4.game import (board_from_moves, check_win, current_player, make_move,
                           new_board, other, valid_moves, winner)


def test_69_window_masks_have_four_bits():
    assert len(WINDOW_MASKS) == 69
    assert all(m.bit_count() == 4 for m in WINDOW_MASKS)


def test_random_games_match_numpy_engine():
    rng = random.Random(0)
    for _ in range(300):
        board, pos, player = new_board(), Position(), 1
        while winner(board) is None:
            col = rng.choice(valid_moves(board))
            assert pos.wins_with(col, player) == check_win(make_move(board, col, player), player)
            board = make_move(board, col, player)
            pos.play(col)
            assert np.array_equal(pos.to_board(), board)
            assert pos.last_mover_won() == check_win(board, player)
            assert pos.legal_moves() == valid_moves(board)
            player = other(player)
        assert Position.from_board(board).bb == pos.bb


def test_undo_restores_position():
    pos = Position.from_moves("3344221")
    before = (pos.bb[:], pos.heights[:], pos.moves, pos.player)
    pos.play(5)
    pos.undo(5)
    assert (pos.bb, pos.heights, pos.moves, pos.player) == before


def test_from_board_sets_player_to_move():
    b = board_from_moves("334")
    assert Position.from_board(b).player == current_player(b) == 2
