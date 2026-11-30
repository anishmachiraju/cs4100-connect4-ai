"""Alpha-beta must match minimax, and the evaluations must behave sensibly."""

import pytest

from connect4.agents import AlphaBetaAgent, MCTSAgent, MinimaxAgent
from connect4.bitboard import Position
from connect4.evaluation import EVALUATIONS
from connect4.game import board_from_moves, current_player

POSITIONS = ["", "3", "33", "3342", "334455", "2233", "0123456", "33221144", "3424105566"]


@pytest.mark.parametrize("moves", POSITIONS)
@pytest.mark.parametrize("depth", [1, 2, 3, 4])
@pytest.mark.parametrize("evaluation", ["center", "window", "tuned"])
def test_alphabeta_matches_minimax(moves, depth, evaluation):
    board = board_from_moves(moves)
    player = current_player(board)
    for ordered in (True, False):
        mm = MinimaxAgent(depth, evaluation, ordered)
        ab = AlphaBetaAgent(depth, evaluation, ordered)
        assert ab.select_move(board, player) == mm.select_move(board, player)
        assert ab.last_value == mm.last_value
        assert ab.last_nodes <= mm.last_nodes


def test_ordering_prunes_more_than_left_to_right():
    board, total = board_from_moves(""), {True: 0, False: 0}
    for ordered in (True, False):
        for moves in POSITIONS:
            board = board_from_moves(moves)
            agent = AlphaBetaAgent(5, "window", ordered)
            agent.select_move(board, current_player(board))
            total[ordered] += agent.last_nodes
    assert total[True] < total[False]


@pytest.mark.parametrize("name", list(EVALUATIONS))
def test_evaluations_are_zero_on_empty_board_and_like_own_threes(name):
    f = EVALUATIONS[name]
    assert f(Position(), 1) == 0
    pos = Position.from_moves("0516")          # X on 0,1 bottom; O on 5,6
    pos.play(2)                                # X: three in a row, open at 3
    assert f(pos, 1) >= f(pos, 2)


def test_search_prefers_faster_win():
    # X can win at once in column 3 (bottom row 0,1,2 + 3)
    board = board_from_moves("051526")
    agent = AlphaBetaAgent(4)
    assert agent.select_move(board, 1) == 3
    assert agent.last_value == 1_000_000 - 1


def test_mcts_is_reproducible_with_seed():
    board = board_from_moves("33")
    a = MCTSAgent(300, seed=7).select_move(board, 1)
    b = MCTSAgent(300, seed=7).select_move(board, 1)
    assert a == b
