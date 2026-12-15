"""Checks for the analysis scripts: loss categories, stacked threats, and the
split of window vs center games by disagreement."""

from connect4.bitboard import Position
from connect4.experiments import equal_time
from connect4.experiments.accuracy import keeps_result
from connect4.experiments.disagreements import split_game
from connect4.experiments.losses import classify, stacked_threats


def test_missed_block():
    # player 1 stacks column 0 three high; player 2 ignores it and loses
    assert classify("0102050", 0, 2) == ("missed block", 5)


def test_missed_win():
    # player 1 has three in column 0 and plays elsewhere, then loses
    assert classify("01010213141", 0, 1)[0] == "missed win"


def test_double_threat():
    # player 1 gets 2, 3, 4 on the bottom row with 1 and 5 both open
    moves = "2233" + "4" + "0" + "5"
    assert classify(moves, 0, 2) == ("double threat", 5)


def test_stacked_threat_near_and_far():
    # give player 1 cells that make threats at (3, r) and (3, r+1)
    def position(r, height):
        pos = Position()
        for row in (r, r + 1):
            for col in (0, 1, 2):
                pos.bb[1] |= 1 << (col * 7 + row)
        for row in range(height):
            pos.bb[2] |= 1 << (3 * 7 + row)
        pos.heights = [r + 2, r + 2, r + 2, height, 0, 0, 0]
        return pos
    assert stacked_threats(position(0, 0), 1) == [(3, True)]
    assert stacked_threats(position(1, 0), 1) == [(3, True)]
    assert stacked_threats(position(3, 0), 1) == [(3, False)]
    assert stacked_threats(position(3, 2), 1) == [(3, True)]
    assert stacked_threats(position(3, 2), 2) == []


def test_keeps_result():
    assert keeps_result(3, [3, 0, -2])
    assert not keeps_result(0, [3, 0, -2])
    assert keeps_result(0, [0, -1, -1000])
    assert not keeps_result(-1, [0, -1, -1000])


def test_split_is_exact():
    row = split_game((2, 0, "6363", True))      # asserts internally that the last score is the real one
    assert len(row["scores"].split()) == row["disagreements"] + 1


def test_simulations_for_matches_measured_points():
    times = {f"mcts:simulations={n},rollout=random": n * 1e-5 for n in equal_time.SIMS}
    for seconds, n in ((0.001, 100), (0.002, 200), (0.01, 1000), (0.5, 50000)):
        assert equal_time.simulations_for(seconds, "random", times) == n
