"""Evaluation functions for depth-limited search.

Each function takes (pos, player), where pos is a bitboard Position, and
returns a number: higher is better for `player`. Minimax and alpha-beta pick
one by name, e.g. AlphaBetaAgent(depth=4, evaluation="center").

The Evaluation experiment plays these against each other at equal depths:
    center  weak    pieces in the center column only
    window  medium  counts the 69 four-cell windows (weights from the notes)
    tuned   medium  window + Allis-style threat parity + a stacked-threat
                    bonus (version 2; see results/tuning_log.md)

Real wins and losses are scored by the search itself, not here.
"""

from __future__ import annotations

from .bitboard import (BOARD_MASK, CENTER_MASK, EVEN_ROWS_MASK, ODD_ROWS_MASK,
                       WINDOW_MASKS)
from .game import PLAYER1

# Window weights from the project notes. Tune these.
THREE_MINE = 5        # 3 mine + 1 empty
TWO_MINE = 2          # 2 mine + 2 empty
THREE_THEIRS = -4     # 3 theirs + 1 empty
CENTER_PIECE = 3      # each of my pieces in the center column

# Threat weights for the tuned evaluation
GOOD_THREAT = 8       # a threat on a row with the parity that favors its owner
OTHER_THREAT = 3
STACKED_THREAT = 50   # two threats on top of each other in one column


def center_count(pos, player) -> float:
    """Weak evaluation: my center-column pieces minus the opponent's."""
    me, opp = pos.bb[player], pos.bb[3 - player]
    return (me & CENTER_MASK).bit_count() - (opp & CENTER_MASK).bit_count()


def window_score(pos, player) -> float:
    """Medium evaluation: score every four-cell window that only one side uses."""
    me, opp = pos.bb[player], pos.bb[3 - player]
    score = CENTER_PIECE * (me & CENTER_MASK).bit_count()
    for w in WINDOW_MASKS:
        m = (me & w).bit_count()
        o = (opp & w).bit_count()
        if o == 0:
            if m == 3:
                score += THREE_MINE
            elif m == 2:
                score += TWO_MINE
        elif m == 0 and o == 3:
            score += THREE_THEIRS
    return score


def _good_rows(player: int) -> int:
    """Allis: the first player wants threats on odd rows (1, 3, 5 counted from
    the bottom), the second player on even rows (2, 4, 6)."""
    return ODD_ROWS_MASK if player == PLAYER1 else EVEN_ROWS_MASK


def _tuned(pos, player, stacked_bonus: float) -> float:
    """Window score plus threats: an empty cell that would complete four.

    Threats are counted once per cell (not per window) and weighted by
    whether their row parity favors their owner, following Allis (1988).
    Version 2 adds a bonus for stacked threats (two threats on top of each
    other in one column), from our lost-game study. See results/tuning_log.md.
    """
    me, opp = pos.bb[player], pos.bb[3 - player]
    empty = BOARD_MASK & ~(me | opp)
    score = CENTER_PIECE * (me & CENTER_MASK).bit_count()
    my_threats = opp_threats = 0
    for w in WINDOW_MASKS:
        m = (me & w).bit_count()
        o = (opp & w).bit_count()
        if o == 0:
            if m == 3:
                score += THREE_MINE
                my_threats |= w & empty
            elif m == 2:
                score += TWO_MINE
        elif m == 0 and o == 3:
            score += THREE_THEIRS
            opp_threats |= w & empty
    mine_good, theirs_good = _good_rows(player), _good_rows(3 - player)
    score += GOOD_THREAT * (my_threats & mine_good).bit_count()
    score += OTHER_THREAT * (my_threats & ~mine_good).bit_count()
    score -= GOOD_THREAT * (opp_threats & theirs_good).bit_count()
    score -= OTHER_THREAT * (opp_threats & ~theirs_good).bit_count()
    my_stacked = my_threats & (my_threats << 1)
    opp_stacked = opp_threats & (opp_threats << 1)
    score += stacked_bonus * my_stacked.bit_count()
    score -= stacked_bonus * opp_stacked.bit_count()
    return score


def tuned(pos, player) -> float:
    """Version 2, the one used everywhere else: stacked-threat bonus of 50."""
    return _tuned(pos, player, STACKED_THREAT)


def tuned_v1(pos, player) -> float:
    """Version 1: threat parity only. Kept so the tuning table can be rerun."""
    return _tuned(pos, player, 0)


def tuned_b20(pos, player) -> float:
    """The other bonus we tried."""
    return _tuned(pos, player, 20)


EVALUATIONS = {
    "center": center_count,
    "window": window_score,
    "tuned": tuned,
    "tuned_v1": tuned_v1,
    "tuned_b20": tuned_b20,
}
