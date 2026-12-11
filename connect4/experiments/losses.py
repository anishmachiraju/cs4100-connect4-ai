"""Lost-game analysis: replay saved games and find why the loser lost.

For every lost game we walk through the loser's moves (after the opening) and
stop at the first of these:

  Mistakes (the loser could have done better right there)
    missed win       it had a win in one and did not play it
    missed block     the opponent threatened one win and the loser did not block
    moved under      it played a move that let the opponent win next move,
                     although it had a safe move
  Horizon losses (the game was already lost when the threat showed up)
    double threat    the opponent could already win in two places
    stacked threat   the opponent's only threat had a second threat right
                     above it, so blocking the first lets the opponent win
    no safe move     every legal move lets the opponent win next move

It also counts stacked threats (two threats on top of each other in one
column, as in the tuned evaluation) in every position of the tuned vs window
games, to see how often the stacked-threat bonus can matter.

    python3 -m connect4.experiments.losses

Writes results/losses.csv (one row per lost game), results/losses_summary.csv
and results/stacked_threats.csv.
"""

from __future__ import annotations

import csv
from collections import Counter

from ..bitboard import BOARD_MASK, WINDOW_MASKS, Position
from .common import RESULTS_DIR, print_table, write_csv

MISTAKES = ["missed win", "missed block", "moved under"]
HORIZON = ["double threat", "stacked threat", "no safe move"]

# (group name, games file, agents whose games against each other are used)
GROUPS = [
    ("round-robin", "round_robin_games",
     ["alphabeta:depth=4", "alphabeta:depth=6", "mcts:simulations=1000"]),
    ("random-rollout MCTS 1,000 vs alpha-beta", "simulations_games",
     ["mcts:simulations=1000", "alphabeta:depth=4", "alphabeta:depth=6"]),
    ("greedy-rollout MCTS 1,000 vs alpha-beta", "simulations_greedy_games",
     ["mcts:simulations=1000,rollout=greedy", "alphabeta:depth=4", "alphabeta:depth=6"]),
    ("window vs center, depth 6", "evaluation_games",
     ["alphabeta:depth=6,evaluation=window", "alphabeta:depth=6,evaluation=center"]),
    ("tuned vs window, depth 6", "evaluation_games",
     ["alphabeta:depth=6,evaluation=tuned", "alphabeta:depth=6,evaluation=window"]),
]


def read_games(name: str) -> list[dict]:
    with open(RESULTS_DIR / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def opp_wins_after(pos: Position, col: int) -> bool:
    """After the side to move plays `col`, can the opponent win at once?"""
    me = pos.player
    pos.play(col)
    bad = any(pos.wins_with(c, 3 - me) for c in pos.legal_moves())
    pos.undo(col)
    return bad


def classify(moves: str, start: int, loser: int) -> tuple[str, int]:
    """First mistake or horizon loss of `loser` (1 or 2), and the ply it happened."""
    pos = Position.from_moves(moves[:start])
    for ply in range(start, len(moves)):
        col = int(moves[ply])
        if pos.player == loser:
            me, opp = loser, 3 - loser
            legal = pos.legal_moves()
            my_wins = [c for c in legal if pos.wins_with(c, me)]
            if my_wins and col not in my_wins:
                return "missed win", ply
            opp_wins = [c for c in legal if pos.wins_with(c, opp)]
            if len(opp_wins) >= 2:
                return "double threat", ply
            if len(opp_wins) == 1:
                block = opp_wins[0]
                pos.play(block)
                stacked = pos.wins_with(block, opp)
                pos.undo(block)
                if stacked:
                    return "stacked threat", ply
                if col != block:
                    return "missed block", ply
            else:
                safe = [c for c in legal if not opp_wins_after(pos, c)]
                if not safe:
                    return "no safe move", ply
                if col not in safe:
                    return "moved under", ply
        pos.play(col)
    return "other", len(moves)


def lost_games(group: str, games: str, agents: list[str]) -> list[dict]:
    out = []
    for g in read_games(games):
        if g["a"] not in agents or g["b"] not in agents or g["winner"] not in ("1", "2"):
            continue
        winner = int(g["winner"])
        a_is_p1 = g["a_is_p1"] == "1"
        loser_spec = g["a"] if (winner == 2) == a_is_p1 else g["b"]
        winner_spec = g["b"] if loser_spec == g["a"] else g["a"]
        moves = g["opening_moves"] + g["moves"]
        category, ply = classify(moves, len(g["opening_moves"]), 3 - winner)
        out.append({"group": group, "loser": loser_spec, "winner": winner_spec, "opening": g["opening"],
                    "a_is_p1": g["a_is_p1"], "category": category,
                    "kind": "mistake" if category in MISTAKES else "horizon" if category in HORIZON else "other",
                    "ply": ply, "plies_left": len(moves) - ply, "moves": moves})
    return out


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["group"], r["loser"]) for r in rows}, key=lambda k: [g[0] for g in GROUPS].index(k[0]))
    for group, loser in keys:
        mine = [r for r in rows if r["group"] == group and r["loser"] == loser]
        counts = Counter(r["category"] for r in mine)
        row = {"group": group, "loser": loser, "losses": len(mine)}
        row.update({c: counts.get(c, 0) for c in MISTAKES + HORIZON + ["other"]})
        out.append(row)
    return out


def threat_cells(me: int, opp: int) -> int:
    """Empty cells that would complete four for the owner of `me`."""
    empty = BOARD_MASK & ~(me | opp)
    cells = 0
    for w in WINDOW_MASKS:
        if (opp & w) == 0 and (me & w).bit_count() == 3:
            cells |= w & empty
    return cells


def stacked_counts() -> list[dict]:
    """How often does either side have a stacked threat in the tuned vs window games?"""
    out = []
    games = [g for g in read_games("evaluation_games")
             if "evaluation=tuned" in g["a"] and "evaluation=window" in g["b"]]
    for depth in sorted({g["a"].split("depth=")[1].split(",")[0] for g in games}, key=int):
        positions = with_stacked = games_with = 0
        mine = [g for g in games if g["a"].split("depth=")[1].split(",")[0] == depth]
        for g in mine:
            pos = Position()
            seen = False
            for col in g["opening_moves"] + g["moves"]:
                pos.play(int(col))
                positions += 1
                for p in (1, 2):
                    t = threat_cells(pos.bb[p], pos.bb[3 - p])
                    if t & (t << 1):
                        with_stacked += 1
                        seen = True
                        break
            games_with += seen
        out.append({"games": f"tuned vs window, depth {depth}", "n_games": len(mine),
                    "games_with_stacked": games_with, "positions": positions,
                    "positions_with_stacked": with_stacked,
                    "share_of_positions": round(with_stacked / positions, 4)})
    return out


def main(argv=None) -> int:
    rows = [r for group, games, agents in GROUPS for r in lost_games(group, games, agents)]
    write_csv(RESULTS_DIR / "losses.csv", rows)
    summary = summarize(rows)
    write_csv(RESULTS_DIR / "losses_summary.csv", summary)
    print_table(summary, ["group", "loser", "losses"] + MISTAKES + HORIZON + ["other"])
    print()
    stacked = stacked_counts()
    write_csv(RESULTS_DIR / "stacked_threats.csv", stacked)
    print_table(stacked, list(stacked[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
