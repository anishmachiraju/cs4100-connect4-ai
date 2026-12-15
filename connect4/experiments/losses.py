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

It also looks at stacked threats (two threats on top of each other in one
column, as in the tuned evaluation). A stacked threat is "near" if its lower
cell can be played within two moves (the cell is open now, or one piece below
it is missing) and "far" otherwise. For the tuned vs window games it counts how
often each kind is on the board and how often the side that gets one first
goes on to win. For the round-robin losses it measures how long before the end
the deciding stacked threat appeared.

    python3 -m connect4.experiments.losses

Writes results/losses.csv (one row per lost game), results/losses_summary.csv,
results/stacked_threats.csv and results/stacked_lead.csv.
"""

from __future__ import annotations

import csv
from collections import Counter
from statistics import median

from ..bitboard import BOARD_MASK, COLS, WINDOW_MASKS, Position, bit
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
        rows = list(csv.DictReader(f))
    for r in rows:                       # random rollouts are the default
        r["a"] = r["a"].replace(",rollout=random", "")
        r["b"] = r["b"].replace(",rollout=random", "")
    return rows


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
    keys = sorted({(r["group"], r["loser"]) for r in rows}, key=lambda k: ([g[0] for g in GROUPS].index(k[0]), k[1]))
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


def stacked_threats(pos: Position, player: int) -> list[tuple[int, bool]]:
    """(column, near?) for every stacked threat of `player`."""
    t = threat_cells(pos.bb[player], pos.bb[3 - player])
    out = []
    for c in range(COLS):
        for r in range(pos.heights[c], 5):
            if t & bit(c, r) and t & bit(c, r + 1):
                out.append((c, r - pos.heights[c] <= 1))
    return out


def stacked_counts() -> list[dict]:
    """How often are near and far stacked threats on the board, and who wins?"""
    games = [g for g in read_games("evaluation_games")
             if "evaluation=tuned" in g["a"] and "evaluation=window" in g["b"]]
    out = []
    for depth in sorted({g["a"].split("depth=")[1].split(",")[0] for g in games}, key=int):
        mine = [g for g in games if g["a"].split("depth=")[1].split(",")[0] == depth]
        positions = Counter()
        n_positions = 0
        in_game = Counter()
        owner_score = {"near": [], "far": []}
        for g in mine:
            pos = Position()
            first = {}
            for col in g["opening_moves"] + g["moves"]:
                pos.play(int(col))
                n_positions += 1
                found = {p: stacked_threats(pos, p) for p in (1, 2)}
                for kind, want in (("near", True), ("far", False)):
                    owners = [p for p in (1, 2) if any(near == want for _, near in found[p])]
                    positions[kind] += bool(owners)
                    if len(owners) == 1:
                        first.setdefault(kind, owners[0])
                positions["any"] += bool(found[1] or found[2])
                if found[1] or found[2]:
                    first.setdefault("any", 0)
            for kind, owner in first.items():
                in_game[kind] += 1
                if owner:
                    w = int(g["winner"])
                    owner_score[kind].append(0.5 if w == 0 else float(w == owner))
        row = {"depth": depth, "games": len(mine), "positions": n_positions}
        for kind in ("any", "near", "far"):
            row[f"{kind}_positions"] = round(positions[kind] / n_positions, 4)
            row[f"{kind}_games"] = round(in_game[kind] / len(mine), 3)
        for kind in ("near", "far"):
            row[f"{kind}_owner_score"] = round(sum(owner_score[kind]) / len(owner_score[kind]), 3)
        out.append(row)
    return out


def stacked_lead(rows: list[dict]) -> list[dict]:
    """For losses that started with a stacked threat: how many plies before the
    loser had to answer it did that stacked threat appear?"""
    out = []
    for r in rows:
        if r["group"] != "round-robin" or r["category"] != "stacked threat":
            continue
        pos = Position.from_moves(r["moves"][:r["ply"]])
        winner = 3 - pos.player
        col = next(c for c in pos.legal_moves() if pos.wins_with(c, winner))
        row_ = pos.heights[col]
        pair = bit(col, row_) | bit(col, row_ + 1)
        since = r["ply"]
        while since > 0:
            q = Position.from_moves(r["moves"][:since - 1])
            if threat_cells(q.bb[winner], q.bb[3 - winner]) & pair != pair:
                break
            since -= 1
        out.append({"loser": r["loser"], "winner": r["winner"], "opening": r["opening"], "ply": r["ply"],
                    "appeared": since, "lead": r["ply"] - since})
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
    lead = stacked_lead(rows)
    write_csv(RESULTS_DIR / "stacked_lead.csv", lead)
    print()
    for loser in [None] + sorted({r["loser"] for r in lead}):
        x = [r["lead"] for r in lead if loser in (None, r["loser"])]
        print(f"deciding stacked threat, {loser or 'all losers'}: {len(x)} games, median lead {median(x)} plies, "
              f"{sum(v <= 2 for v in x) / len(x):.0%} within 2, {sum(v <= 6 for v in x) / len(x):.0%} within 6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
