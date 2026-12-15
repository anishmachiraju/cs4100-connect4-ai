"""Alpha-beta against MCTS at equal time per move.

The Simulations grid uses round numbers of simulations, so its pairs are only
roughly equal in time. Here each depth gets the number of simulations that
takes the same time per move, read off results/timing.csv. Also plays greedy
against random rollouts at those same times.

    python3 -m connect4.experiments.equal_time            # openings 51-150, 200 games per match
    python3 -m connect4.experiments.equal_time --plan     # only print the matches
    python3 -m connect4.experiments.equal_time --check    # time both sides on positions from these games

Writes results/equal_time.csv, results/equal_time_games.csv and, with --check,
results/equal_time_check.csv. timing.csv uses positions from other games, so
--check shows how equal the times were in the positions that came up here. Run
it with nothing else running.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from math import exp, log
from statistics import mean

from ..agents import make_agent
from ..game import board_from_moves, current_player
from ..tournament import load_openings, run_matchups
from .common import RESULTS_DIR, default_workers, print_table, write_csv
from .timing import load_times

DEPTHS = [4, 6, 8, 10]
SIMS = [100, 300, 1000, 3000, 10000]


def simulations_for(seconds: float, rollout: str, times: dict[str, float]) -> int:
    """Simulations that take this long, on the line through the two nearest
    measured points (log scale), rounded to two digits."""
    pts = [(log(times[f"mcts:simulations={n},rollout={rollout}"]), log(n)) for n in SIMS]
    i = next((k for k in range(len(pts) - 2) if log(seconds) < pts[k + 1][0]), len(pts) - 2)
    (x0, y0), (x1, y1) = pts[i], pts[i + 1]
    n = exp(y0 + (log(seconds) - x0) * (y1 - y0) / (x1 - x0))
    return int(float(f"{n:.1e}"))


def check_times(n: int = 100) -> list[dict]:
    """CPU time of each side on n of its own turns, taken at random from the games."""
    with open(RESULTS_DIR / "equal_time_games.csv") as f:
        games = list(csv.DictReader(f))
    rows = []
    for pair in dict.fromkeys((g["a"], g["b"]) for g in games):
        row = {"a": pair[0], "b": pair[1], "positions": n}
        for side in ("a", "b"):
            agent, turns = make_agent(row[side]), []
            for g in games:
                if (g["a"], g["b"]) != pair:
                    continue
                player = 1 if (g["a_is_p1"] == "1") == (side == "a") else 2
                prefixes = (g["opening_moves"] + g["moves"][:k] for k in range(len(g["moves"])))
                turns += [m for m in prefixes if len(m) % 2 == player - 1]
            times = []
            for moves in random.Random(0).sample(turns, n):
                board = board_from_moves(moves)
                t = time.process_time()
                agent.get_move(board, current_player(board))
                times.append(time.process_time() - t)
            row[f"{side}_seconds"] = round(mean(times), 6)
        row["b_over_a"] = round(row["b_seconds"] / row["a_seconds"], 2)
        rows.append(row)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Equal-time matches")
    p.add_argument("--openings", type=int, default=100)
    p.add_argument("--start", type=int, default=50)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--plan", action="store_true", help="print the matches and stop")
    p.add_argument("--check", action="store_true", help="time both sides on positions from the saved games")
    a = p.parse_args(argv)
    if a.check:
        rows = check_times()
        write_csv(RESULTS_DIR / "equal_time_check.csv", rows)
        print_table(rows, ["a", "b", "a_seconds", "b_seconds", "b_over_a"])
        return 0

    times = load_times()
    pairs = []
    for d in DEPTHS:
        ab = f"alphabeta:depth={d},evaluation=window"
        rand, greedy = (f"mcts:simulations={simulations_for(times[ab], r, times)},rollout={r}"
                        for r in ("random", "greedy"))
        pairs += [(rand, ab), (greedy, ab), (greedy, rand)]
    if a.plan:
        for x, y in pairs:
            print(x, "vs", y)
        return 0
    results = run_matchups(pairs, load_openings(a.openings, a.start), a.workers)
    write_csv(RESULTS_DIR / "equal_time_games.csv", [row for r in results for row in r.rows])
    rows = [r.summary() for r in results]
    write_csv(RESULTS_DIR / "equal_time.csv", rows)
    print_table(rows, ["a", "b", "games", "a_score", "ci_low", "ci_high"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
