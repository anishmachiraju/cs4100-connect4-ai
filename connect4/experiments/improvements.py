"""The two improvement rounds, as head-to-head matches.

Round 1, stacked-threat bonus: tuned version 1 (bonus 0), bonus 20 and
version 2 (bonus 50) against window at depths 4 and 6.
Round 2, greedy rollouts: MCTS 1,000 with greedy rollouts against random
rollouts (same simulations, and 4,000 for about the same time per move) and
against alpha-beta depths 4 and 6, with random-rollout MCTS 1,000 as baseline.

Every match is played on openings 1-50 (tuning) and 51-150 (confirmation).

    python3 -m connect4.experiments.improvements

Writes results/improvements_games.csv and results/improvements.csv.
"""

from __future__ import annotations

import argparse

from ..tournament import load_openings, run_matchups
from .common import RESULTS_DIR, default_workers, print_table, write_csv

GREEDY = "mcts:simulations=1000,rollout=greedy"
RANDOM = "mcts:simulations=1000"
ROUND_1 = [(f"alphabeta:depth={d},evaluation={e}", f"alphabeta:depth={d},evaluation=window")
           for e in ("tuned_v1", "tuned_b20", "tuned") for d in (4, 6)]
ROUND_2 = [(GREEDY, RANDOM), (GREEDY, "mcts:simulations=4000"),
           (GREEDY, "alphabeta:depth=4"), (GREEDY, "alphabeta:depth=6"),
           (RANDOM, "alphabeta:depth=4"), (RANDOM, "alphabeta:depth=6")]
OPENING_SETS = [("1-50", 50, 0), ("51-150", 100, 50)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Improvement rounds")
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)
    games, summary = [], []
    for label, n, start in OPENING_SETS:
        for r in run_matchups(ROUND_1 + ROUND_2, load_openings(n, start), a.workers):
            summary.append({"openings": label, **r.summary()})
            games += [{"openings": label, **row} for row in r.rows]
    write_csv(RESULTS_DIR / "improvements_games.csv", games)
    write_csv(RESULTS_DIR / "improvements.csv", summary)
    print_table(summary, ["openings", "a", "b", "games", "a_score", "ci_low", "ci_high", "a_time", "b_time"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
