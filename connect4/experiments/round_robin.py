"""First tournament: every agent plays every other agent from the shared
openings, each opening twice with sides swapped.

    python3 -m connect4.experiments.round_robin                 # 50 openings = 100 games per pair
    python3 -m connect4.experiments.round_robin --openings 10   # quick low-budget run

Minimax is left out on purpose: it picks the same moves as alpha-beta at the
same depth, so it adds nothing to a tournament (the Pruning experiment covers it).
Writes results/round_robin_games.csv and results/round_robin.csv.
"""

from __future__ import annotations

import argparse
from itertools import combinations

from ..tournament import load_openings, run_matchups
from .common import RESULTS_DIR, default_workers, print_table, write_csv

AGENTS = ["random", "greedy", "alphabeta:depth=4", "alphabeta:depth=6", "mcts:simulations=1000"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Round-robin tournament")
    p.add_argument("--openings", type=int, default=50)
    p.add_argument("--agents", nargs="+", default=AGENTS)
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)

    pairs = list(combinations(a.agents, 2))
    results = run_matchups(pairs, load_openings(a.openings), a.workers)
    summary = [r.summary() for r in results]
    write_csv(RESULTS_DIR / "round_robin_games.csv", [row for r in results for row in r.rows])
    write_csv(RESULTS_DIR / "round_robin.csv", summary)

    print_table(summary, ["a", "b", "games", "a_wins", "draws", "a_losses", "a_score", "ci_low", "ci_high"])
    totals = {ag: 0.0 for ag in a.agents}
    for r in results:
        totals[r.a] += r.score
        totals[r.b] += 1 - r.score
    print("\nMean score against the field:")
    for ag, t in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"  {ag:28s} {t / (len(a.agents) - 1):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
