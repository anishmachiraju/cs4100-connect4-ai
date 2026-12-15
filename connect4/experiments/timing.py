"""Time per move of every agent, measured on its own.

Times recorded during the experiments include contention, because nine games
run at once. Here one process times every agent on the same positions, taken
at random from the window vs center games at depth 6 on openings 51-150. Each
position is timed three times (agents interleaved) and the fastest CPU time is
kept. The mean over positions is comparable to the mean time per move of a
whole game.

    python3 -m connect4.experiments.timing
    python3 -m connect4.experiments.timing --agents alphabeta:depth=10,evaluation=window   # add or update one

Writes results/timing.csv. The Budget figure and the equal-time matches read
their times from there. Run it with nothing else running.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from statistics import mean

from ..agents import make_agent
from ..game import board_from_moves, current_player
from .common import RESULTS_DIR, print_table, write_csv

AGENTS = ([f"alphabeta:depth={d},evaluation=window" for d in range(2, 9)]
          + [f"alphabeta:depth={d},evaluation=center" for d in range(2, 9)]
          + [f"alphabeta:depth={d},evaluation=tuned" for d in (2, 4, 6, 8)]
          + [f"mcts:simulations={n},rollout=random" for n in (100, 300, 1000, 1200, 3000, 4000, 10000, 12000, 40000)]
          + [f"mcts:simulations={n},rollout=greedy" for n in (100, 300, 1000, 3000, 10000)])


def sample_positions(n: int) -> list[str]:
    with open(RESULTS_DIR / "evaluation_confirm_games.csv") as f:
        games = [r for r in csv.DictReader(f)
                 if r["a"] == "alphabeta:depth=6,evaluation=window" and "center" in r["b"]]
    prefixes = [g["opening_moves"] + g["moves"][:k] for g in games for k in range(len(g["moves"]))]
    return random.Random(0).sample(prefixes, n)


def load_times() -> dict[str, float]:
    with open(RESULTS_DIR / "timing.csv") as f:
        return {r["agent"]: float(r["seconds_per_move"]) for r in csv.DictReader(f)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Time per move")
    p.add_argument("--agents", nargs="+", help="time only these and update timing.csv")
    p.add_argument("--positions", type=int, default=150)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args(argv)
    boards = [board_from_moves(m) for m in sample_positions(a.positions)]
    agents = {spec: make_agent(spec) for spec in a.agents or AGENTS}
    best = {spec: [float("inf")] * len(boards) for spec in agents}
    for _ in range(a.repeats):
        for i, board in enumerate(boards):
            player = current_player(board)
            for spec, agent in agents.items():
                if hasattr(agent, "rng"):
                    agent.rng.seed(i)
                t = time.process_time()
                agent.get_move(board, player)
                best[spec][i] = min(best[spec][i], time.process_time() - t)
    rows = [{"agent": s, "positions": len(boards), "seconds_per_move": f"{mean(b):.6f}"} for s, b in best.items()]
    old = []
    if a.agents:
        with open(RESULTS_DIR / "timing.csv") as f:
            old = [r for r in csv.DictReader(f) if r["agent"] not in agents]
    write_csv(RESULTS_DIR / "timing.csv", old + rows)
    print_table(rows, ["agent", "seconds_per_move"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
