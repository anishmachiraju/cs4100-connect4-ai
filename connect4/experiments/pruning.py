"""Experiment 1, Pruning: nodes and time per move for minimax vs alpha-beta,
with and without center-first ordering. Also the correctness test: alpha-beta
must return the same root value as minimax on every position, and the same
move when both use center-first ordering.

    python3 -m connect4.experiments.pruning
    python3 -m connect4.experiments.pruning --positions 10 --minimax-depth 5

Writes results/pruning.csv, results/pruning_summary.csv, results/pruning.png.
"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from ..agents import AlphaBetaAgent, MinimaxAgent
from ..game import board_from_moves, current_player, valid_moves, winner
from ..tournament import load_openings
from .common import MUTED, RESULTS_DIR, SERIES, default_workers, plt, print_table, save, style, write_csv

METHODS = {
    "minimax": lambda d: MinimaxAgent(d, "window", ordered=True),
    "alphabeta_unordered": lambda d: AlphaBetaAgent(d, "window", ordered=False),
    "alphabeta_ordered": lambda d: AlphaBetaAgent(d, "window", ordered=True),
}
LABELS = {"minimax": "Minimax", "alphabeta_unordered": "Alpha-beta, left-to-right",
          "alphabeta_ordered": "Alpha-beta, center-first"}


def test_positions(n: int, seed: int = 1) -> list[str]:
    """Half early positions (the shared 4-ply openings), half middlegame
    positions (an opening continued randomly to 12 plies, still undecided)."""
    rng = random.Random(seed)
    openings = load_openings(max(n, 50))
    early = openings[: n - n // 2]
    middle = []
    for moves in openings[n - n // 2:]:
        while len(middle) < n // 2:
            seq = moves
            while len(seq) < 12:
                seq += str(rng.choice(valid_moves(board_from_moves(seq))))
                if winner(board_from_moves(seq)) is not None:
                    break
            if len(seq) == 12 and winner(board_from_moves(seq)) is None:
                middle.append(seq)
                break
    return early + middle


def measure(job: tuple) -> list[dict]:
    """All methods and depths on one position (one worker job)."""
    pos_id, moves, mm_depth, ab_depth = job
    board = board_from_moves(moves)
    player = current_player(board)
    rows = []
    for method, make in METHODS.items():
        top = mm_depth if method == "minimax" else ab_depth
        for depth in range(1, top + 1):
            agent = make(depth)
            col = agent.select_move(board, player)
            rows.append({"position": pos_id, "moves": moves, "plies": len(moves),
                         "method": method, "depth": depth, "nodes": agent.last_nodes,
                         "seconds": round(agent.last_time, 6), "value": agent.last_value, "move": col})
    return rows


def check_correctness(rows: list[dict]) -> list[str]:
    """Compare every alpha-beta result with minimax at the same depth."""
    mm = {(r["position"], r["depth"]): r for r in rows if r["method"] == "minimax"}
    problems = []
    for r in rows:
        ref = mm.get((r["position"], r["depth"]))
        if r["method"] == "minimax" or ref is None:
            continue
        if r["value"] != ref["value"]:
            problems.append(f"value differs: {r['method']} pos {r['position']} depth {r['depth']}")
        if r["method"] == "alphabeta_ordered" and r["move"] != ref["move"]:
            problems.append(f"move differs: pos {r['position']} depth {r['depth']}")
    return problems


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for method in METHODS:
        depths = sorted({r["depth"] for r in rows if r["method"] == method})
        prev = None
        for d in depths:
            rs = [r for r in rows if r["method"] == method and r["depth"] == d]
            nodes = mean(r["nodes"] for r in rs)
            out.append({"method": method, "depth": d, "positions": len(rs),
                        "mean_nodes": round(nodes, 1), "mean_seconds": round(mean(r["seconds"] for r in rs), 5),
                        "growth": round(nodes / prev, 2) if prev else ""})
            prev = nodes
    return out


def plot(summary: list[dict]):
    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for color, method in zip([SERIES[0], SERIES[1], SERIES[2]], METHODS):
        s = [r for r in summary if r["method"] == method]
        d = [r["depth"] for r in s]
        ax1.plot(d, [r["mean_nodes"] for r in s], marker="o", color=color, label=LABELS[method])
        ax2.plot(d, [r["mean_seconds"] for r in s], marker="o", color=color, label=LABELS[method])
    for ax, title, ylabel in ((ax1, "Nodes searched per move", "mean nodes (log scale)"),
                              (ax2, "Time per move", "mean seconds (log scale)")):
        ax.set_yscale("log")
        ax.set_xlabel("search depth")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
    ax1.legend(loc="upper left")
    fig.text(0.01, -0.03, "Window evaluation. Mean over test positions (half 4-ply openings, half 12-ply middlegames).",
             color=MUTED, fontsize=8)
    return save(fig, "pruning.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--positions", type=int, default=20)
    p.add_argument("--minimax-depth", type=int, default=6)
    p.add_argument("--alphabeta-depth", type=int, default=8)
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)

    positions = test_positions(a.positions)
    jobs = [(i, m, a.minimax_depth, a.alphabeta_depth) for i, m in enumerate(positions)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = [r for rs in pool.map(measure, jobs) for r in rs]

    problems = check_correctness(rows)
    summary = summarize(rows)
    write_csv(RESULTS_DIR / "pruning.csv", rows)
    write_csv(RESULTS_DIR / "pruning_summary.csv", summary)
    fig = plot(summary)

    print_table(summary, ["method", "depth", "mean_nodes", "growth", "mean_seconds"])
    print(f"\nCorrectness: {len(positions)} positions, depths 1-{a.minimax_depth}: "
          + ("alpha-beta matches minimax everywhere" if not problems else f"{len(problems)} MISMATCHES"))
    for msg in problems[:10]:
        print("  " + msg)
    print(f"Figure: {fig}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
