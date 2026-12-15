"""Experiment 4, Accuracy: on solver-labeled positions, how often does each
agent pick a move that keeps a won position won?

Dataset: connect4-pons-eval (D. Quarel, Hugging Face, MIT license), one JSON
file of 6,705 positions. Each entry has
    moves   string of 0-indexed columns played from the empty board
    scores  7 Pascal Pons solver scores, one per column, from the side to
            move: > 0 win, 0 draw, < 0 loss, -1000 = full column
    depth   number of moves played

By default only positions where some move wins are used. A move counts as
correct if its score is > 0. With --positions draw the script uses the 868
positions where the best result is a draw, and a move counts as correct if it
keeps the draw. That tests whether an agent avoids losing moves.

    python3 -m connect4.experiments.accuracy --download    # fetch the file once (~0.6 MB)
    python3 -m connect4.experiments.accuracy
    python3 -m connect4.experiments.accuracy --limit 500   # quick run on a random sample
    python3 -m connect4.experiments.accuracy --positions draw --name accuracy_draws

Writes results/accuracy_moves.csv, results/accuracy.csv, results/accuracy.png
(or <name>_moves.csv, <name>.csv, <name>.png with --name).
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..agents import make_agent
from ..bitboard import Position
from ..game import board_from_moves, current_player
from ..tournament import ROOT
from .common import RESULTS_DIR, SERIES, default_workers, plt, print_table, save, style, write_csv

DATA_FILE = ROOT / "data" / "pons_eval_dataset.json"
URL = "https://huggingface.co/datasets/davidquarel/connect4-pons-eval/resolve/main/pons_eval_dataset.json"
AGENTS = [
    "alphabeta:depth=2,evaluation=center", "alphabeta:depth=4,evaluation=center", "alphabeta:depth=6,evaluation=center",
    "alphabeta:depth=2", "alphabeta:depth=4", "alphabeta:depth=6", "alphabeta:depth=8",
    "alphabeta:depth=2,evaluation=tuned", "alphabeta:depth=4,evaluation=tuned", "alphabeta:depth=6,evaluation=tuned",
    "mcts:simulations=100", "mcts:simulations=300", "mcts:simulations=1000", "mcts:simulations=3000",
    "mcts:simulations=10000", "mcts:simulations=1000,rollout=greedy",
]
PHASES = [("opening (plies 2-12)", 2, 12), ("middlegame (13-24)", 13, 24), ("endgame (25-36)", 25, 36)]


def download() -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, DATA_FILE)
    n = len(json.loads(DATA_FILE.read_text())["positions"])
    print(f"Saved {n} positions to {DATA_FILE}")


def load_positions(kind: str = "win") -> list[dict]:
    """Positions whose best move wins (kind="win") or only draws (kind="draw")."""
    if not DATA_FILE.exists():
        raise SystemExit(f"{DATA_FILE} not found. Run with --download first.")
    positions = json.loads(DATA_FILE.read_text())["positions"]
    return [p for p in positions if (max(p["scores"]) > 0) == (kind == "win") and max(p["scores"]) >= 0]


def keeps_result(score: int, scores: list[int]) -> bool:
    """Does a move with this solver score keep the best possible result?"""
    return score > 0 if max(scores) > 0 else score == 0


def has_win_in_one(moves: str) -> bool:
    pos = Position.from_moves(moves)
    return any(pos.wins_with(c, pos.player) for c in pos.legal_moves())


def phase_of(plies: int) -> str:
    return next(name for name, lo, hi in PHASES if lo <= plies <= hi)


def evaluate_chunk(job: tuple) -> list[dict]:
    spec, chunk, seed = job
    agent = make_agent(spec)
    if hasattr(agent, "rng"):
        agent.rng.seed(seed)
    rows = []
    for p in chunk:
        board = board_from_moves(p["moves"])
        col = agent.select_move(board, current_player(board))
        rows.append({"agent": spec, "moves": p["moves"], "plies": len(p["moves"]),
                     "phase": phase_of(len(p["moves"])), "move": col, "solver_score": p["scores"][col],
                     "correct": int(keeps_result(p["scores"][col], p["scores"])),
                     "good_moves": sum(keeps_result(s, p["scores"]) for s in p["scores"]),
                     "win_in_one": int(has_win_in_one(p["moves"])),
                     "legal_moves": sum(s != -1000 for s in p["scores"])})
    return rows


def summarize(rows: list[dict], agents: list[str]) -> list[dict]:
    out = []
    for spec in agents:
        mine = [r for r in rows if r["agent"] == spec]
        row = {"agent": spec, "positions": len(mine), "accuracy": round(np.mean([r["correct"] for r in mine]), 4),
               # what a random legal move would score on the same positions
               "random_baseline": round(np.mean([r["good_moves"] / r["legal_moves"] for r in mine]), 4),
               "no_win_in_one": round(np.mean([r["correct"] for r in mine if not r["win_in_one"]]), 4)}
        for name, _, _ in PHASES:
            ph = [r["correct"] for r in mine if r["phase"] == name]
            row[name] = round(np.mean(ph), 4) if ph else ""
        out.append(row)
    return out


def short(spec: str) -> str:
    if spec.startswith("mcts"):
        sims = int(spec.split("simulations=")[1].split(",")[0])
        return f"MCTS {sims:,}" + (" greedy" if "greedy" in spec else "")
    depth = spec.split("depth=")[1].split(",")[0]
    evaluation = spec.split("evaluation=")[1].split(",")[0] if "evaluation=" in spec else "window"
    return f"AB d{depth} {evaluation}"


def plot(summary: list[dict], out: str = "accuracy", kind: str = "win"):
    style()
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(summary))
    width = 0.8 / len(PHASES)
    for i, (name, _, _) in enumerate(PHASES):
        ax.bar(x + (i - 1) * width, [r[name] or 0 for r in summary], width * 0.92, color=SERIES[i], label=name)
    ax.scatter(x, [r["random_baseline"] for r in summary], marker="_", s=300, color="#2b2b2b",
               linewidths=2, label="random move", zorder=3)
    ax.set_xticks(x, [short(r["agent"]) for r in summary], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of winning positions kept winning" if kind == "win" else "share of drawn positions not lost")
    ax.set_title("Move accuracy on solver-labeled positions", loc="left")
    ax.legend(loc="lower right", fontsize=8, ncols=2)
    return save(fig, f"{out}.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Accuracy experiment")
    p.add_argument("--download", action="store_true", help="download the dataset and exit")
    p.add_argument("--limit", type=int, help="use a random sample of this many winning positions")
    p.add_argument("--agents", nargs="+", default=AGENTS)
    p.add_argument("--positions", choices=["win", "draw"], default="win")
    p.add_argument("--name", default="accuracy", help="base name of the output files")
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)
    if a.download:
        download()
        return 0

    positions = load_positions(a.positions)
    if a.limit and a.limit < len(positions):
        positions = random.Random(0).sample(positions, a.limit)
    size = max(1, len(positions) // (a.workers * 2))
    chunks = [positions[i:i + size] for i in range(0, len(positions), size)]
    jobs = [(spec, ch, k) for spec in a.agents for k, ch in enumerate(chunks)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = [r for rs in pool.map(evaluate_chunk, jobs) for r in rs]

    summary = summarize(rows, a.agents)
    write_csv(RESULTS_DIR / f"{a.name}_moves.csv", rows)
    write_csv(RESULTS_DIR / f"{a.name}.csv", summary)
    fig = plot(summary, a.name, a.positions)
    print(f"{len(positions)} positions ({a.positions})")
    print_table(summary, ["agent", "accuracy", "no_win_in_one", "random_baseline"] + [n for n, _, _ in PHASES])
    print(f"Figure: {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
