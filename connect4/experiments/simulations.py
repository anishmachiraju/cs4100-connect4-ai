"""Experiment 3, Simulations: MCTS at increasing simulation budgets against
alpha-beta (window evaluation) at increasing depths.

    python3 -m connect4.experiments.simulations
    python3 -m connect4.experiments.simulations --sims 100 1000 --depths 2 4 --openings 10
    python3 -m connect4.experiments.simulations --openings 100 --start 50 --name simulations_confirm

Question: where (if anywhere) does MCTS catch alpha-beta?
Writes results/simulations_games.csv, results/simulations.csv, results/simulations.png
(or <name>_games.csv, <name>.csv, <name>.png with --name).
"""

from __future__ import annotations

import argparse

from ..tournament import load_openings, run_matchups
from .common import BLUES, RESULTS_DIR, default_workers, plt, print_table, save, style, write_csv


def plot(summary: list[dict], sims: list[int], depths: list[int], name: str = "simulations"):
    style()
    fig, ax = plt.subplots(figsize=(7, 4))
    ramp = BLUES[-len(depths):] if len(depths) <= len(BLUES) else BLUES
    for color, d in zip(ramp, depths):
        rows = [next(r for r in summary if r["sims"] == n and r["depth"] == d) for n in sims]
        y = [r["a_score"] for r in rows]
        ax.plot(sims, y, marker="o", color=color, label=f"vs alpha-beta depth {d}")
        ax.fill_between(sims, [r["ci_low"] for r in rows], [r["ci_high"] for r in rows], color=color, alpha=0.12, linewidth=0)
        ax.annotate(f"d={d}", (sims[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#2b2b2b")
    ax.axhline(0.5, color="#6b6b6b", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xticks(sims, [f"{n:,}" for n in sims])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_xlabel("MCTS simulations per move (log scale)")
    ax.set_ylabel("MCTS score")
    ax.set_title("MCTS against alpha-beta", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, -0.03, "Shaded band: 95% CI over opening pairs. Dashed line = even. Alpha-beta uses the window evaluation.",
             color="#6b6b6b", fontsize=8)
    return save(fig, f"{name}.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Simulations experiment")
    p.add_argument("--sims", type=int, nargs="+", default=[100, 300, 1000, 3000, 10000])
    p.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--openings", type=int, default=50)
    p.add_argument("--start", type=int, default=0, help="skip this many saved openings")
    p.add_argument("--rollout", default="random", choices=["random", "greedy"])
    p.add_argument("--name", default="simulations", help="base name of the output files")
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)

    grid = [(n, d) for d in a.depths for n in a.sims]
    pairs = [(f"mcts:simulations={n},rollout={a.rollout}", f"alphabeta:depth={d}") for n, d in grid]
    results = run_matchups(pairs, load_openings(a.openings, a.start), a.workers)
    summary = []
    for (n, d), r in zip(grid, results):
        row = r.summary()
        row.update({"sims": n, "depth": d})
        summary.append(row)
    write_csv(RESULTS_DIR / f"{a.name}_games.csv", [row for r in results for row in r.rows])
    write_csv(RESULTS_DIR / f"{a.name}.csv", summary)
    fig = plot(summary, a.sims, a.depths, a.name)
    print_table(summary, ["sims", "depth", "games", "a_wins", "draws", "a_losses", "a_score", "ci_low", "ci_high", "a_time", "b_time"])
    print(f"Figure: {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
