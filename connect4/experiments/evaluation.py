"""Experiment 2, Evaluation: the three evaluation functions play each other
with alpha-beta at equal depths.

    python3 -m connect4.experiments.evaluation                       # depths 2 4 6 8, 50 openings
    python3 -m connect4.experiments.evaluation --depths 2 4 --openings 10

Question: does a better evaluation still matter as search gets deeper
(Lecture 7 says it matters less; in Kang et al. 2019 the better
heuristic lost at depth 2 and won more and more at depths 4 to 8)?
Writes results/evaluation_games.csv, results/evaluation.csv, results/evaluation.png
(or <name>_games.csv, <name>.csv, <name>.png with --name).
"""

from __future__ import annotations

import argparse

import numpy as np

from ..tournament import load_openings, run_matchups
from .common import RESULTS_DIR, SERIES, default_workers, plt, print_table, save, style, write_csv

PAIRS = [("window", "center"), ("tuned", "center"), ("tuned", "window")]


def spec(evaluation: str, depth: int) -> str:
    return f"alphabeta:depth={depth},evaluation={evaluation}"


def plot(summary: list[dict], depths: list[int], out: str = "evaluation"):
    style()
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(PAIRS)
    x = np.arange(len(depths))
    for i, (stronger, weaker) in enumerate(PAIRS):
        rows = [next(r for r in summary if r["pair"] == f"{stronger} vs {weaker}" and r["depth"] == d) for d in depths]
        s = np.array([r["a_score"] for r in rows])
        err = np.array([[r["a_score"] - r["ci_low"] for r in rows], [r["ci_high"] - r["a_score"] for r in rows]])
        ax.bar(x + (i - 1) * width, s, width * 0.92, color=SERIES[i], label=f"{stronger} vs {weaker}")
        ax.errorbar(x + (i - 1) * width, s, yerr=err, fmt="none", ecolor="#2b2b2b", elinewidth=1, capsize=3)
    ax.axhline(0.5, color="#6b6b6b", linewidth=1, linestyle="--")
    ax.set_xticks(x, [f"depth {d}" for d in depths])
    ax.set_ylim(0, 1)
    ax.set_ylabel("score of first-named evaluation")
    ax.set_title("Evaluation vs evaluation at equal search depth", loc="left")
    ax.legend(loc="upper right", ncols=3, fontsize=8)
    fig.text(0.01, -0.03, "Alpha-beta, center-first ordering. Bars: mean score over games; whiskers: 95% CI over opening pairs. Dashed line = even.",
             color="#6b6b6b", fontsize=8)
    return save(fig, f"{out}.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluation experiment")
    p.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--openings", type=int, default=50)
    p.add_argument("--start", type=int, default=0, help="skip this many saved openings")
    p.add_argument("--name", default="evaluation", help="base name of the output files")
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)

    pairs = [(spec(s, d), spec(w, d)) for d in a.depths for s, w in PAIRS]
    results = run_matchups(pairs, load_openings(a.openings, a.start), a.workers)
    summary = []
    for (sa, sb), r in zip(pairs, results):
        row = r.summary()
        row["depth"] = int(sa.split("depth=")[1].split(",")[0])
        row["pair"] = f"{sa.split('evaluation=')[1]} vs {sb.split('evaluation=')[1]}"
        summary.append(row)
    write_csv(RESULTS_DIR / f"{a.name}_games.csv", [row for r in results for row in r.rows])
    write_csv(RESULTS_DIR / f"{a.name}.csv", summary)
    fig = plot(summary, a.depths, a.name)
    print_table(summary, ["depth", "pair", "games", "a_wins", "draws", "a_losses", "a_score", "ci_low", "ci_high"])
    print(f"Figure: {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
