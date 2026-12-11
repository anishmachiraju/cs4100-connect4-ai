"""Experiment 5, Budget: how well does each approach turn time per move into
strength?

Every approach plays the same opponent, alpha-beta depth 6 with the window
evaluation, on openings 1-50:
    alpha-beta, window evaluation, depths 2, 4, 8 (depth 6 against itself is 0.5)
    alpha-beta, center evaluation, depths 2, 4, 6, 8
    MCTS with random and with greedy rollouts, 100 to 10,000 simulations, read
        from results/simulations.csv and results/simulations_greedy.csv
        (same openings, same opponent)

It also plays window at depth d against center at depth d+1. The two take
about the same time per move, so this compares a better evaluation with one
more ply of search at equal time.

    python3 -m connect4.experiments.budget
    python3 -m connect4.experiments.budget --openings 10     # quick run

Writes results/budget_games.csv, results/budget.csv, results/budget.png,
results/evaluation_equal_time.csv.
"""

from __future__ import annotations

import argparse
import csv

from ..tournament import load_openings, run_matchups
from .common import RESULTS_DIR, SERIES, default_workers, plt, print_table, save, style, write_csv

OPPONENT = "alphabeta:depth=6"
AB_POINTS = [("window", [2, 4, 8]), ("center", [2, 4, 6, 8])]
EQUAL_TIME = [2, 4, 6]          # window at depth d against center at depth d+1


def ab(depth: int, evaluation: str) -> str:
    return f"alphabeta:depth={depth},evaluation={evaluation}"


def mcts_rows(name: str, label: str) -> list[dict]:
    """MCTS against depth 6 from an earlier Simulations run."""
    path = RESULTS_DIR / f"{name}.csv"
    if not path.exists():
        print(f"skipping {label}: {path} not found")
        return []
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["depth"] == "6"]
    return [{"approach": label, "setting": f"{int(r['sims']):,}", "a_score": float(r["a_score"]),
             "ci_low": float(r["ci_low"]), "ci_high": float(r["ci_high"]), "a_time": float(r["a_time"])}
            for r in rows]


def plot(points: list[dict]):
    style()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    approaches = ["alpha-beta, window", "alpha-beta, center", "MCTS, random rollouts", "MCTS, greedy rollouts"]
    for color, name in zip(SERIES, approaches):
        rows = sorted((p for p in points if p["approach"] == name), key=lambda p: p["a_time"])
        if not rows:
            continue
        x = [p["a_time"] for p in rows]
        y = [p["a_score"] for p in rows]
        err = [[p["a_score"] - p["ci_low"] for p in rows], [p["ci_high"] - p["a_score"] for p in rows]]
        ax.errorbar(x, y, yerr=err, marker="o", color=color, ecolor=color, elinewidth=1, capsize=2,
                    alpha=0.95, label=name)
        above = name in ("alpha-beta, window", "MCTS, greedy rollouts")   # keeps labels apart
        for p in rows:
            ax.annotate(p["setting"], (p["a_time"], p["a_score"]), xytext=(-5, 7) if above else (4, -10),
                        textcoords="offset points", ha="right" if above else "left", fontsize=7, color="#6b6b6b")
    ax.axhline(0.5, color="#6b6b6b", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("time per move in seconds (log scale)")
    ax.set_ylabel("score against alpha-beta depth 6")
    ax.set_title("Strength against time per move", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, -0.03, "Openings 1-50, 100 games per point. Whiskers: 95% CI over opening pairs. "
             "Labels: depth or simulations. Dashed line = even.", color="#6b6b6b", fontsize=8)
    return save(fig, "budget.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Budget experiment")
    p.add_argument("--openings", type=int, default=50)
    p.add_argument("--start", type=int, default=0, help="skip this many saved openings")
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)

    vs_d6 = [(ab(d, e), OPPONENT) for e, depths in AB_POINTS for d in depths]
    equal = [(ab(d, "window"), ab(d + 1, "center")) for d in EQUAL_TIME]
    results = run_matchups(vs_d6 + equal, load_openings(a.openings, a.start), a.workers)
    write_csv(RESULTS_DIR / "budget_games.csv", [row for r in results for row in r.rows])

    points = []
    for (spec, _), r in zip(vs_d6, results):
        s = r.summary()
        points.append({"approach": f"alpha-beta, {spec.split('evaluation=')[1]}",
                       "setting": f"d{spec.split('depth=')[1].split(',')[0]}", "a_score": s["a_score"],
                       "ci_low": s["ci_low"], "ci_high": s["ci_high"], "a_time": s["a_time"]})
    d6_time = round(sum(r.summary()["b_time"] for r in results[:len(vs_d6)]) / len(vs_d6), 5)
    points.append({"approach": "alpha-beta, window", "setting": "d6", "a_score": 0.5,
                   "ci_low": 0.5, "ci_high": 0.5, "a_time": d6_time})
    if a.start == 0 and a.openings == 50:     # the MCTS runs used openings 1-50
        points += mcts_rows("simulations", "MCTS, random rollouts")
        points += mcts_rows("simulations_greedy", "MCTS, greedy rollouts")
    write_csv(RESULTS_DIR / "budget.csv", points)

    equal_rows = []
    for (sa, sb), r in zip(equal, results[len(vs_d6):]):
        s = r.summary()
        s["pair"] = f"window d{sa.split('depth=')[1].split(',')[0]} vs center d{sb.split('depth=')[1].split(',')[0]}"
        equal_rows.append(s)
    write_csv(RESULTS_DIR / "evaluation_equal_time.csv", equal_rows)

    fig = plot(points)
    print_table(points, ["approach", "setting", "a_score", "ci_low", "ci_high", "a_time"])
    print()
    print_table(equal_rows, ["pair", "games", "a_wins", "draws", "a_losses", "a_score", "ci_low", "ci_high",
                             "a_time", "b_time"])
    print(f"Figure: {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
