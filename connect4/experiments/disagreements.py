"""Where does the window evaluation's edge over center come from?

Alpha-beta is deterministic, so the window vs center result of a game can be
split up exactly. Start with window playing both sides from the opening. Each
time the center agent picks a different move than window would have picked in
the same position, play that move and let window finish the game for both
sides. The change in the result is what that one different move cost. After
the last different move the result is the real result of the game.

If the first disagreement decided the games, the score would reach its final
value after one step. If small differences add up, it climbs step by step.

    python3 -m connect4.experiments.disagreements

Writes results/disagreements_games.csv (one row per game),
results/disagreements.csv (window's mean score after k different moves) and
results/disagreements.png.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from ..agents import make_agent
from ..game import board_from_moves, current_player, make_move, winner
from ..tournament import load_openings
from .common import BLUES, RESULTS_DIR, default_workers, plt, print_table, save, style, write_csv


def score_for(player: int, result: int) -> float:
    return 0.5 if result == 0 else 1.0 if result == player else 0.0


def finish(agent, board) -> int:
    """Result if `agent` plays both sides from here."""
    while winner(board) is None:
        player = current_player(board)
        board = make_move(board, agent.get_move(board, player), player)
    return winner(board)


def split_game(job: tuple) -> dict:
    depth, opening_id, moves, window_is_p1 = job
    window = make_agent(f"alphabeta:depth={depth},evaluation=window")
    center = make_agent(f"alphabeta:depth={depth},evaluation=center")
    w = 1 if window_is_p1 else 2
    board = board_from_moves(moves)
    scores = [score_for(w, finish(window, board))]      # window on both sides
    center_moves = 0
    while winner(board) is None:
        player = current_player(board)
        col = window.get_move(board, player)
        if player != w:
            center_moves += 1
            other_col = center.get_move(board, player)
            if other_col != col:
                board = make_move(board, other_col, player)
                scores.append(score_for(w, finish(window, board)))
                continue
        board = make_move(board, col, player)
    final = score_for(w, winner(board))
    assert final == scores[-1]                          # the split is exact
    return {"depth": depth, "opening": opening_id, "window_is_p1": int(window_is_p1), "final": final,
            "center_moves": center_moves, "disagreements": len(scores) - 1,
            "scores": " ".join(str(s) for s in scores)}


def plot(rows: list[dict], depths: list[int], openings: str, steps: int = 8):
    style()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for color, d in zip(BLUES, depths):
        paths = [[float(x) for x in r["scores"].split()] for r in rows if r["depth"] == d]
        ax.plot(range(steps + 1), [mean(s[min(k, len(s) - 1)] for s in paths) for k in range(steps + 1)],
                marker="o", color=color, label=f"depth {d}")
    ax.axhline(0.5, color="#6b6b6b", linewidth=1, linestyle="--")
    ax.set_xlabel("center's different moves played so far")
    ax.set_ylabel("window's mean score")
    ax.set_title("How the window evaluation's edge builds up", loc="left")
    ax.legend(loc="lower right", fontsize=8, ncols=2)
    fig.text(0.01, -0.08, f"{openings}, {len(paths)} games per depth. Window finishes the game for both sides "
             "after each point.", color="#6b6b6b", fontsize=8)
    return save(fig, "disagreements.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Split the window vs center result by disagreement")
    p.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--openings", type=int, default=50)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)
    jobs = [(d, i, m, side) for d in a.depths
            for i, m in enumerate(load_openings(a.openings, a.start)) for side in (True, False)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(split_game, jobs))
    write_csv(RESULTS_DIR / "disagreements_games.csv", rows)

    summary = []
    for d in a.depths:
        mine = [r for r in rows if r["depth"] == d]
        paths = [[float(x) for x in r["scores"].split()] for r in mine]
        row = {"depth": d, "games": len(mine),
               "center_moves": round(mean(r["center_moves"] for r in mine), 2),
               "disagreements": round(mean(r["disagreements"] for r in mine), 2),
               "final_after_first": round(mean(len(s) > 1 and s[1] == s[-1] for s in paths), 3),
               "changed_by_first": round(mean(len(s) > 1 and s[1] != s[0] for s in paths), 3)}
        for k in (0, 1, 2, 3, 4, 6, 8):
            row[f"after_{k}"] = round(mean(s[min(k, len(s) - 1)] for s in paths), 4)
        row["final"] = round(mean(s[-1] for s in paths), 4)
        summary.append(row)
    write_csv(RESULTS_DIR / "disagreements.csv", summary)
    print_table(summary, list(summary[0]))
    print(f"Figure: {plot(rows, a.depths, f'Openings {a.start + 1}-{a.start + a.openings}')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
