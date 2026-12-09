"""Matchups between agents, for the experiments.

Design (from the proposal):
  * Every game starts from a shared list of 50 random openings (saved in
    data/openings.json so every experiment uses the same ones).
  * Each opening is played twice with sides swapped (100 games per matchup),
    because deterministic agents would otherwise replay the same game.
  * Score = win 1, draw 0.5, loss 0. The 95% confidence interval is computed
    over opening PAIRS, since the two games of a pair are not independent.

    python -m connect4.tournament alphabeta:depth=4 random
    python -m connect4.tournament mcts:simulations=1000 alphabeta:depth=4 --out results/x.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, stdev

from .agents import make_agent
from .game import board_from_moves, valid_moves, winner
from .runner import play_game

ROOT = Path(__file__).resolve().parent.parent
OPENINGS_FILE = ROOT / "data" / "openings.json"
RESULTS_DIR = ROOT / "results"


# ------------------------------------------------------------------ openings

def make_openings(n: int = 50, plies: int = 4, seed: int = 0) -> list[str]:
    """n distinct random openings of `plies` moves, none already decided."""
    rng = random.Random(seed)
    seen: list[str] = []
    while len(seen) < n:
        moves = ""
        for _ in range(plies):
            moves += str(rng.choice(valid_moves(board_from_moves(moves))))
        if winner(board_from_moves(moves)) is None and moves not in seen:
            seen.append(moves)
    return seen


def load_openings(n: int = 50, start: int = 0) -> list[str]:
    """The shared opening list (created on first use), entries start to start+n."""
    if not OPENINGS_FILE.exists():
        OPENINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        OPENINGS_FILE.write_text(json.dumps(
            {"plies": 4, "seed": 0, "openings": make_openings(200, 4, 0)}, indent=1))
    openings = json.loads(OPENINGS_FILE.read_text())["openings"]
    if start + n > len(openings):
        raise ValueError(f"only {len(openings)} saved openings")
    return openings[start:start + n]


# ------------------------------------------------------------------ games

def play_one(job: tuple) -> dict:
    """Play one game. Top-level so worker processes can run it."""
    spec_a, spec_b, opening_id, moves, a_is_p1, seed = job
    a, b = make_agent(spec_a), make_agent(spec_b)
    for agent in (a, b):                     # vary random agents per game, reproducibly
        if hasattr(agent, "rng"):
            agent.rng.seed(seed)
    p1, p2 = (a, b) if a_is_p1 else (b, a)
    result = play_game(p1, p2, board=board_from_moves(moves))
    pa, pb = (1, 2) if a_is_p1 else (2, 1)
    return {
        "a": spec_a, "b": spec_b, "opening": opening_id, "opening_moves": moves,
        "a_is_p1": int(a_is_p1), "winner": result.winner, "a_score": result.score(pa),
        "plies": len(moves) + len(result.moves), "moves": "".join(map(str, result.moves)),
        "a_time": mean(result.times[pa]) if result.times[pa] else 0.0,
        "b_time": mean(result.times[pb]) if result.times[pb] else 0.0,
        "a_nodes": mean(result.nodes[pa]) if result.nodes[pa] else 0.0,
        "b_nodes": mean(result.nodes[pb]) if result.nodes[pb] else 0.0,
    }


@dataclass
class MatchupResult:
    a: str
    b: str
    rows: list[dict] = field(default_factory=list)

    @property
    def score(self) -> float:
        return mean(r["a_score"] for r in self.rows)

    def pair_scores(self) -> list[float]:
        pairs: dict[int, list[float]] = {}
        for r in self.rows:
            pairs.setdefault(r["opening"], []).append(r["a_score"])
        return [mean(v) for v in pairs.values()]

    def confidence_interval(self, z: float = 1.96) -> tuple[float, float]:
        """95% CI on A's mean score, treating each opening pair as one sample."""
        ps = self.pair_scores()
        half = z * stdev(ps) / math.sqrt(len(ps)) if len(ps) > 1 else 0.0
        return max(0.0, self.score - half), min(1.0, self.score + half)

    def summary(self) -> dict:
        lo, hi = self.confidence_interval()
        n = len(self.rows)
        wins = sum(r["a_score"] == 1.0 for r in self.rows)
        draws = sum(r["a_score"] == 0.5 for r in self.rows)
        return {"a": self.a, "b": self.b, "games": n, "a_wins": wins, "draws": draws,
                "a_losses": n - wins - draws, "a_score": round(self.score, 4),
                "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                "a_time": round(mean(r["a_time"] for r in self.rows), 5),
                "b_time": round(mean(r["b_time"] for r in self.rows), 5)}


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def run_jobs(jobs: list[tuple], workers: int) -> list[dict]:
    if workers <= 1:
        return [play_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(play_one, jobs, chunksize=1))


def matchup_jobs(spec_a: str, spec_b: str, openings: list[str], seed: int = 0) -> list[tuple]:
    jobs = []
    for i, moves in enumerate(openings):
        for a_is_p1 in (True, False):
            jobs.append((spec_a, spec_b, i, moves, a_is_p1, seed * 100_003 + 2 * i + int(a_is_p1)))
    return jobs


def run_matchup(spec_a: str, spec_b: str, openings: list[str],
                workers: int = 1, seed: int = 0) -> MatchupResult:
    """Play every opening twice, once with A as player 1 and once as player 2."""
    return MatchupResult(spec_a, spec_b, run_jobs(matchup_jobs(spec_a, spec_b, openings, seed), workers))


def run_matchups(pairs: list[tuple[str, str]], openings: list[str],
                 workers: int = 1, seed: int = 0) -> list[MatchupResult]:
    """Several matchups at once, sharing one worker pool (faster than one by one)."""
    jobs = [j for a, b in pairs for j in matchup_jobs(a, b, openings, seed)]
    rows = run_jobs(jobs, workers)
    out = {(a, b): MatchupResult(a, b) for a, b in pairs}
    for r in rows:
        out[(r["a"], r["b"])].rows.append(r)
    return [out[p] for p in pairs]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one matchup from the shared openings.")
    parser.add_argument("a", help='agent A spec, e.g. "alphabeta:depth=4"')
    parser.add_argument("b", help="agent B spec")
    parser.add_argument("--openings", type=int, default=50, help="number of openings (games = 2x this)")
    parser.add_argument("--start", type=int, default=0, help="skip this many saved openings")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--out", help="CSV file for per-game rows")
    args = parser.parse_args(argv)

    res = run_matchup(args.a, args.b, load_openings(args.openings, args.start), args.workers)
    s = res.summary()
    print(f"{args.a} vs {args.b}: {s['games']} games")
    print(f"  A wins {s['a_wins']}, draws {s['draws']}, losses {s['a_losses']}")
    print(f"  A score {s['a_score']:.3f}  (95% CI {s['ci_low']:.3f} to {s['ci_high']:.3f}, over opening pairs)")
    print(f"  avg time per move: A {s['a_time']:.3f}s, B {s['b_time']:.3f}s")
    if args.out:
        write_csv(Path(args.out), res.rows)
        print(f"  per-game rows written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
