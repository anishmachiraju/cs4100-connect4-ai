# Connect 4 AI

CS 4100 (Artificial Intelligence) final project, Northeastern University, Fall 2026.
Anish Machiraju and Phoebe Hall.

We build Connect 4 agents in plain Python and test which pays off most: deeper alpha-beta search, a better evaluation function, or more Monte Carlo simulations.

## Quick start

Run everything from this folder (`cs4100-connect4-ai`).

```bash
pip install -r requirements.txt
python3 -m connect4.play                       # person vs person in the terminal
python3 -m connect4.play --p2 alphabeta:depth=6  # play against alpha-beta
python3 -m pytest                              # all tests
```

Any agent can play either side. Pass options after a colon:

```bash
python3 -m connect4.play --p1 mcts:simulations=1000 --p2 alphabeta:depth=4,evaluation=center
python3 -m connect4.tournament alphabeta:depth=4 random --openings 50
```

## Agents

| Agent | Spec | Options |
|---|---|---|
| Human (terminal) | `human` | |
| Random | `random` | `seed` |
| Greedy: win now, else block, else random | `greedy` | `seed` |
| Minimax | `minimax` | `depth`, `evaluation`, `ordered` |
| Alpha-beta | `alphabeta` | `depth`, `evaluation`, `ordered` |
| MCTS with UCB1 | `mcts` | `simulations`, `c` (default √2), `seed` |

`evaluation` is `center` (center-column count), `window` (the 69 four-cell windows, default) or `tuned` (window plus Allis-style odd/even threats; first version, to be revised from failure analysis). `ordered=true` (default) tries columns center-first.

Search agents convert the NumPy board to a bitboard (`connect4/bitboard.py`) once per move. That makes alpha-beta at depth 8 about 0.4 s per move and MCTS about 25 µs per simulation. `tests/test_bitboard.py` checks the bitboard against `game.py` on 300 random games.

## Experiments

Each script writes per-game CSVs, a summary CSV and a figure to `results/`. All games start from the shared openings in `data/openings.json`, each played twice with sides swapped. 95% confidence intervals are computed over opening pairs. Pass `--help` for smaller runs.

| Experiment | Command | Status |
|---|---|---|
| Pruning: nodes and time, minimax vs alpha-beta (± ordering), plus the correctness check | `python3 -m connect4.experiments.pruning` | **done** |
| First tournament: round-robin of random, greedy, alpha-beta d4/d6, MCTS 1,000 | `python3 -m connect4.experiments.round_robin` | **done** |
| Evaluation: center vs window vs tuned at depths 2, 4, 6, 8 | `python3 -m connect4.experiments.evaluation` | **done** |
| Simulations: MCTS 100–10,000 sims vs alpha-beta depths 2–8 | `python3 -m connect4.experiments.simulations` | **done** |
| Accuracy: moves on [connect4-pons-eval](https://huggingface.co/datasets/davidquarel/connect4-pons-eval) solver-labeled positions | `python3 -m connect4.experiments.accuracy --download`, then without `--download` | **done** |

### First results

**Pruning** (20 positions, window evaluation): alpha-beta returned the same root value as minimax on every position at depths 1–6, and the same move with center-first ordering. Mean nodes per move:

| Depth | Minimax | Alpha-beta, left-to-right | Alpha-beta, center-first |
|---|---|---|---|
| 4 | 2,613 | 722 | 378 |
| 6 | 117,350 | 12,863 | 5,609 |
| 8 | – | 209,168 | 89,711 |

Minimax grows by about 6.7× per ply, close to the branching factor of 7. Center-first alpha-beta grows by about 3.3–4.5× (alternating between odd and even depths), so at depth 6 it searches 21× fewer nodes than minimax.

**First tournament** (100 games per pair): mean score against the field was alpha-beta d6 0.834, alpha-beta d4 0.718, MCTS 1,000 0.691, greedy 0.235, random 0.022. Alpha-beta d4 vs MCTS 1,000 was 0.565 (95% CI 0.47–0.66), so too close to call yet.

**Evaluation** (100 games per cell): window beat center 0.65–0.69 at every depth from 2 to 8, so the gap does not shrink with depth in games. Tuned vs window was 0.49, 0.47, 0.49 and 0.59 (CI 0.50–0.67) at depths 2, 4, 6 and 8.

**Simulations** (100 games per cell): MCTS 3,000 beats alpha-beta d2 and d4, and MCTS 10,000 is even with d6 (0.51), but needs about 10× the time per move. At roughly equal time per move, MCTS scores 0.12 vs d4, 0.27 vs d6 and 0.44 vs d8.

**Accuracy** (5,837 solver-labeled winning positions; a random move keeps the win 37% of the time): alpha-beta d2/d4/d6 with window 0.88/0.91/0.91, with center 0.82/0.86/0.88; MCTS 100/300/1,000/3,000 0.85/0.89/0.92/0.93. Every agent is weakest in the opening (plies 2–12).

## Layout

```
connect4/
  game.py            readable board (6x7 NumPy array), moves, win check, the 69 windows
  bitboard.py        fast board used inside the search agents
  evaluation.py      center, window, tuned
  runner.py          play_game(agent1, agent2) -> GameResult (winner, moves, nodes, times)
  play.py            interactive terminal game
  tournament.py      openings, matchups (parallel), CIs over opening pairs, CSV output
  agents/            base.py (interface), human, random, greedy, minimax, alphabeta, mcts
  experiments/       pruning, round_robin, evaluation, simulations, accuracy
data/openings.json   200 saved 4-ply openings (experiments use the first 50)
results/             CSVs and figures
tests/               engine, bitboard, sanity positions, alpha-beta == minimax
```

## Adding an agent

1. Subclass `Agent` in `connect4/agents/`, implement `get_move(board, player)`, and do `self.nodes += 1` for every board you examine.
2. Add one line to `AGENTS` in `connect4/agents/__init__.py`.

It then works in `play.py`, `tournament.py` and the experiments.
