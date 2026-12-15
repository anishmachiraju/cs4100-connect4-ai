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
| MCTS with UCB1 | `mcts` | `simulations`, `c` (default √2), `seed`, `rollout` (`random` default, or `greedy`: win now, else block, else random) |

`evaluation` is `center` (center-column count), `window` (the 69 four-cell windows, default) or `tuned` (window plus Allis-style odd/even threats and a stacked-threat bonus; see `results/tuning_log.md`). `ordered=true` (default) tries columns center-first.

Search agents convert the NumPy board to a bitboard (`connect4/bitboard.py`) once per move. That makes alpha-beta at depth 8 about 0.07 s per move over a game (0.4 s early on) and MCTS about 13 µs per simulation. `tests/test_bitboard.py` checks the bitboard against `game.py` on 300 random games.

## Experiments

`./run_all.sh` reruns every experiment (about 3 hours on an Apple M1 Pro). Each script writes per-game CSVs, a summary CSV and, where it makes sense, a figure to `results/`. Pass `--help` for options and smaller runs.

All games start from the shared openings in `data/openings.json`, each played twice with sides swapped. 95% confidence intervals are computed over opening pairs. Openings 1–50 were used for development and tuning. Openings 51–150 (`--openings 100 --start 50`) were held out to confirm results.

| Experiment | Command (`python3 -m connect4.experiments.…`) | Output |
|---|---|---|
| Pruning: nodes and time, minimax vs alpha-beta (± ordering), plus the correctness check | `pruning` | `pruning_summary.csv` |
| Round robin: random, greedy, alpha-beta d4/d6, MCTS 1,000 | `round_robin` | `round_robin.csv` |
| Evaluation: center vs window vs tuned at depths 2, 4, 6, 8 | `evaluation` | `evaluation.csv`, `evaluation_confirm.csv` |
| Improvement rounds: stacked-threat bonus, greedy rollouts | `improvements` | `improvements.csv`, `tuning_log.md`, `rollout_log.md` |
| Simulations: MCTS 100–10,000 vs alpha-beta d2–d8 | `simulations` (`--rollout greedy`) | `simulations*.csv` |
| Budget: every approach against alpha-beta d6, by time per move; window d vs center d+1 | `budget` | `budget*.csv`, `budget_confirm.png` |
| Accuracy on [connect4-pons-eval](https://huggingface.co/datasets/davidquarel/connect4-pons-eval) solver-labeled positions | `accuracy --download` once, then `accuracy` (`--positions draw`) | `accuracy.csv`, `accuracy_draws.csv` |
| Disagreements: how window's edge over center builds up in a game | `disagreements --openings 150` | `disagreements.csv` |
| Lost games: first cause of every loss, stacked-threat counts | `losses` | `losses_summary.csv`, `stacked_threats.csv` |
| Timing: every agent on its own. Run it with nothing else running | `timing` | `timing.csv` |
| Equal time: alpha-beta vs MCTS with matching time per move | `equal_time` | `equal_time.csv` |

### Results

Scores: win = 1, draw = 0.5, loss = 0, so 0.5 is even. Games are on the held-out openings 51–150 (200 per matchup) unless noted. Times are from `timing.csv` (one agent at a time, Apple M1 Pro, Python 3.11).

**Equal time per move** (`equal_time.csv`): alpha-beta wins short moves, the two are even at about 0.07 s, and MCTS with greedy rollouts is ahead at 0.7 s.

| Time per move | Alpha-beta | MCTS, random rollouts | MCTS, greedy rollouts |
|---|---|---|---|
| 0.001 s | depth 4 | 0.115 | 0.03 |
| 0.008 s | depth 6 | 0.358 | 0.298 |
| 0.07 s | depth 8 | 0.478 | 0.495 |
| 0.7 s | depth 10 | 0.555 (CI 0.50–0.61) | 0.625 (CI 0.56–0.69) |

**Evaluation**: window beats center 0.66–0.73 at every depth from 2 to 8, and still 0.64–0.69 when center searches one ply deeper. Center's first different move does not decide the game; window's edge builds up over about six of them (`disagreements.png`).

**Improvement rounds**: the stacked-threat bonus did not beat window (0.47 at depth 4, 0.545 at depth 6). Greedy rollouts beat random rollouts at 1,000 simulations (0.715), and at equal time from about 0.07 s per move (0.585 at 0.07 s, 0.605 at 0.7 s).

**Accuracy** (5,837 won positions; a random move keeps the win 37% of the time): alpha-beta d2/d4/d6/d8 with window 0.88/0.91/0.91/0.92, with center d2/d4/d6 0.82/0.86/0.88; MCTS 100/1,000/10,000 0.85/0.92/0.93; MCTS 1,000 with greedy rollouts 0.94. On the 868 drawn positions (`accuracy_draws.csv`) the best agents keep the draw about 80% of the time.

**Lost games** (round robin): alpha-beta never missed a win, missed a block or moved under a threat; MCTS 1,000 did in 14 of its 118 losses. Every other loss started with a double threat (48), a stacked threat (106) or no safe move (120).

**Pruning** (20 positions): alpha-beta returned the same value as minimax everywhere at depths 1–6, and searched 21× fewer nodes at depth 6 (5,609 against 117,350).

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
  experiments/       one script per experiment (see the table above)
data/openings.json   200 saved 4-ply openings (1–50 for development, 51–150 held out)
results/             CSVs and figures; tuning_log.md and rollout_log.md record the improvement rounds
tests/               engine, bitboard, sanity positions, alpha-beta == minimax
```

## Adding an agent

1. Subclass `Agent` in `connect4/agents/`, implement `get_move(board, player)`, and do `self.nodes += 1` for every board you examine.
2. Add one line to `AGENTS` in `connect4/agents/__init__.py`.

It then works in `play.py`, `tournament.py` and the experiments.
