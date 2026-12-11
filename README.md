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

Search agents convert the NumPy board to a bitboard (`connect4/bitboard.py`) once per move. That makes alpha-beta at depth 8 about 0.4 s per move and MCTS about 25 µs per simulation. `tests/test_bitboard.py` checks the bitboard against `game.py` on 300 random games.

## Experiments

Each script writes per-game CSVs, a summary CSV and a figure to `results/` (`--name` changes the file names for `simulations` and `accuracy`). All games start from the shared openings in `data/openings.json`, each played twice with sides swapped. 95% confidence intervals are computed over opening pairs. Pass `--help` for smaller runs. `tournament`, `experiments.evaluation` and `experiments.simulations` take `--openings 100 --start 50` to run on openings 51–150, which were held back for confirmation runs. `experiments.simulations` also takes `--rollout greedy`.

| Experiment | Command | Status |
|---|---|---|
| Pruning: nodes and time, minimax vs alpha-beta (± ordering), plus the correctness check | `python3 -m connect4.experiments.pruning` | **done** |
| First tournament: round-robin of random, greedy, alpha-beta d4/d6, MCTS 1,000 | `python3 -m connect4.experiments.round_robin` | **done** |
| Evaluation: center vs window vs tuned at depths 2, 4, 6, 8 | `python3 -m connect4.experiments.evaluation` | **done** (rerun with tuned version 2) |
| Simulations: MCTS 100–10,000 sims vs alpha-beta depths 2–8 | `python3 -m connect4.experiments.simulations` | **done** |
| Accuracy: moves on [connect4-pons-eval](https://huggingface.co/datasets/davidquarel/connect4-pons-eval) solver-labeled positions | `python3 -m connect4.experiments.accuracy --download`, then without `--download` | **done** |
| Accuracy for the final agents: tuned d2/d4/d6, window d8, MCTS 10,000, greedy-rollout MCTS 1,000 | `python3 -m connect4.experiments.accuracy --name accuracy_final --agents ...` | **done** (`results/accuracy_final.csv`) |
| Simulations on the held-back openings 51–150 (random rollouts) | `python3 -m connect4.experiments.simulations --openings 100 --start 50 --name simulations_confirm` | **done** |
| Budget: every approach against alpha-beta d6, plotted against time per move; window d vs center d+1 | `python3 -m connect4.experiments.budget` | **done** (`results/budget.png`) |
| Lost-game analysis: first mistake or horizon loss in every lost game; stacked-threat counts | `python3 -m connect4.experiments.losses` | **done** (`results/losses_summary.csv`) |
| Improvement round 1: stacked-threat bonus in `tuned`, then confirmation on openings 51–150 | `python3 -m connect4.experiments.evaluation --depths 4 6` | **done** (negative result, `results/tuning_log.md`) |
| Improvement round 2: greedy MCTS rollouts, then confirmation on openings 51–150 and the full Simulations grid | `python3 -m connect4.experiments.simulations --rollout greedy` | **done** (`results/rollout_log.md`) |

### Results

**Pruning** (20 positions, window evaluation): alpha-beta returned the same root value as minimax on every position at depths 1–6, and the same move with center-first ordering. Mean nodes per move:

| Depth | Minimax | Alpha-beta, left-to-right | Alpha-beta, center-first |
|---|---|---|---|
| 4 | 2,613 | 722 | 378 |
| 6 | 117,350 | 12,863 | 5,609 |
| 8 | – | 209,168 | 89,711 |

Minimax grows by about 6.7× per ply, close to the branching factor of 7. Center-first alpha-beta grows by about 3.3–4.5× (alternating between odd and even depths), so at depth 6 it searches 21× fewer nodes than minimax.

**First tournament** (100 games per pair): mean score against the field was alpha-beta d6 0.834, alpha-beta d4 0.718, MCTS 1,000 0.691, greedy 0.235, random 0.022. Alpha-beta d4 vs MCTS 1,000 was 0.565 (95% CI 0.47–0.66), so too close to call yet.

**Evaluation** (100 games per cell): window beat center 0.65–0.69 at every depth from 2 to 8, so the gap does not shrink with depth in games. The first tuned version (odd/even threats only) vs window was 0.49, 0.47, 0.49 and 0.59 (CI 0.50–0.67) at depths 2, 4, 6 and 8.

**Simulations** (100 games per cell): MCTS 3,000 beats alpha-beta d2 and d4, and MCTS 10,000 is even with d6 (0.51), but needs about 10× the time per move. At roughly equal time per move, MCTS scores 0.12 vs d4, 0.27 vs d6 and 0.44 vs d8.

**Accuracy** (5,837 solver-labeled winning positions; a random move keeps the win 37% of the time): alpha-beta d2/d4/d6 with window 0.88/0.91/0.91, with center 0.82/0.86/0.88; MCTS 100/300/1,000/3,000 0.85/0.89/0.92/0.93. Every agent is weakest in the opening (plies 2–12).

**Accuracy, final agents**: tuned d2/d4/d6 0.89/0.92/0.92, window d8 0.92, MCTS 10,000 0.93, greedy-rollout MCTS 1,000 0.94 (the most accurate agent).

**Simulations on openings 51–150** (random rollouts, 200 games per cell): MCTS 10,000 beats d6 (0.58, CI 0.52–0.65) and is even with d8 (0.55, CI 0.49–0.61) at about the same time per move. At smaller matched budgets alpha-beta still wins (MCTS 100 vs d4 0.12, MCTS 1,000 vs d6 0.40).

**Budget** (`results/budget.png`, every approach against alpha-beta d6): at up to about 0.02 s per move alpha-beta with window is clearly strongest; around 0.1–0.15 s per move window d8 (0.555), random MCTS 10,000 (0.51) and greedy MCTS 3,000 (0.54) are even. Center at depth 8 (0.355) is weaker than window at depth 6 while taking more time, and window at depth d beats center at depth d+1 (0.665, 0.615, 0.665 for d = 2, 4, 6).

**Lost games** (`results/losses_summary.csv`): in the round-robin, alpha-beta never missed a win, missed a block or moved under a threat; MCTS 1,000 did in 14 of its 118 losses. Every other loss started with a double threat (48), a stacked threat (106) or no safe move (120). One side has a stacked threat in about 20% of positions of the tuned vs window games (`results/stacked_threats.csv`).

**Evaluation with tuned version 2** (rerun, 100 games per cell): tuned vs window was 0.505, 0.515, 0.58 and 0.56 at depths 2, 4, 6 and 8; every CI includes 0.5.

**Tuned evaluation, round 1** (stacked-threat bonus): not better than window. On the held-back openings 51–150 (200 games) tuned scored 0.47 (CI 0.41–0.53) at depth 4 and 0.545 (CI 0.48–0.61) at depth 6, so we report it as a negative result.

**Greedy rollouts, round 2**: much stronger per simulation (0.715 against random rollouts at 1,000 simulations on openings 51–150) but about 4× slower, so even at equal time (0.51). On the same openings, greedy rollouts raise MCTS 1,000 from 0.445 to 0.598 against alpha-beta depth 4. Across the full Simulations grid, greedy MCTS 10,000 beats depth 6 (0.64, CI 0.55–0.73) but not clearly depth 8 (0.56, CI 0.46–0.66).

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
  experiments/       pruning, round_robin, evaluation, simulations, accuracy, budget, losses
data/openings.json   200 saved 4-ply openings (experiments use the first 50; 51–150 for confirmation runs)
results/             CSVs and figures; tuning_log.md and rollout_log.md record the improvement rounds
tests/               engine, bitboard, sanity positions, alpha-beta == minimax
```

## Adding an agent

1. Subclass `Agent` in `connect4/agents/`, implement `get_move(board, player)`, and do `self.nodes += 1` for every board you examine.
2. Add one line to `AGENTS` in `connect4/agents/__init__.py`.

It then works in `play.py`, `tournament.py` and the experiments.
