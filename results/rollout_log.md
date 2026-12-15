# MCTS rollouts: greedy vs random

Greedy rollout = win now, else block, else random. Score = score of the first-named agent,
with 95% CI over opening pairs. Times are average seconds per move (first / second agent).

## 1. Tuning runs: openings 1–50 × 2 sides = 100 games

| Greedy-rollout MCTS 1,000 vs | Score | 95% CI | Time per move | Result |
|---|---|---|---|---|
| Random-rollout MCTS 1,000 (equal simulations) | 0.615 | 0.52–0.71 | 0.046 s / 0.012 s | greedy better |
| Random-rollout MCTS 3,000 | 0.575 | 0.48–0.67 | 0.046 s / 0.037 s | not significant |
| Random-rollout MCTS 4,000 (equal time) | 0.535 | 0.45–0.63 | 0.046 s / 0.050 s | about even |
| Alpha-beta depth 4 | 0.56 | 0.47–0.65 | 0.045 s / 0.001 s | not significant |
| Alpha-beta depth 6 | 0.52 | 0.42–0.62 | 0.044 s / 0.012 s | not significant |

## 2. Confirmation runs: openings 51–150 × 2 sides = 200 games

| Greedy-rollout MCTS 1,000 vs | Score | 95% CI | Time per move | Result |
|---|---|---|---|---|
| Random-rollout MCTS 1,000 (equal simulations) | 0.715 | 0.66–0.77 | 0.048 s / 0.012 s | greedy better, confirmed |
| Random-rollout MCTS 4,000 (equal time) | 0.51 | 0.45–0.57 | 0.051 s / 0.054 s | even, confirmed |
| Alpha-beta depth 4 | 0.598 | 0.54–0.66 | 0.048 s / 0.001 s | greedy MCTS better |
| Alpha-beta depth 6 | 0.48 | 0.42–0.54 | 0.050 s / 0.016 s | even |

## 3. Baseline on the same openings: openings 51–150 × 2 sides = 200 games

| Random-rollout MCTS 1,000 vs | Score | 95% CI | Time per move | Gain from greedy rollouts |
|---|---|---|---|---|
| Alpha-beta depth 4 | 0.445 | 0.38–0.51 | 0.012 s / 0.001 s | +0.15 (0.445 → 0.598) |
| Alpha-beta depth 6 | 0.40 | 0.33–0.47 | 0.012 s / 0.014 s | +0.08 (0.40 → 0.48) |

## 4. Simulations experiment with greedy rollouts: openings 1–50 × 2 sides = 100 games per cell

MCTS (greedy rollouts) against alpha-beta (window evaluation), compared with random rollouts
from the milestone's Table 3 on the same openings. Each cell: random → greedy score of MCTS.
Full results in `results/simulations_greedy.csv` and `results/simulations_greedy.png`.

| Simulations | vs depth 2 | vs depth 4 | vs depth 6 | vs depth 8 |
|---|---|---|---|---|
| 100 | 0.24 → 0.345 | 0.12 → 0.20 | 0.07 → 0.11 | 0.09 → 0.14 |
| 300 | 0.35 → 0.555 | 0.28 → 0.41 | 0.25 → 0.27 | 0.16 → 0.30 |
| 1,000 | 0.47 → 0.71 | 0.42 → 0.56 | 0.27 → 0.52 | 0.26 → 0.46 |
| 3,000 | 0.67 → 0.75 | 0.65 → 0.61 | 0.45 → 0.54 | 0.39 → 0.505 |
| 10,000 | 0.68 → 0.785 | 0.71 → 0.76 | 0.51 → 0.64 | 0.44 → 0.56 |

Average time per move (greedy rollouts): 100 sims ≈ 0.008 s, 300 ≈ 0.02 s, 1,000 ≈ 0.055 s,
3,000 ≈ 0.16 s, 10,000 ≈ 0.5 s. Alpha-beta: depth 4 ≈ 0.0015 s, depth 6 ≈ 0.017 s, depth 8 ≈ 0.2 s.

- At equal simulations, greedy rollouts score higher in 19 of 20 cells.
- Greedy MCTS 10,000 beats depth 6 (0.64, CI 0.55–0.73); random rollouts never did.
- Depth 8 is still not clearly beaten: 0.56 (CI 0.46–0.66) at 10,000 simulations.
- At about equal time the gain mostly disappears: against depth 6, random 1,000 and greedy 300
  both score 0.27; against depth 8, random 10,000 scores 0.44 and greedy 3,000 scores 0.505
  (not significant).

## Notes

- Only compare runs on the same openings: random-rollout MCTS 1,000 scored 0.27
  against depth 6 on openings 1–50, but 0.40 on openings 51–150.
- A quick 10-opening test (20 games) against random-rollout MCTS 1,000 gave 0.825;
  the full 100-game run gave 0.615, so small runs can mislead.

## Final numbers (12/15)

The final report uses the rerun from tag `final-runs` on one laptop (`improvements.csv`,
`simulations_greedy.csv`, `simulations_greedy_confirm.csv`). The scores are the same as above. The times above
came from two laptops and include contention between parallel games. `timing.csv` has the times measured with
one agent running at a time, and `equal_time.csv` has matches where both agents take the same time per move.
