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

## Notes

- Only compare runs on the same openings: random-rollout MCTS 1,000 scored 0.27
  against depth 6 on openings 1–50, but 0.40 on openings 51–150.
- A quick 10-opening test (20 games) against random-rollout MCTS 1,000 gave 0.825;
  the full 100-game run gave 0.615, so small runs can mislead.