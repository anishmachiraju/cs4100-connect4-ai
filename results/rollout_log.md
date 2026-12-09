# MCTS rollouts: greedy vs random

Greedy rollout = win now, else block, else random. Each row: 50 openings × 2 sides
= 100 games, score of greedy-rollout MCTS with 95% CI over opening pairs.

| Greedy-rollout MCTS 1,000 vs | Score | 95% CI | Time per move (greedy / opponent) | Result |
|---|---|---|---|---|
| Random-rollout MCTS 1,000 (equal simulations) | 0.615 | 0.52–0.71 | 0.046 s / 0.012 s | greedy better |
| Random-rollout MCTS 3,000 | 0.575 | 0.48–0.67 | 0.046 s / 0.037 s | not significant |
| Random-rollout MCTS 4,000 (equal time) | 0.535 | 0.45–0.63 | 0.046 s / 0.050 s | about even |
| Alpha-beta depth 4 | 0.56 | 0.47–0.65 | 0.045 s / 0.001 s | not significant (random-rollout MCTS 1,000 scored 0.42) |
| Alpha-beta depth 6 | 0.52 | 0.42–0.62 | 0.044 s / 0.012 s | not significant (random-rollout MCTS 1,000 scored 0.27) |

Quick 10-opening test (20 games) against random-rollout MCTS 1,000 gave 0.825;
the full 100-game run gave 0.615, so small runs can mislead.