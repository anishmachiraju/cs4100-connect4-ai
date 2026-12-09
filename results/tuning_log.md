# Tuned evaluation: tuning log

Each row: alpha-beta, tuned vs window, 50 openings × 2 sides = 100 games,
score of tuned with 95% CI. Rule from the milestone: keep a change only if
the CI is above 0.5 at depth 4 or 6.

| Version | Change | Depth 4 | Depth 6 | Kept? |
|---|---|---|---|---|
| v1 | Allis parity only (milestone) | 0.47 (0.38–0.55) | 0.49 (0.40–0.58) | baseline |
| v2a | + stacked threat bonus = 20 | 0.495 (0.41–0.58) | 0.57 (0.47–0.67) | no, CI includes 0.5 |
| v2b | stacked threat bonus = 50 | 0.515 (0.43–0.60) | 0.58 (0.48–0.68) | no, CI includes 0.5 |