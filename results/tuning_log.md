# Tuned evaluation: tuning log

Each row: alpha-beta, tuned vs window, score of tuned with 95% CI. Rows v1–v2b:
openings 1–50 × 2 sides = 100 games. Confirmation row: openings 51–150 * 2 sides = 200 games.
Rule from the milestone: keep a change only if the CI is above 0.5 at depth 4 or 6.

| Version | Change | Depth 4 | Depth 6 | Kept? |
|---|---|---|---|---|
| v1 | Allis parity only (milestone) | 0.47 (0.38–0.55) | 0.49 (0.40–0.58) | baseline |
| v2a | + stacked threat bonus = 20 | 0.495 (0.41–0.58) | 0.57 (0.47–0.67) | no, CI includes 0.5 |
| v2b | stacked threat bonus = 50 | 0.515 (0.43–0.60) | 0.58 (0.48–0.68) | no, CI includes 0.5 |
| v2b, confirmation | stacked = 50, openings 51–150 (200 games) | 0.47 (0.41–0.53) | 0.545 (0.48–0.61) | no: not better than window on new openings (negative result) |

**Decision:** no version beats window. Following the milestone plan, we report this as a
negative result. Stacked threats seem too rare to change many games; the bonus helps slightly
at depth 6 on both sets of openings but not significantly.

## Evaluation rerun with version 2 (12/10)

`python3 -m connect4.experiments.evaluation` with the stacked bonus of 50 (openings 1–50, 100 games per cell).
Window vs center is unchanged. Tuned vs window: depth 2 0.505 (0.41–0.60), depth 4 0.515 (0.43–0.60),
depth 6 0.58 (0.48–0.68), depth 8 0.56 (0.47–0.65). Every CI includes 0.5, so the decision above stands.

## Final numbers (12/15)

The final report uses the rerun of every round from tag `final-runs` on one laptop: `improvements.csv`.
The scores are the same as above. Version 1 and the bonus of 20 were also played on openings 51–150, and
neither beat window there.

Correction: stacked threats are not rare. In the tuned vs window games one side has one in 18–24% of the
positions (`stacked_threats.csv`), and they started 106 of the 288 round-robin losses (`losses_summary.csv`).
