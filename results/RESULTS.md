# Results: walk-forward test on real NBA game logs, 2026-10-22 to 2026-12-17

- Player-game rows collected: 8,501
- Games in the test: 272
- Predictions scored: 13,070
- Tests: 18 passed in 21.13s

Lower Brier score is better. A coin flip scores 0.25.

| Scope | Predictions | Model | Recent hit-rate baseline | Coin flip | Model minus baseline (95% interval) |
|---|---|---|---|---|---|
| all | 13,070 | 0.2347 | 0.2364 | 0.2500 | -0.0036 to +0.0003 |
| player | 12,540 | 0.2346 | 0.2358 | 0.2500 | -0.0033 to +0.0008 |
| team | 530 | 0.2378 | 0.2489 | 0.2500 | -0.0165 to -0.0052 |

An interval that includes 0 means the model is not clearly better than the baseline.

## Calibration

| Predicted range | Predictions | Average predicted | Actual rate |
|---|---|---|---|
| (0.0, 0.3] | 1,930 | 0.223 | 0.284 |
| (0.3, 0.4] | 2,647 | 0.354 | 0.336 |
| (0.4, 0.5] | 3,726 | 0.451 | 0.423 |
| (0.5, 0.6] | 3,234 | 0.546 | 0.483 |
| (0.6, 0.7] | 1,246 | 0.637 | 0.558 |
| (0.7, 1.0] | 140 | 0.724 | 0.650 |

## By stat

| Entity | Stat | Predictions | Model | Baseline |
|---|---|---|---|---|
| player | assists | 3,135 | 0.2392 | 0.2394 |
| player | points | 3,135 | 0.2466 | 0.2502 |
| player | rebounds | 3,135 | 0.2338 | 0.2384 |
| player | threes | 3,135 | 0.2188 | 0.2153 |
| team | points | 530 | 0.2378 | 0.2489 |
