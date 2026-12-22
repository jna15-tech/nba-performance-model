# Machine learning results: 2026-10-20 to 2026-12-21

- Player-game rows collected: 36,241 from 1,666 games
- Examples to train / tune / calibrate: 30,304 / 12,572 / 13,392
- Test: 23,128 predictions, 435 games, 328 players, scored once
- Features: 25, all known before tipoff
- Model chosen before the test: gradient boosting

| Method | Brier | Log loss | AUC | Calibration error | Chosen model minus this, Brier (95% interval) |
|---|---|---|---|---|---|
| gradient boosting | 0.2227 | 0.6349 | 0.635 | 0.019 | chosen |
| logistic regression | 0.2236 | 0.6379 | 0.632 | 0.023 | -0.0014 to -0.0006 |
| formula | 0.2288 | 0.6521 | 0.619 | 0.055 | -0.0071 to -0.0052 |
| recent hit rate | 0.2300 | 0.6511 | 0.581 | 0.023 | -0.0084 to -0.0062 |
| base rate | 0.2340 | 0.6607 | 0.545 | 0.023 | -0.0127 to -0.0101 |

Lower is better for Brier, log loss and calibration error. Higher is better for AUC, where 0.5 is a coin flip.
An interval that includes 0 is a tie.

## Brier score by stat

| Stat | Predictions | gradient boosting | logistic regression | formula | recent hit rate | base rate |
|---|---|---|---|---|---|---|
| assists | 5,782 | 0.2240 | 0.2245 | 0.2307 | 0.2324 | 0.2349 |
| points | 5,782 | 0.2363 | 0.2380 | 0.2420 | 0.2452 | 0.2457 |
| rebounds | 5,782 | 0.2258 | 0.2263 | 0.2306 | 0.2340 | 0.2383 |
| threes | 5,782 | 0.2045 | 0.2056 | 0.2119 | 0.2083 | 0.2171 |

## Calibration of the chosen model

| Predicted range | Predictions | Average predicted | Actual rate |
|---|---|---|---|
| (0.020999999999999998, 0.264] | 2,313 | 0.199 | 0.179 |
| (0.264, 0.306] | 2,313 | 0.287 | 0.262 |
| (0.306, 0.339] | 2,313 | 0.322 | 0.309 |
| (0.339, 0.368] | 2,312 | 0.353 | 0.327 |
| (0.368, 0.396] | 2,313 | 0.382 | 0.364 |
| (0.396, 0.422] | 2,313 | 0.409 | 0.380 |
| (0.422, 0.453] | 2,312 | 0.437 | 0.423 |
| (0.453, 0.49] | 2,313 | 0.471 | 0.467 |
| (0.49, 0.538] | 2,313 | 0.513 | 0.496 |
| (0.538, 0.733] | 2,313 | 0.585 | 0.565 |

## Features the model relies on most

Increase in test log loss when a feature is shuffled.

| Feature | Increase |
|---|---|
| line_z | 0.0110 |
| avg15_minus_line | 0.0073 |
| min_last | 0.0023 |
| min_trend | 0.0022 |
| rest_days | 0.0014 |
| opp_ratio | 0.0013 |
| is_threes | 0.0009 |
| avg_ewm | 0.0008 |
| per_min_15 | 0.0007 |
| min_sd | 0.0004 |
