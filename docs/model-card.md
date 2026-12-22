# Model card

- **Model:** gradient boosting classifier (scikit-learn `HistGradientBoostingClassifier`) with Platt scaling.
- **End goal:** tell an analyst, before tipoff, which players are likely to beat their normal output.
- **Output:** one ranked table per game. Each row gives the probability that a player beats the median of his last 15 games in points, rebounds, assists or threes.
- **Date:** 2026-12-22.

## Intended use

A portfolio project that shows time-ordered training, testing and calibration. It is not built for real-world use
or for decisions about people.

## Data

Public NBA box scores from ESPN's site API: 36,241 player-game rows from 1,666 games. The data is not in the repository.

| Block | Dates | Examples |
|---|---|---|
| Train | to January 31, 2026 | 30,304 |
| Tune | February 1 to March 10, 2026 | 12,572 |
| Calibrate | March 11 to April 12, 2026 | 13,392 |
| Test | October 20 to December 21, 2026 | 23,128 |

A player enters after 8 prior games if he averages 20 or more minutes. One player-game gives four examples, one per stat.

## Results on the test season

| Method | Brier | Calibration error |
|---|---|---|
| Gradient boosting | 0.2227 | 1.9% |
| Logistic regression | 0.2236 | 2.3% |
| Hand-set formula | 0.2288 | 5.5% |
| Recent hit rate | 0.2300 | 2.3% |
| Training base rate | 0.2340 | 2.3% |

The 95% interval for the difference from each other method excludes zero. Full tables are in `results/ML_RESULTS.md`.

## Limits

- The gain is modest: about 2.7% lower Brier score than the formula and 0.4% lower than logistic regression.
- Predictions run about 2 points too high on average in the test season.
- No injury, lineup or pace data. A late scratch is invisible to the model.
- Trained on one season. Rookies and players in new roles have little history.
- The model answers one question, about typical output. It has not been tested on other thresholds.
