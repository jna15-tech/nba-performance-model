# NBA performance prediction model

**End goal.** Before an NBA game starts, tell an analyst which players are likely to beat their normal output,
with probabilities that can be trusted.

**What it produces.** One table per game. Each row is a player and a stat, with the player's typical line and the
probability that he beats it, ranked from most to least likely.

**Does it work?** Yes, by a modest margin. Trained on the 2025-26 season and scored once on 23,128 predictions from
2026-27, it beat a hand-set formula, a recent hit rate and a base rate.

## Sample output

Denver at LA Clippers, December 21, 2026. The model saw only earlier games. The last column was added afterwards.
These are the three highest and three lowest of 52 rows.

| Team | Player | Stat | Typical line | Recent average | Probability | What happened |
|---|---|---|---|---|---|---|
| LAC | Max Strus | points | 5.5 | 7.7 | 69.9% | 5, under |
| DEN | Jamal Murray | assists | 4.5 | 5.3 | 65.1% | 5, over |
| LAC | Brook Lopez | points | 9.5 | 12.3 | 61.1% | 12, over |
| LAC | Brandon Ingram | threes | 2.5 | 1.5 | 20.4% | 1, under |
| DEN | Aaron Gordon | threes | 1.5 | 0.7 | 16.0% | 0, under |
| DEN | DeMar DeRozan | threes | 0.5 | 0.1 | 15.4% | 0, under |

The top pick missed. A 70% estimate should miss about 3 times in 10, so one game proves nothing.
The test below uses 435 games.

## Results

| Method | Brier score (lower is better) | Calibration error |
|---|---|---|
| **Gradient boosting** | **0.2227** | **1.9%** |
| Logistic regression | 0.2236 | 2.3% |
| Hand-set formula | 0.2288 | 5.5% |
| Recent hit rate | 0.2300 | 2.3% |
| Training base rate | 0.2340 | 2.3% |

![Predicted probability against how often it happened](docs/calibration.png)

Full tables: [ML_RESULTS.md](results/ML_RESULTS.md). Method and limits: [model card](docs/model-card.md),
[test plan](docs/test-plan.md) written before the test, and a [NIST AI RMF self-review](docs/ai-rmf-mapping.md).

## Quickstart

```bash
bash run_ml.sh      # collects two seasons (about 15 minutes), runs the tests, trains, writes the results

source .venv/bin/activate && export PYTHONPATH=src
python -m nbaprob forecast --data-dir data/games --home LAC --away DEN --tipoff 2026-12-21T22:30
```

Needs Python 3.11 or newer and internet access for the collection step. `python -m pytest -q` runs the 18 tests on
synthetic data in under a minute.

## How it works

```
public box scores -> 25 pre-game features -> gradient boosting -> calibration -> ranked table
```

## Machine learning

- **Question.** Will this player beat his typical output (the median of his last 15 games) in this stat? Yes or no.
- **Features.** 25 values known before tipoff: recent averages and spread, minutes trend, rest, schedule load,
  opponent strength, home or away. Tests check that changing later games cannot change earlier features.
- **Models.** Logistic regression (4 settings) and gradient boosting (16 settings), in scikit-learn.
- **Order.** Train, tune, calibrate and test blocks follow the calendar. The test season is scored once.
- **Calibration.** Platt scaling, fitted on games after the training block.

## Hand-set formula (the baseline to beat)

1. **Projection.** Exponentially weighted mean and spread of the last 15 games. Weights halve every 5 games.
2. **Opponent adjustment.** Scale the projection by how much the opponent allowed in its last 15 games
   compared with the league average. Half the effect is applied and the factor is capped at 0.85 to 1.20.
3. **Probability.** A normal model gives P(stat > line). Count stats (rebounds, assists, threes) use a
   continuity correction.
4. **Filters.** At least 8 prior games. Players must average 20 or more minutes.

Stats: points, rebounds, assists, threes. Team scoring uses team points.

## How the formula is tested

The test replays every game in order. Each estimate uses only games played before it.
The line for each test question is the median of the window, placed on a .5 value, so the question is
"will he beat his typical output?". `tests/` checks that changing a later game does not change earlier predictions.

Formula results are in [RESULTS.md](results/RESULTS.md). Baselines: the share of recent games above the same line, and a coin flip.
Metrics: Brier score, log loss, a calibration table, and a 95% interval for the Brier difference
from resampling whole games.

## Limits

- Short windows are noisy. Treat each probability as one input to a decision.
- No injury or lineup data. A teammate being out is not modeled.
- The formula has no pace, venue, rest or minutes projection. The trained models use rest, minutes and home or away.
- Lines are typical-output lines, not lines set by anyone else, so results say nothing about other uses.

## Data

`collect.py` reads ESPN's public site API. ESPN publishes no documentation or terms for it.
Check their terms before reusing or sharing the data, and keep request volume low.
Any CSV with the columns in `src/nbaprob/data.py` works in place of the collector.
The tests use synthetic data from `src/nbaprob/synthetic.py`. No result here comes from synthetic data.

## How this was built

I used an AI assistant (Claude, from Anthropic) to help write and restructure the code and tests in a chat
session on 2026-12-18, starting from an earlier private project of mine. The numbers in `results/` come
from running this code on real collected games.
Claude also wrote the machine learning code, tests and documents on 2026-12-22 at my direction.
