# Mapping to the NIST AI Risk Management Framework

This is a self-review against NIST AI RMF 1.0 (NIST AI 100-1). It is not a certification or an audit.
The framework is voluntary and use-case agnostic, so this page only says where the project's own
checks line up with it, and what it leaves out.

## Valid and reliable (trustworthiness characteristic)

| What the framework asks | What this project does | Where |
|---|---|---|
| Measure with methods and metrics suited to the purpose (Measure 1) | Brier score, log loss, calibration table | `results/RESULTS.md`, `src/nbaprob/backtest.py` |
| Test against a simple alternative | Recent hit-rate baseline and a coin flip | `src/nbaprob/backtest.py` |
| Show uncertainty in the result | 95% interval for the Brier difference, resampling whole games | `src/nbaprob/backtest.py` |
| Avoid leakage between training and test | Walk-forward replay, each estimate uses only earlier games; a test checks that changing a later game leaves earlier predictions unchanged | `tests/test_nbaprob.py`, `tests/test_ml.py` |
| Keep test data separate | Train, tune, calibrate and test blocks in date order; the test season is scored once under a written plan | `docs/test-plan.md`, `src/nbaprob/ml.py` |

Measured result on the 2026-27 test season: the trained model beats the formula and all baselines, and each
95% interval excludes zero. The gain is modest. Its predictions run about 2 points high on average.
See `results/ML_RESULTS.md`. Formula results are in `results/RESULTS.md`.

## Accountable and transparent

- The README states the goal, the method, the data source and its missing terms, and how the code was written.
- Results are reported as measured, including the ones that do not favor the model.
- Everything runs from `run_ml.sh` and `run_real.sh`, so a reviewer can reproduce the numbers.

## Documented as not measured or not covered

The Measure function asks teams to record what they did not measure and why.

- **Missing inputs.** No injury, lineup or pace data. Listed in the README limits.
- **Safe, secure and resilient.** Not assessed. The tool reads public box scores and takes no actions.
- **Privacy.** Not assessed. It uses public game statistics only.
- **Fair, with harmful bias managed.** Not assessed. The outputs are not used to decide anything about a person.
- **Explainable and interpretable.** Partly met. The formula can be traced by hand. For the trained model,
  the report ranks features by how much shuffling each one hurts. Single predictions are not explained.

## Source

NIST AI 100-1, Artificial Intelligence Risk Management Framework (AI RMF 1.0), January 2023.
https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf
