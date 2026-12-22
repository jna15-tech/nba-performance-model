# Machine learning test plan

Written on 2026-12-22, before any trained model was scored on this season's games.

1. Train on 2025-26 games through January 31, 2026. Tune on February 1 to March 10. Calibrate on March 11 to April 12.
2. Pick settings by log loss on the tuning block. Pick the final model by log loss on the calibration block.
3. Score the test season (2026-27 games through December 21, 2026) once.
4. Compare the chosen model with the hand-set formula, the recent hit rate, and the training base rate per stat.
5. Main measure: Brier score, with a 95% interval from resampling whole games. An interval that includes 0 is a tie.
6. Report the result either way.

The hand-set formula had already been scored on part of this season on 2026-12-18. Its settings were not changed after that.
