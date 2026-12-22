"""Write results/RESULTS.md from results/backtest.json. Every number comes from that file."""
import json
import sys
from pathlib import Path

R = Path(__file__).parent / "results"
b = json.loads((R / "backtest.json").read_text())
c = json.loads((R / "collect.json").read_text())
tests = (R / "tests.txt").read_text().strip().splitlines()[-1]
start, end = sys.argv[1], sys.argv[2]
L = [f"# Results: walk-forward test on real NBA game logs, {start} to {end}", "",
     f"- Player-game rows collected: {c['player_game_rows']:,}",
     f"- Games in the test: {b['games']:,}",
     f"- Predictions scored: {b['predictions']:,}", f"- Tests: {tests}", "",
     "Lower Brier score is better. A coin flip scores 0.25.", "",
     "| Scope | Predictions | Model | Recent hit-rate baseline | Coin flip | Model minus baseline (95% interval) |",
     "|---|---|---|---|---|---|"]
for scope in ("all", "player", "team"):
    if scope in b:
        s = b[scope]
        lo, hi = s["brier_diff_model_minus_baseline_95ci"]
        L.append(f"| {scope} | {s['n']:,} | {s['brier_model']:.4f} | {s['brier_hit_rate_baseline']:.4f} | "
                 f"{s['brier_coin_flip']:.4f} | {lo:+.4f} to {hi:+.4f} |")
L += ["", "An interval that includes 0 means the model is not clearly better than the baseline.", "",
      "## Calibration", "", "| Predicted range | Predictions | Average predicted | Actual rate |", "|---|---|---|---|"]
for r in b["calibration"]:
    L.append(f"| {r['bin']} | {int(r['n']):,} | {r['predicted']:.3f} | {r['actual']:.3f} |")
L += ["", "## By stat", "", "| Entity | Stat | Predictions | Model | Baseline |", "|---|---|---|---|---|"]
for r in b["by_stat"]:
    L.append(f"| {r['entity']} | {r['stat']} | {int(r['n']):,} | {r['brier_model']:.4f} | {r['brier_baseline']:.4f} |")
(R / "RESULTS.md").write_text("\n".join(L) + "\n")
print("wrote results/RESULTS.md")
