"""Write results/ML_RESULTS.md from results/ml_report.json. Every number comes from that file."""
import json
from pathlib import Path

R = Path(__file__).parent / "results"
r = json.loads((R / "ml_report.json").read_text())
name = lambda m: m.replace("_", " ")
ch = r["chosen_before_test"]
L = [f"# Machine learning results: {r['test_dates'][0]} to {r['test_dates'][1]}", "",
     f"- Player-game rows collected: {r['player_game_rows']:,} from {r['games_collected']:,} games",
     f"- Examples to train / tune / calibrate: {r['rows']['train']:,} / {r['rows']['tune']:,} / {r['rows']['calibrate']:,}",
     f"- Test: {r['rows']['test']:,} predictions, {r['test_games']:,} games, {r['test_players']:,} players, scored once",
     f"- Features: {r['features']}, all known before tipoff",
     f"- Model chosen before the test: {name(ch)}", "",
     "| Method | Brier | Log loss | AUC | Calibration error | Chosen model minus this, Brier (95% interval) |",
     "|---|---|---|---|---|---|"]
for m, v in r["methods"].items():
    ci = v.get("chosen_minus_this_95ci")
    L.append(f"| {name(m)} | {v['brier']:.4f} | {v['log_loss']:.4f} | {v['auc']:.3f} | {v['calibration_error']:.3f} | "
             + (f"{ci[0]:+.4f} to {ci[1]:+.4f} |" if ci else "chosen |"))
L += ["", "Lower is better for Brier, log loss and calibration error. Higher is better for AUC, where 0.5 is a coin flip.",
      "An interval that includes 0 is a tie.", "", "## Brier score by stat", "",
      "| Stat | Predictions | " + " | ".join(name(m) for m in r["methods"]) + " |", "|---" * (len(r["methods"]) + 2) + "|"]
for s, v in r["by_stat"].items():
    L.append(f"| {s} | {v['n']:,} | " + " | ".join(f"{v[m]:.4f}" for m in r["methods"]) + " |")
L += ["", "## Calibration of the chosen model", "", "| Predicted range | Predictions | Average predicted | Actual rate |", "|---|---|---|---|"]
L += [f"| {c['range']} | {c['n']:,} | {c['predicted']:.3f} | {c['actual']:.3f} |" for c in r["calibration"]]
L += ["", "## Features the model relies on most", "", "Increase in test log loss when a feature is shuffled.", "",
      "| Feature | Increase |", "|---|---|"]
L += [f"| {f['feature']} | {f['log_loss_increase']:.4f} |" for f in r["top_features"]]
(R / "ML_RESULTS.md").write_text("\n".join(L) + "\n")
print("wrote results/ML_RESULTS.md")
