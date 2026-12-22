import numpy as np
import pandas as pd
import pytest

from nbaprob import backtest, collect, data, model, query, synthetic


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "logs.csv"
    synthetic.make().to_csv(path, index=False)
    return data.load(path)


def test_projection_weights_recent_games_more():
    mean, _ = model.projection([10, 10, 10, 30], half_life=2)
    assert mean > np.mean([10, 10, 10, 30])


def test_probability_bounds_and_direction():
    lo = model.p_over(20, 5, 10.5, False)
    hi = model.p_over(20, 5, 30.5, False)
    assert 0 < hi < 0.5 < lo < 1


def test_count_stat_continuity_correction():
    assert model.p_over(4, 2, 4.0, True) < model.p_over(4, 2, 4.0, False)


def test_opponent_factor_is_clipped_and_neutral_without_data():
    assert model.opponent_factor(float("nan"), 100, 0.5, (0.85, 1.2)) == 1.0
    assert model.opponent_factor(400, 100, 0.5, (0.85, 1.2)) == 1.2
    assert model.opponent_factor(10, 100, 0.5, (0.85, 1.2)) == 0.85


def test_loader_adds_opponent_and_rejects_bad_files(tmp_path, logs):
    assert set(logs["opponent"]) <= set(synthetic.TEAMS)
    assert (logs["opponent"] != logs["team"]).all()
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"game_id": ["1"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        data.load(bad)


def test_defense_table_uses_only_earlier_games(logs):
    tg = data.team_games(logs)
    d = data.defense_table(tg)
    first_day = logs["tipoff"].min()
    first_games = set(logs[logs["tipoff"] == first_day]["game_id"])
    sub = d[d["game_id"].isin(first_games)]
    assert sub["allowed_points"].isna().all()   # nothing earlier exists, so no value, no leakage


def test_backtest_has_no_lookahead(logs):
    # Make the last game of one player absurd. Predictions for earlier games must not change.
    res1 = backtest.run(logs, stats=["points"])
    changed = logs.copy()
    last = changed.sort_values("tipoff").groupby("player").tail(1).index
    changed.loc[last, "points"] = 99
    res2 = backtest.run(changed, stats=["points"])
    key = ["entity", "key", "game_id", "stat"]
    m = res1.merge(res2, on=key, suffixes=("_1", "_2"))
    # The changed game is each player's last, so every earlier prediction must be identical.
    per_player_last = m.groupby("key")["game_id"].transform("last")
    before = m[m["game_id"] != per_player_last]
    assert np.allclose(before["p_model_1"], before["p_model_2"])


def test_backtest_summary_is_sane(logs):
    res = backtest.run(logs)
    s = backtest.summarize(res)
    assert s["predictions"] == len(res) > 500
    assert 0.15 < s["all"]["brier_model"] < 0.35
    assert s["all"]["brier_coin_flip"] == pytest.approx(0.25)
    lo, hi = s["all"]["brier_diff_model_minus_baseline_95ci"]
    assert lo <= hi


def test_player_and_team_queries(logs):
    row = logs.groupby("player").agg(m=("minutes", "mean"), team=("team", "first")).sort_values("m").iloc[-1]
    name = row.name
    out = query.player(logs, name, "points", 10.5, opponent="BBB" if row["team"] != "BBB" else "CCC")
    assert 0 <= out["probability_over"] <= 1 and out["games_used"] <= 15
    t = query.team(logs, "AAA", 100.5, opponent="BBB")
    assert 0 <= t["probability_over"] <= 1
    assert "error" in query.player(logs, "Nobody Here", "points", 10.5)


def test_parse_boxscore_skips_players_who_did_not_play():
    keys = ["minutes", "fieldGoalsMade-fieldGoalsAttempted",
            "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "rebounds", "assists", "points"]
    summary = {"header": {"id": "g1", "competitions": [{"date": "2026-11-01T23:30Z"}]},
               "boxscore": {"players": [{"team": {"abbreviation": "BOS"}, "statistics": [{"keys": keys, "athletes": [
                   {"athlete": {"displayName": "Test Guard"}, "stats": ["34", "8-17", "3-8", "5", "6", "24"]},
                   {"athlete": {"displayName": "DNP Guy"}, "didNotPlay": True, "stats": []}]}]}]}}
    rows = collect.parse_boxscore(summary)
    assert len(rows) == 1 and rows[0][2] == "Test Guard" and rows[0][5:9] == [24.0, 5.0, 6.0, 3.0]
