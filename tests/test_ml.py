import numpy as np
import pandas as pd
import pytest

from nbaprob import backtest, data, features, forecast, ml, synthetic

CUTS = {"tune": "2026-11-25", "calibrate": "2026-12-05", "test": "2026-12-15"}


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "logs.csv"
    synthetic.make().to_csv(path, index=False)
    return data.load(path)


@pytest.fixture(scope="module")
def table(logs):
    return features.build(logs)


@pytest.fixture(scope="module")
def bundle(table):
    return ml.fit(table, CUTS, ml.LOGIT_GRID[:2], ml.GBM_GRID[:2])


def test_changing_a_game_does_not_change_its_own_or_earlier_features(logs, table):
    cut = logs["tipoff"].quantile(0.8)
    changed = logs.copy()
    changed.loc[changed["tipoff"] >= cut, ["points", "rebounds", "assists", "threes", "minutes"]] = 48
    again = features.build(changed)
    k = ["player", "game_id", "stat"]
    first = logs.loc[logs["tipoff"] >= cut, "tipoff"].min()
    a = table[pd.to_datetime(table["tipoff"], utc=True) <= first].set_index(k)[ml.FEATURES + ["p_formula"]].sort_index()
    b = again[pd.to_datetime(again["tipoff"], utc=True) <= first].set_index(k)[ml.FEATURES + ["p_formula"]].sort_index()
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b)


def test_formula_matches_the_original_backtest(logs, table):
    old = backtest.run(logs)
    old = old[old["entity"] == "player"].set_index(["key", "game_id", "stat"])["p_model"].sort_index()
    new = table.set_index(["player", "game_id", "stat"])["p_formula"].sort_index()
    assert len(old) == len(new)
    assert np.allclose(old.to_numpy(), new.to_numpy())


def test_split_is_in_date_order_with_no_shared_games(table):
    parts = ml.split(table, CUTS)
    assert sum(map(len, parts)) == len(table) and all(len(p) for p in parts)
    for a, b in zip(parts, parts[1:]):
        assert a["tipoff"].max() < b["tipoff"].min()
        assert not set(a["game_id"]) & set(b["game_id"])


def test_test_outcomes_never_reach_the_fit(table, bundle):
    flipped = table.copy()
    late = pd.to_datetime(flipped["tipoff"], utc=True) >= pd.Timestamp(CUTS["test"], tz="UTC")
    flipped.loc[late, "outcome"] = 1 - flipped.loc[late, "outcome"]
    other = ml.fit(flipped, CUTS, ml.LOGIT_GRID[:2], ml.GBM_GRID[:2])
    x = table[ml.FEATURES].tail(200)
    for name in bundle["models"]:
        assert np.allclose(bundle["models"][name].predict(x), other["models"][name].predict(x))
    assert bundle["chosen"] == other["chosen"]


def test_models_learn_a_planted_signal(table):
    t = table.copy()
    rng = np.random.default_rng(0)
    t["outcome"] = (rng.random(len(t)) < np.where(t["min_last"] > t["min_last"].median(), 0.8, 0.2)).astype(int)
    b = ml.fit(t, CUTS, ml.LOGIT_GRID[1:3], ml.GBM_GRID[:2])
    s = ml.score(b, t)
    assert np.mean((s["gradient_boosting"] - s["outcome"]) ** 2) < 0.19


def test_outcome_and_labels_are_not_features():
    assert not {"outcome", "p_formula", "points", "minutes", "game_id"} & set(ml.FEATURES)


def test_report_has_every_method_and_valid_probabilities(table, bundle):
    s = ml.score(bundle, table)
    r = ml.report(bundle, table, s)
    assert set(r["methods"]) == set(ml.METHODS)
    assert s[ml.METHODS].apply(lambda c: c.between(0, 1).all()).all()


def test_forecast_matches_the_score_of_the_same_real_game(logs, table, bundle):
    """Forecasting a past game before tipoff must give the same probabilities the test gave it."""
    g = logs[logs["tipoff"] == logs["tipoff"].max()]
    g = g[g["game_id"] == g["game_id"].iloc[0]]
    home, away = g.loc[g["home"] == 1, "team"].iloc[0], g.loc[g["home"] == 0, "team"].iloc[0]
    out = forecast.forecast(bundle, logs, home, away, g["tipoff"].iloc[0]).set_index(["player", "stat"])
    want = table[table["game_id"] == g["game_id"].iloc[0]].set_index(["player", "stat"])
    want = pd.Series(bundle["models"][bundle["chosen"]].predict(want[ml.FEATURES]), index=want.index)
    assert set(out.index) == set(want.index)
    assert np.allclose(out["probability"], want.loc[out.index], atol=0.001)
    assert out["probability"].between(0, 1).all()
