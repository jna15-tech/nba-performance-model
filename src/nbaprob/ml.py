"""Train, tune, calibrate and test the machine learning models.

Order of use, by date, so no later game informs an earlier step:
  train      last season up to Jan 31       fit candidate settings
  tune       Feb 1 to Mar 10                pick settings by log loss
  calibrate  Mar 11 to Apr 12               fit the calibration step, pick the final model
  test       this season                    scored once
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backtest import cluster_bootstrap_diff
from .features import FEATURES

SEED = 7
CUTS = {"tune": "2026-02-01", "calibrate": "2026-03-11", "test": "2026-08-01"}

LOGIT_GRID = [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)]
GBM_GRID = [{"learning_rate": lr, "max_leaf_nodes": l, "min_samples_leaf": m, "max_iter": n}
            for lr in (0.03, 0.06) for l in (7, 15) for m in (100, 400) for n in (100, 250)]


def make_logit(C):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def make_gbm(**kw):
    return HistGradientBoostingClassifier(random_state=SEED, l2_regularization=1.0, early_stopping=False, **kw)


def split(df, cuts=CUTS):
    a, b, c = (pd.Timestamp(cuts[k], tz="UTC") for k in ("tune", "calibrate", "test"))
    t = pd.to_datetime(df["tipoff"], utc=True)
    return df[t < a], df[(t >= a) & (t < b)], df[(t >= b) & (t < c)], df[t >= c]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrated:
    """A fitted model followed by Platt scaling fitted on later games."""

    def __init__(self, model, cal_x, cal_y):
        self.model = model
        self.platt = LogisticRegression(C=1e6).fit(_logit(model.predict_proba(cal_x)[:, 1]), cal_y)

    def predict(self, x):
        return self.platt.predict_proba(_logit(self.model.predict_proba(x)[:, 1]))[:, 1]


def fit(df, cuts=CUTS, logit_grid=LOGIT_GRID, gbm_grid=GBM_GRID):
    train, tune, cal, _ = split(df, cuts)
    both = pd.concat([train, tune])
    models, log = {}, {}
    for name, make, grid in (("logistic_regression", make_logit, logit_grid), ("gradient_boosting", make_gbm, gbm_grid)):
        scores = []
        for g in grid:
            m = make(**g).fit(train[FEATURES], train["outcome"])
            scores.append(log_loss(tune["outcome"], m.predict_proba(tune[FEATURES])[:, 1]))
        best = grid[int(np.argmin(scores))]
        m = make(**best).fit(both[FEATURES], both["outcome"])
        models[name] = Calibrated(m, cal[FEATURES], cal["outcome"])
        log[name] = {"settings_tried": len(grid), "chosen": best, "tune_log_loss": float(min(scores)),
                     "calibration_block_log_loss_uncalibrated":
                         float(log_loss(cal["outcome"], m.predict_proba(cal[FEATURES])[:, 1]))}
    chosen = min(log, key=lambda k: log[k]["calibration_block_log_loss_uncalibrated"])
    base = both.groupby("stat")["outcome"].mean().to_dict()
    return {"models": models, "chosen": chosen, "base_rate": base, "log": log, "cuts": cuts}


def ece(p, y, bins=10):
    """Expected calibration error: average gap between predicted and actual rate, equal-count bins."""
    d = pd.DataFrame({"p": np.asarray(p), "y": np.asarray(y)})
    g = d.groupby(pd.qcut(d["p"], bins, duplicates="drop"), observed=True).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    return float((g["n"] * (g["p"] - g["y"]).abs()).sum() / g["n"].sum())


def score(bundle, df):
    """Predictions on the test season."""
    test = split(df, bundle["cuts"])[3].copy()
    for name, m in bundle["models"].items():
        test[name] = m.predict(test[FEATURES])
    test["formula"], test["recent_hit_rate"] = test["p_formula"], test["hit_rate"]
    test["base_rate"] = test["stat"].map(bundle["base_rate"])
    return test


METHODS = ["gradient_boosting", "logistic_regression", "formula", "recent_hit_rate", "base_rate"]


def report(bundle, df, test):
    y, chosen = test["outcome"], bundle["chosen"]
    out = {"rows": {k: int(len(v)) for k, v in zip(("train", "tune", "calibrate", "test"), split(df, bundle["cuts"]))},
           "features": len(FEATURES), "test_games": int(test["game_id"].nunique()),
           "test_players": int(test["player"].nunique()),
           "test_dates": [str(f(pd.to_datetime(test["tipoff"], utc=True)).tz_convert("America/New_York"))[:10]
                          for f in (min, max)],
           "chosen_before_test": chosen, "selection": bundle["log"], "methods": {}}
    for m in METHODS:
        out["methods"][m] = {"brier": float(brier_score_loss(y, test[m])),
                             "log_loss": float(log_loss(y, np.clip(test[m], 1e-6, 1 - 1e-6))),
                             "auc": float(roc_auc_score(y, test[m])), "calibration_error": ece(test[m], y)}
        if m != chosen:
            out["methods"][m]["chosen_minus_this_95ci"] = list(cluster_bootstrap_diff(test, chosen, m))
    out["by_stat"] = {s: {m: float(brier_score_loss(g["outcome"], g[m])) for m in METHODS} | {"n": int(len(g))}
                      for s, g in test.groupby("stat")}
    q = pd.qcut(test[chosen], 10, duplicates="drop")
    cal = test.groupby(q, observed=True).agg(n=("outcome", "size"), predicted=(chosen, "mean"), actual=("outcome", "mean"))
    out["calibration"] = [{"range": str(i), "n": int(r.n), "predicted": float(r.predicted), "actual": float(r.actual)}
                          for i, r in cal.iterrows()]
    imp = permutation_importance(bundle["models"][chosen].model, test[FEATURES], y, scoring="neg_log_loss",
                                 n_repeats=5, random_state=SEED)
    order = np.argsort(-imp.importances_mean)[:10]
    out["top_features"] = [{"feature": FEATURES[i], "log_loss_increase": float(imp.importances_mean[i])} for i in order]
    return out


def save(bundle, rep, test, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, outdir / "model.joblib")
    (outdir / "ml_report.json").write_text(json.dumps(rep, indent=2))
    test[["game_id", "player", "stat", "line", "outcome"] + METHODS].to_csv(outdir / "ml_predictions.csv", index=False)
