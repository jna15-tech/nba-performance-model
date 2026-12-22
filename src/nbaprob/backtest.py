"""Walk-forward test. Every estimate uses only games played before the game being predicted."""
import numpy as np
import pandas as pd

from .data import defense_table, team_games
from .model import COUNT_STATS, DEFAULTS, STATS, hit_rate, opponent_factor, p_over, projection, typical_line


def _walk(groups, stat, defense, cfg, entity):
    """groups: iterable of (key, DataFrame in time order with columns game_id, opponent, <stat>, [minutes])."""
    rows = []
    dmap = defense.set_index(["game_id", "team"])
    for key, g in groups:
        vals = g[stat].to_numpy(float)
        mins = g["minutes"].to_numpy(float) if "minutes" in g else None
        gids, opps = g["game_id"].to_numpy(), g["opponent"].to_numpy()
        for i in range(cfg["min_games"], len(g)):
            lo = max(0, i - cfg["max_games"])
            window = vals[lo:i]
            if mins is not None and np.mean(mins[lo:i]) < cfg["min_avg_minutes"]:
                continue
            mean, sd = projection(window, cfg["half_life_games"], cfg["sd_floor_frac"])
            try:
                drow = dmap.loc[(gids[i], opps[i])]
                f = opponent_factor(drow[f"allowed_{stat}"], drow[f"league_{stat}"],
                                    cfg["opp_weight"], cfg["opp_clip"])
            except KeyError:
                f = 1.0
            line = typical_line(window)
            rows.append({"entity": entity, "key": key, "game_id": gids[i], "stat": stat, "line": line,
                         "p_model": p_over(mean * f, sd * f, line, stat in COUNT_STATS),
                         "p_hit_rate": hit_rate(window, line), "p_coin": 0.5,
                         "outcome": float(vals[i] > line)})
    return rows


def run(df, cfg=None, stats=STATS):
    cfg = {**DEFAULTS, **(cfg or {})}
    tg = team_games(df)
    defense = defense_table(tg)
    rows = []
    for s in stats:
        rows += _walk(df.groupby("player", sort=False), s, defense, {**cfg, "min_games": cfg["min_games"]}, "player")
    # Team scoring: same method on team points. Minutes do not apply.
    rows += _walk(tg.groupby("team", sort=False), "points", defense, cfg, "team")
    return pd.DataFrame(rows)


def _brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def _logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def cluster_bootstrap_diff(res, a="p_model", b="p_hit_rate", n=2000, seed=7):
    """95% interval for (Brier of a) minus (Brier of b), resampling whole games."""
    d = (res[a] - res["outcome"]) ** 2 - (res[b] - res["outcome"]) ** 2
    by = d.groupby(res["game_id"]).agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by), size=(n, len(by)))
    s, c = by["sum"].to_numpy()[idx].sum(1), by["count"].to_numpy()[idx].sum(1)
    est = s / c
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def summarize(res):
    out = {"predictions": int(len(res)), "games": int(res["game_id"].nunique())}
    for scope, sub in [("all", res), ("player", res[res.entity == "player"]), ("team", res[res.entity == "team"])]:
        if not len(sub):
            continue
        out[scope] = {
            "n": int(len(sub)),
            "brier_model": _brier(sub.p_model, sub.outcome),
            "brier_hit_rate_baseline": _brier(sub.p_hit_rate, sub.outcome),
            "brier_coin_flip": _brier(sub.p_coin, sub.outcome),
            "logloss_model": _logloss(sub.p_model, sub.outcome),
            "logloss_hit_rate_baseline": _logloss(sub.p_hit_rate, sub.outcome),
        }
        lo, hi = cluster_bootstrap_diff(sub)
        out[scope]["brier_diff_model_minus_baseline_95ci"] = [lo, hi]
    bins = pd.cut(res["p_model"], [0, .3, .4, .5, .6, .7, 1])
    cal = (res.assign(bin=bins).groupby("bin", observed=True)
           .agg(n=("outcome", "size"), predicted=("p_model", "mean"), actual=("outcome", "mean")).round(3))
    out["calibration"] = [{"bin": str(i), **r} for i, r in cal.iterrows()]
    out["by_stat"] = (res.groupby(["entity", "stat"]).apply(
        lambda s: pd.Series({"n": len(s), "brier_model": _brier(s.p_model, s.outcome),
                             "brier_baseline": _brier(s.p_hit_rate, s.outcome)}), include_groups=False)
        .round(4).reset_index().to_dict("records"))
    return out
