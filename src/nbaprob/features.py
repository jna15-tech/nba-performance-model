"""Pre-game features. Every value in a row comes from games that finished before that game."""
import numpy as np
import pandas as pd

from .data import defense_table, team_games
from .model import COUNT_STATS, DEFAULTS, STATS, hit_rate, opponent_factor, p_over, projection, typical_line

FEATURES = [
    "line", "avg_ewm", "sd_ewm", "avg_3", "avg_5", "avg_15", "line_z", "avg3_minus_line", "avg15_minus_line",
    "hit_rate", "per_min_15", "min_avg_3", "min_avg_15", "min_trend", "min_last", "min_sd", "rest_days",
    "games_last_7d", "season_games", "opp_ratio", "home",
    "is_points", "is_rebounds", "is_assists", "is_threes",
]


def season_of(tipoff):
    """2025 means the 2025-26 season."""
    return tipoff.dt.year - (tipoff.dt.month < 8).astype(int)


def build(df, cfg=None):
    """One row per player, game and stat. The question is: does the player beat his typical output?"""
    cfg = {**DEFAULTS, **(cfg or {})}
    d = defense_table(team_games(df)).rename(columns={"team": "opponent"})
    df = df.merge(d, on=["game_id", "opponent"], how="left").sort_values(["tipoff", "game_id"])
    df["season"] = season_of(df["tipoff"])
    df["home"] = df["home"].fillna(0.5) if "home" in df else 0.5   # 0.5 means unknown
    rows = []
    for player, g in df.groupby("player", sort=False):
        t = g["tipoff"].to_numpy("datetime64[s]").astype("int64") / 86400
        mins, season, home = g["minutes"].to_numpy(float), g["season"].to_numpy(), g["home"].to_numpy(float)
        gids, tips = g["game_id"].to_numpy(), g["tipoff"].to_numpy()
        cols = {s: (g[s].to_numpy(float), g[f"allowed_{s}"].to_numpy(float), g[f"league_{s}"].to_numpy(float))
                for s in STATS}
        for i in range(cfg["min_games"], len(g)):
            lo = max(0, i - cfg["max_games"])
            m = mins[lo:i]
            if m.mean() < cfg["min_avg_minutes"]:
                continue
            shared = {
                "player": player, "game_id": gids[i], "tipoff": tips[i], "season": season[i], "home": home[i],
                "min_avg_3": m[-3:].mean(), "min_avg_15": m.mean(), "min_trend": m[-3:].mean() - m.mean(),
                "min_last": m[-1], "min_sd": m.std(),
                "rest_days": min(t[i] - t[i - 1], 10.0),
                "games_last_7d": int(np.sum(t[:i] > t[i] - 7)),
                "season_games": int(np.sum(season[:i] == season[i])),
            }
            for s in STATS:
                v, allowed, league = cols[s]
                w = v[lo:i]
                line = typical_line(w)
                mean, sd = projection(w, cfg["half_life_games"], cfg["sd_floor_frac"])
                f = opponent_factor(allowed[i], league[i], cfg["opp_weight"], cfg["opp_clip"])
                rows.append({
                    **shared, "stat": s, "line": line, "avg_ewm": mean, "sd_ewm": sd,
                    "avg_3": w[-3:].mean(), "avg_5": w[-5:].mean(), "avg_15": w.mean(),
                    "line_z": np.clip((mean - line) / max(sd, 0.5), -4, 4),
                    "avg3_minus_line": w[-3:].mean() - line, "avg15_minus_line": w.mean() - line,
                    "hit_rate": hit_rate(w, line), "per_min_15": w.sum() / max(m.sum(), 1),
                    "opp_ratio": allowed[i] / league[i] if league[i] and not np.isnan(league[i]) else np.nan,
                    **{f"is_{k}": int(k == s) for k in STATS},
                    "p_formula": p_over(mean * f, sd * f, line, s in COUNT_STATS),
                    "outcome": int(v[i] > line),
                })
    return pd.DataFrame(rows).sort_values(["tipoff", "game_id", "player", "stat"]).reset_index(drop=True)
