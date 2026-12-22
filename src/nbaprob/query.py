"""Ask for one probability: will this player (or team) beat a stat line tonight?"""
import numpy as np

from .data import defense_table, load, team_games
from .model import COUNT_STATS, DEFAULTS, STATS, hit_rate, opponent_factor, p_over, projection


def _opp_inputs(df, opponent, stat):
    tg = team_games(df)
    d = defense_table(tg)
    opp_allowed = tg[tg["opponent"] == opponent][stat].tail(DEFAULTS["max_games"])
    league = tg[stat].mean()
    return (float(opp_allowed.mean()) if len(opp_allowed) >= 5 else float("nan")), float(league)


def player(df, name, stat, line, opponent=None, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    g = df[df["player"].str.lower() == name.lower()].sort_values("tipoff")
    if len(g) < cfg["min_games"]:
        return {"error": f"only {len(g)} games for {name}; need {cfg['min_games']}"}
    w = g.tail(cfg["max_games"])
    if w["minutes"].mean() < cfg["min_avg_minutes"]:
        return {"error": f"{name} averages {w['minutes'].mean():.1f} minutes; below {cfg['min_avg_minutes']}"}
    vals = w[stat].to_numpy(float)
    mean, sd = projection(vals, cfg["half_life_games"], cfg["sd_floor_frac"])
    f = 1.0
    if opponent:
        a, lg = _opp_inputs(df, opponent, stat)
        f = opponent_factor(a, lg, cfg["opp_weight"], cfg["opp_clip"])
    return {"player": name, "stat": stat, "line": line, "games_used": len(w),
            "projection": round(mean * f, 2), "spread_sd": round(sd * f, 2), "opponent_factor": round(f, 3),
            "probability_over": round(p_over(mean * f, sd * f, line, stat in COUNT_STATS), 3),
            "recent_hit_rate": round(hit_rate(vals, line), 3),
            "note": "Estimate from a short window. Treat it as one input, not a prediction."}


def team(df, name, line, opponent=None, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    tg = team_games(df)
    g = tg[tg["team"] == name].sort_values("tipoff")
    if len(g) < cfg["min_games"]:
        return {"error": f"only {len(g)} games for {name}"}
    vals = g["points"].tail(cfg["max_games"]).to_numpy(float)
    mean, sd = projection(vals, cfg["half_life_games"], cfg["sd_floor_frac"])
    f = 1.0
    if opponent:
        a, lg = _opp_inputs(df, opponent, "points")
        f = opponent_factor(a, lg, cfg["opp_weight"], cfg["opp_clip"])
    return {"team": name, "line": line, "games_used": len(vals), "projection": round(mean * f, 1),
            "spread_sd": round(sd * f, 1), "opponent_factor": round(f, 3),
            "probability_over": round(p_over(mean * f, sd * f, line, False), 3),
            "recent_hit_rate": round(hit_rate(vals, line), 3)}
