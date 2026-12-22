"""The end product: a table of probabilities for one upcoming game, made before tipoff."""
import pandas as pd

from .features import FEATURES, build
from .model import STATS


def upcoming(df, home, away, when):
    """Add one placeholder row per player on each team's latest roster. Features never read the zeros."""
    when = pd.Timestamp(when)
    when = when.tz_localize("America/New_York") if when.tzinfo is None else when
    when = when.tz_convert("UTC")
    past = df[df["tipoff"] < when]
    known = set(past["team"])
    for t in (home, away):
        if t not in known:
            raise ValueError(f"unknown team {t}; use one of {sorted(known)}")
    latest = past.sort_values("tipoff").groupby("player").tail(1)
    recent = latest[latest["tipoff"] > when - pd.Timedelta(days=14)]
    rows = []
    for team, opp, h in ((home, away, 1), (away, home, 0)):
        for p in recent.loc[recent["team"] == team, "player"]:
            rows.append({"game_id": "NEXT", "tipoff": when, "player": p, "team": team, "opponent": opp,
                         "home": h, "minutes": 0.0, **{s: 0.0 for s in STATS}})
    return pd.concat([past, pd.DataFrame(rows)], ignore_index=True)


def forecast(bundle, df, home, away, when):
    """One row per player and stat: his typical line and the chance he beats it."""
    both = upcoming(df, home, away, when)
    team = both.loc[both["game_id"] == "NEXT"].set_index("player")["team"]
    t = build(both)
    t = t[t["game_id"] == "NEXT"].copy()
    t["probability"] = bundle["models"][bundle["chosen"]].predict(t[FEATURES]).round(3)
    t["team"] = t["player"].map(team)
    t["recent_average"] = t["avg_15"].round(1)
    t = t.rename(columns={"line": "typical_line"})
    return t[["team", "player", "stat", "typical_line", "recent_average", "probability"]].sort_values(
        "probability", ascending=False).reset_index(drop=True)
