"""Load game logs. Required columns: game_id, tipoff, player, team, minutes, points, rebounds, assists, threes."""
from pathlib import Path

import pandas as pd

from .model import STATS

REQUIRED = ["game_id", "tipoff", "player", "team", "minutes"] + STATS


def load(path):
    return _prepare(pd.read_csv(path, dtype={"game_id": str}))


def _prepare(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"game log file is missing columns: {missing}")
    df["tipoff"] = pd.to_datetime(df["tipoff"], utc=True)
    df = df.dropna(subset=["minutes"] + STATS).drop_duplicates(["game_id", "player"])
    teams = df.groupby("game_id")["team"].agg(lambda s: sorted(set(s)))
    pair = {g: t for g, t in teams.items() if len(t) == 2}
    df = df[df["game_id"].isin(pair)].copy()
    df["opponent"] = [pair[g][1] if t == pair[g][0] else pair[g][0] for g, t in zip(df["game_id"], df["team"])]
    return df.sort_values(["tipoff", "game_id"]).reset_index(drop=True)


def load_dir(path, min_team_games=10):
    """Load every CSV in a folder. Drops exhibition teams (All-Star sides) that play only a few games."""
    parts = [pd.read_csv(f, dtype={"game_id": str}) for f in sorted(Path(path).glob("*.csv"))]
    df = pd.concat(parts, ignore_index=True)
    n = df.groupby("team")["game_id"].nunique()
    bad = set(df.loc[df["team"].isin(n[n < min_team_games].index), "game_id"])
    return _prepare(df[~df["game_id"].isin(bad)])


def team_games(df):
    """One row per team per game with team totals of each stat."""
    tg = (df.groupby(["game_id", "tipoff", "team", "opponent"], as_index=False)[STATS].sum())
    return tg.sort_values(["tipoff", "game_id"]).reset_index(drop=True)


def defense_table(tg, window=15, min_periods=5):
    """For each game and each defending team: what that team's opponents produced in its previous games,
    and the league average of all team totals before the game. Uses only games before the one in question."""
    d = tg.rename(columns={"team": "attacker", "opponent": "team"})
    out = d.sort_values(["tipoff", "game_id"]).copy()
    for s in STATS:
        out[f"allowed_{s}"] = out.groupby("team")[s].transform(
            lambda x: x.shift(1).rolling(window, min_periods=min_periods).mean())
    # League average over all games on earlier days. Same-day games are left out, so nothing leaks.
    day = (out["tipoff"] - pd.Timedelta(hours=8)).dt.date
    daily = out.groupby(day)[STATS].agg("sum")
    count = out.groupby(day).size()
    league = daily.cumsum().shift(1).div(count.cumsum().shift(1), axis=0)
    for s in STATS:
        out[f"league_{s}"] = day.map(league[s]).to_numpy()
    keep = ["game_id", "team"] + [f"allowed_{s}" for s in STATS] + [f"league_{s}" for s in STATS]
    return out[keep]
