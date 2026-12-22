"""Synthetic game logs for tests. Not real NBA data. No result reported in this repo comes from it."""
import numpy as np
import pandas as pd

TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def make(days=70, seed=3, players_per_team=8):
    rng = np.random.default_rng(seed)
    base = {t: {f"{t} P{i}": dict(pts=rng.uniform(4, 26), reb=rng.uniform(1, 9), ast=rng.uniform(.5, 7),
                                  thr=rng.uniform(0, 3), mn=rng.uniform(14, 36))
                for i in range(players_per_team)} for t in TEAMS}
    rows, gid = [], 0
    start = pd.Timestamp("2026-10-25T23:00:00Z")
    for d in range(days):
        order = rng.permutation(TEAMS)
        for a, b in zip(order[0::2], order[1::2]):
            gid += 1
            tip = (start + pd.Timedelta(days=d)).isoformat()
            for t, o in ((a, b), (b, a)):
                for p, v in base[t].items():
                    m = max(5, rng.normal(v["mn"], 3))
                    scale = m / v["mn"]
                    rows.append(dict(game_id=str(gid), tipoff=tip, player=p, team=t, minutes=round(m, 1),
                                     home=int(t == a), points=max(0, round(rng.normal(v["pts"] * scale, 5))),
                                     rebounds=max(0, round(rng.normal(v["reb"] * scale, 2))),
                                     assists=max(0, round(rng.normal(v["ast"] * scale, 1.5))),
                                     threes=max(0, round(rng.normal(v["thr"] * scale, 1)))))
    return pd.DataFrame(rows)
