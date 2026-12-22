"""Collect completed-game box scores into a CSV. Needs internet access.

Source: ESPN's public site API (https://site.api.espn.com/apis/site/v2/sports/basketball/nba).
ESPN does not publish documentation or terms for this API. Check their terms before you reuse the data,
and keep request volume low. If the API changes, any CSV with the columns in data.REQUIRED works instead.
"""
import csv
import time
from datetime import date, timedelta
from pathlib import Path

import requests

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
COLUMNS = ["game_id", "tipoff", "player", "team", "minutes", "points", "rebounds", "assists", "threes", "home"]


def _get(url, params=None, tries=5):
    err = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code} {url}"
        except requests.RequestException as e:
            err = f"network: {e}"
        time.sleep(2 * (i + 1))
    raise RuntimeError(err)


def _num(x):
    try:
        return float(str(x).split("-")[0])
    except (TypeError, ValueError):
        return None


def parse_boxscore(summary):
    """Turn one ESPN game summary into rows. Players who did not play are skipped."""
    header = summary.get("header", {})
    comp = header.get("competitions", [{}])[0]
    gid, tip = header.get("id"), comp.get("date")
    side = {c.get("team", {}).get("abbreviation"): c.get("homeAway") for c in comp.get("competitors", [])}
    rows = []
    for team in summary.get("boxscore", {}).get("players", []):
        abbr = team.get("team", {}).get("abbreviation")
        for st in team.get("statistics", []):
            keys = st.get("keys", [])
            for a in st.get("athletes", []):
                if a.get("didNotPlay") or not a.get("stats"):
                    continue
                v = dict(zip(keys, a["stats"]))
                three = v.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted")
                rows.append([gid, tip, a["athlete"]["displayName"], abbr, _num(v.get("minutes")),
                             _num(v.get("points")), _num(v.get("rebounds")), _num(v.get("assists")),
                             _num(three), {"home": 1, "away": 0}.get(side.get(abbr))])
    return rows


def collect_months(start, end, out_dir):
    """Collect month by month into out_dir. Finished months are skipped, so a stopped run can resume."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total, d = 0, start
    while d <= end:
        nxt = date(d.year + d.month // 12, d.month % 12 + 1, 1)
        stop = min(end, nxt - timedelta(days=1))
        f = out_dir / f"{d}_{stop}.csv"
        if not f.exists():
            part = f.with_suffix(".part")
            n = collect(d, stop, part)
            part.rename(f)
            print(f"{f.name}: {n} rows", flush=True)
        with open(f) as fh:
            total += sum(1 for _ in fh) - 1
        d = nxt
    return total


def collect(start, end, out_csv, pause=0.3):
    """Write every completed game from start to end (inclusive dates) to out_csv. Returns player-game rows."""
    n, d = 0, start
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        while d <= end:
            sb = _get(f"{ESPN}/scoreboard", {"dates": d.strftime("%Y%m%d")})
            for e in sb.get("events", []):
                if not e["status"]["type"].get("completed"):
                    continue
                rows = parse_boxscore(_get(f"{ESPN}/summary", {"event": e["id"]}))
                w.writerows(rows)
                n += len(rows)
                time.sleep(pause)
            d += timedelta(days=1)
    return n
