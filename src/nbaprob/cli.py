import argparse
import json
from datetime import date

from . import query
from .backtest import run, summarize
from .collect import collect, collect_months
from .data import load, load_dir


def main(argv=None):
    p = argparse.ArgumentParser(prog="nbaprob")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("--start", required=True); c.add_argument("--end", required=True)
    c.add_argument("--out", required=True)
    cm = sub.add_parser("collect-months"); cm.add_argument("--start", required=True)
    cm.add_argument("--end", required=True); cm.add_argument("--out-dir", required=True)
    b = sub.add_parser("backtest"); b.add_argument("--logs", required=True); b.add_argument("--out", required=True)
    m = sub.add_parser("ml"); m.add_argument("--data-dir", required=True); m.add_argument("--out-dir", required=True)
    f = sub.add_parser("forecast", help="probability table for one upcoming game")
    f.add_argument("--data-dir", required=True); f.add_argument("--model", default="results/model.joblib")
    f.add_argument("--home", required=True); f.add_argument("--away", required=True)
    f.add_argument("--tipoff", required=True, help="Eastern time, e.g. 2026-12-22T19:30"); f.add_argument("--out")
    q = sub.add_parser("player"); q.add_argument("--logs", required=True); q.add_argument("--name", required=True)
    q.add_argument("--stat", required=True, choices=["points", "rebounds", "assists", "threes"])
    q.add_argument("--line", type=float, required=True); q.add_argument("--opponent")
    t = sub.add_parser("team"); t.add_argument("--logs", required=True); t.add_argument("--team", required=True)
    t.add_argument("--line", type=float, required=True); t.add_argument("--opponent")
    a = p.parse_args(argv)
    if a.cmd == "collect":
        n = collect(date.fromisoformat(a.start), date.fromisoformat(a.end), a.out)
        print(json.dumps({"player_game_rows": n}))
    elif a.cmd == "collect-months":
        n = collect_months(date.fromisoformat(a.start), date.fromisoformat(a.end), a.out_dir)
        print(json.dumps({"player_game_rows": n}))
    elif a.cmd == "forecast":
        import joblib
        from .forecast import forecast
        t = forecast(joblib.load(a.model), load_dir(a.data_dir), a.home, a.away, a.tipoff)
        if a.out:
            t.to_csv(a.out, index=False)
        print(t.to_string(index=False))
    elif a.cmd == "ml":
        from . import features, ml
        logs = load_dir(a.data_dir)
        table = features.build(logs)
        bundle = ml.fit(table)
        test = ml.score(bundle, table)
        rep = ml.report(bundle, table, test)
        rep["player_game_rows"], rep["games_collected"] = int(len(logs)), int(logs["game_id"].nunique())
        ml.save(bundle, rep, test, a.out_dir)
        print(json.dumps(rep, indent=2))
    elif a.cmd == "backtest":
        res = run(load(a.logs))
        res.to_csv(a.out.replace(".json", "_predictions.csv"), index=False)
        out = summarize(res)
        open(a.out, "w").write(json.dumps(out, indent=2, default=float))
        print(json.dumps(out, indent=2, default=float))
    elif a.cmd == "player":
        print(json.dumps(query.player(load(a.logs), a.name, a.stat, a.line, a.opponent), indent=2))
    elif a.cmd == "team":
        print(json.dumps(query.team(load(a.logs), a.team, a.line, a.opponent), indent=2))


if __name__ == "__main__":
    main()
