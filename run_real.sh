#!/usr/bin/env bash
# Collect real NBA game logs, run the walk-forward test, write results/RESULTS.md.
# Usage: bash run_real.sh START_DATE END_DATE      e.g. bash run_real.sh 2026-10-22 2026-12-17
set -euo pipefail
cd "$(dirname "$0")"
START="${1:?start date YYYY-MM-DD}"
END="${2:?end date YYYY-MM-DD}"
python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
export PYTHONPATH=src
mkdir -p data results
python -m nbaprob collect --start "$START" --end "$END" --out data/logs.csv | tee results/collect.json
python -m nbaprob backtest --logs data/logs.csv --out results/backtest.json > /dev/null
python -m pytest -q | tee results/tests.txt
python make_results.py "$START" "$END"
echo "Done. Read results/RESULTS.md"
