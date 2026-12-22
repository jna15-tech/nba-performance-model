#!/usr/bin/env bash
# Collect two seasons, train, test, and write results/ML_RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")"
bash collect_seasons.sh
source .venv/bin/activate
export PYTHONPATH=src
python -m pytest -q
python -m nbaprob ml --data-dir data/games --out-dir results > /dev/null
python make_ml_results.py
