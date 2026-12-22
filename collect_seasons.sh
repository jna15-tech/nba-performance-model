#!/usr/bin/env bash
# Collect last season (training) and this season (test) into data/games/. Safe to stop and rerun.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
export PYTHONPATH=src
python -m nbaprob collect-months --start 2025-10-21 --end 2026-04-12 --out-dir data/games
python -m nbaprob collect-months --start 2026-10-20 --end 2026-12-21 --out-dir data/games
echo "COLLECT OK"
