#!/usr/bin/env bash
# Regenerate paper/tables/*.tex from results/ (never hand-edit table values).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python main.py --config configs/report/tables.yaml "$@"
