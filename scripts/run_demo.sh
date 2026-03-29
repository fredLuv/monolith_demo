#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  echo "missing .venv; run scripts/create_venv.sh first" >&2
  exit 1
fi

export PYTHONPATH="$(pwd)"
exec .venv/bin/python -m monolith_demo
