#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON=python3
fi

echo "== creating .venv-gpu with $PYTHON =="
"$PYTHON" -m venv .venv-gpu
.venv-gpu/bin/python -m pip install --upgrade pip
.venv-gpu/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv-gpu/bin/pip install -r requirements.txt

echo "== checking GPU =="
.venv-gpu/bin/python scripts/check_gpu.py

echo "== GPU environment ready =="
echo "Run: .venv-gpu/bin/python -m ampd.cli train --config configs/process_ordinal.yaml --device cuda"
