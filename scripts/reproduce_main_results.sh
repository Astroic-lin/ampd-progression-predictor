#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PY=.venv/bin/python

echo "== inspect =="
$PY -m ampd.cli inspect --config configs/process_mlp.yaml

echo "== median baseline =="
$PY -m ampd.cli baseline --config configs/process_mlp.yaml --kind median

echo "== ridge process baseline =="
$PY -m ampd.cli baseline --config configs/process_mlp.yaml --kind process --override evaluation.postprocess.updrs_4=median

echo "== process MLP =="
$PY -m ampd.cli train --config configs/process_mlp.yaml

echo "== process ordinal + SMAPE+1 head =="
$PY -m ampd.cli train --config configs/process_ordinal.yaml

echo "== cohort-heldout =="
$PY -m ampd.cli train --config configs/cohort_heldout.yaml
echo "== comparison =="
$PY -m ampd.cli compare --root runs
