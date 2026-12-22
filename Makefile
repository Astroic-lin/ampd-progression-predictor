PY ?= python3
# Override with e.g.  make PY=.venv/bin/python test

.PHONY: help install inspect smoke baseline folds test reproduce gpu-check gpu-smoke

help:
	@echo "make install     # install dependencies from requirements.txt"
	@echo "make inspect     # data shapes and folds"
	@echo "make smoke       # 2-epoch sanity run"
	@echo "make baseline    # median baseline"
	@echo "make folds       # write folds.csv"
	@echo "make test        # run pytest"
	@echo "make reproduce   # clean handoff reproduction (python-audit backend)"
	@echo "make gpu-check   # check CUDA availability"
	@echo "make gpu-smoke   # 2-epoch smoke run on CUDA"

install:
	$(PY) -m pip install -r requirements.txt

inspect:
	$(PY) -m ampd.cli inspect --config configs/process_mlp.yaml

smoke:
	$(PY) -m ampd.cli train --config configs/smoke.yaml --override trainer.max_epochs=2

baseline:
	$(PY) -m ampd.cli baseline --config configs/process_mlp.yaml --kind median

folds:
	$(PY) -m ampd.cli make-folds --config configs/process_mlp.yaml

test:
	$(PY) -m pytest -q

reproduce:
	$(PY) scripts/reproduce_handoff.py --backend python-audit

gpu-check:
	$(PY) scripts/check_gpu.py

gpu-smoke:
	$(PY) -m ampd.cli train --config configs/smoke.yaml --device cuda
