# Usage Guide

This guide covers the experiment platform: how to configure a run, what it builds, how to inspect results, how to extend it, and how to set up a GPU.

One YAML config = one experiment. One command = patient-level 5-fold training + checkpoint selection + automatic evaluation + out-of-fold (OOF) output.

---

## 1. Mental model

```
you write a config
        |
        v
python -m ampd.cli train --config configs/xxx.yaml
        |
        +-- split patients into 5 folds
        +-- train each fold, early stop, select best checkpoint
        +-- predict held-out patients with the best checkpoint
        +-- aggregate OOF, compute SMAPE+1 / MAE / per-target / per-horizon / per-cohort
        |
        v
runs/<experiment.name>/<timestamp>/
        summary.md
        metrics.json
        oof.csv
        fold_0/history.csv
        fold_0/checkpoints/best.pt
```

Top-level layout:

```
ampd/          platform code
configs/       experiment configs
scripts/       auxiliary scripts
tests/         unit tests
runs/          experiment results (git-ignored)
amp_data/      competition data (git-ignored)
docs/          this guide and other documentation
```

---

## 2. Environment

Use Python 3.9–3.12 in an isolated environment. The verified historical run used Python 3.9.6 with CPU PyTorch 2.8.0.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Windows PowerShell, set `$env:PYTHONUTF8="1"` before running the Python commands below so Chinese experiment reports are read/written correctly.

For a CPU-only or CUDA PyTorch wheel, see the [GPU setup](#11-gpu-setup) section. The platform code is device-agnostic (`experiment.device: auto | cuda | cpu`).

---

## 3. First run: make sure it works

```bash
python -m ampd.cli inspect --config configs/process_mlp.yaml
python -m ampd.cli train --config configs/smoke.yaml
python -m pytest -q
```

`smoke` is 2 folds x 2 epochs; a poor score is expected — it only validates the pipeline.

---

## 4. Main experiments

```bash
# process-only MLP regression
python -m ampd.cli train --config configs/process_mlp.yaml

# process + ordinal distribution + SMAPE+1 decision head
python -m ampd.cli train --config configs/process_ordinal.yaml

# process + protein MLP
python -m ampd.cli train --config configs/process_protein_mlp.yaml

# cohort-held-out
python -m ampd.cli train --config configs/cohort_heldout.yaml
```

Each run prints the run directory, each fold's best checkpoint, and a final overall / target / horizon / cohort table.

Or run the full suite end to end:

```bash
bash scripts/reproduce_main_results.sh
```

The `Makefile` offers `make inspect`, `make smoke`, `make baseline`, `make folds`, `make test`, `make install`, and `make reproduce`.

---

## 5. What the platform builds

For each base visit (a clinical visit, or a visit with a CSF sample):

- 4 targets: `updrs_1, updrs_2, updrs_3, updrs_4`
- 4 horizons: `0, 6, 12, 24` months
- 16 outputs per base visit
- missing targets are masked out of the loss and the metric

Feature blocks:

- **process** (causal; always available): visit-month indicators `v0, v6, ..., v84` with `1` = known visit, `0` = known no visit, `-1` = unknown future; control state `-1/0/1`; gap to previous visit; prior visit count; current `visit_month`.
- **proteins**: 227 NPX columns, log1p + fold-local imputation/scaling.
- **peptides**: 968 peptides aggregated to protein means (or raw peptide pivot with `data.peptides.mode=peptide`).

No future visit, future protein sample, or test-patient UPDRS value is used as a feature. The `-1` state is the important part: at month 0, `v12=-1`, not 0.

---

## 6. Config reference

Defaults live in `ampd/config.py`. The most important fields:

### experiment

```yaml
experiment:
  name: process_mlp       # run directory name
  seed: 42
  device: auto            # auto | cuda | cpu
  output_dir: runs
```

### data

```yaml
data:
  root: amp_data
  base_visits: all        # all clinical visits (process) or protein only
  include_supplemental: false
  standardize: true
  target_transform: none  # none | standardize
  process:
    enabled: true
    visit_source: clinical   # clinical | sample
    months: [0, 6, 12, 18, 24, 36, 48, 60, 72, 84]
    include_control: true
    include_gap: true
    include_prior_count: true
    include_visit_month: true
  proteins:
    enabled: false
    log1p: true
    pca: 0                # >0: fold-local PCA over the whole matrix
  peptides:
    enabled: false
    mode: protein_mean    # protein_mean | peptide
    top_k: 0
```

- `base_visits: all` trains process models on all 2,615 clinical visits.
- `base_visits: protein` / `proteins.enabled: true` restricts to the 1,113 visits with CSF samples.
- Evaluation is always on held-out patients' protein visits, matching the test set.

`process.visit_source`:

- `clinical` (default): build `v/gap/prior_count/control` from all clinical visits.
- `sample`: build them only from visits with CSF samples; the stricter test-like setting. Use it with `base_visits: protein`. Control inference becomes unreliable because controls often have sparse sample visits (e.g. 0, 48, 60).

### cv

```yaml
cv:
  scheme: patient_kfold   # patient_kfold | cohort_heldout | single
  n_splits: 5
  seed: 42
  stratify_by: cohort
  holdout_cohorts: null   # cohort_heldout: null=all, or [frequent, annual]
  single_val_fraction: 0.2
```

- `patient_kfold`: patient-level stratified 5-fold.
- `cohort_heldout`: leave-one-cohort-out (control / frequent / annual), a generalization stress test.
  - `holdout_cohorts: [frequent, annual]` keeps control in training (recommended).
  - `holdout_cohorts: null` holds out control too; the control fold is an extreme OOD test and usually scores much worse.
- `single`: one random patient-level train/val split, for debugging.

### model

```yaml
model:
  name: mlp               # registry name: mlp | linear | your model
  output_type: regression # regression | distribution
  params:
    hidden_dims: [64, 64]
    dropout: 0.1
    activation: relu
    output_activation: softplus
    input_dropout: 0.0
    n_classes: 87          # only for distribution
```

For `output_type: distribution`, the model returns `(B, 16, n_classes)` logits; the evaluation head converts the distribution to a point prediction by minimizing expected SMAPE+1:

```
c* = argmin_c sum_y p(y|x) * |y-c| / ((y+c)/2 + 1)
```

This is the decision-theoretic head; the first-place solution used a heuristic version of it.

### loss

```yaml
loss:
  name: masked_mae         # masked_mae | masked_mse | masked_huber | masked_smape | masked_cross_entropy
  params: {}
```

Use `masked_cross_entropy` with `output_type: distribution`.

### optimizer / scheduler

```yaml
optimizer:
  name: adamw              # adamw | adam | sgd | rmsprop
  lr: 0.001
  weight_decay: 0.0001

scheduler:
  name: cosine             # none | cosine | step | exponential | plateau | onecycle
  interval: epoch          # epoch | batch
  params:
    eta_min: 0.00001
```

`plateau` uses `scheduler.params.monitor` (default `val_loss`).

### trainer: termination + checkpoint selection

```yaml
trainer:
  max_epochs: 150
  batch_size: 64
  amp: true
  grad_clip: 1.0
  accumulate_grad_batches: 1
  max_minutes: 0            # 0 = no time limit
  stop_on_nan: true
  early_stopping:
    enabled: true
    monitor: val_smape
    mode: min
    patience: 20
    min_delta: 0.0001
  checkpoint:
    monitor: val_smape
    mode: min
    save_top_k: 3
    save_last: true
    load_best_at_end: true
```

The best checkpoint is selected by `checkpoint.monitor`; `load_best_at_end` reloads it before evaluation. `save_top_k` keeps the top-k checkpoints under `checkpoints/topk/`.

### evaluation / postprocess

```yaml
evaluation:
  metrics: [smape_plus_1, mae]
  bootstrap: 200
  postprocess:
    updrs_4: none         # none | median | zero
```

`postprocess.updrs_4: median` replaces the updrs_4 head with the training-fold median per horizon. It is a legitimate ablation (updrs_4 is mostly zero and rarely measured in controls), not a replacement for the model.

---

## 7. Artifacts

Each run writes:

```
runs/<experiment.name>/<timestamp>/
  config.yaml
  environment.txt
  folds.csv
  fold_summary.csv
  fold_0/
    history.csv
    best_metrics.json
    checkpoints/
      best.pt
      last.pt
      topk/epoch_..._val_smape_....pt
    preprocessor.pkl
    target_scaler.pkl
    predictions.csv
    metrics.json
  ...
  oof.csv
  metrics.json
  metrics_table.csv
  summary.md
```

`oof.csv` has one row per observed (sample, target, horizon) with `uid, patient_id, visit_id, target, horizon, y_true, y_pred, fold, cohort`.

To inspect results:

```bash
head runs/process_ordinal/*/summary.md
python -m ampd.cli compare --root runs
```

---

## 8. Change an experiment: config or --override

Prefer copying a config:

```bash
cp configs/process_ordinal.yaml configs/ord_lr5e4.yaml
python -m ampd.cli train --config configs/ord_lr5e4.yaml
```

One-shot override:

```bash
python -m ampd.cli train --config configs/process_ordinal.yaml \
  --override experiment.name=ord_lr5e4 optimizer.lr=0.0005 trainer.max_epochs=100
```

- override keys use dots for nested fields.
- lists/booleans use YAML syntax, e.g. `model.params.hidden_dims='[32, 32]'`.
- `experiment.name` sets the run directory name; do not use spaces.
- every run stores its full config in `run_dir/config.yaml`.

---

## 9. Add a new model

Create `ampd/models/my_model.py`:

```python
import torch.nn as nn
from .registry import register_model

@register_model("my_model")
class MyModel(nn.Module):
    def __init__(self, input_dim, output_dim, output_type="regression", **kwargs):
        super().__init__()
        self.output_type = output_type
        self.net = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.net(x)
```

Import it in `ampd/models/__init__.py`:

```python
from . import my_model  # noqa: F401
```

Then set `model.name: my_model` in a config. For a distribution model, return `(B, 16, n_classes)` logits and set `output_type: distribution`.

To add a loss, add a function in `ampd/training/losses.py` with `@register_loss("name")`, signature `(pred, target, mask, **params)`. To add a scheduler or optimizer, add a branch in `ampd/training/schedulers.py` or `ampd/training/optimizers.py`.

---

## 10. Leakage rules enforced by design

- Split by `uid` (patient), never by visit.
- Held-out patient UPDRS is used only for scoring, never as a feature.
- Future visit indicators are `-1`, not 0/1.
- Preprocessor (impute/scaler/PCA) is fit on the training fold only and saved per fold.
- Target lookup is causal: target at `t+h` is only used as the label, never as an input.
- Evaluation rows are the same for every model: observed (base visit with protein sample, target, horizon).

If you add a feature that uses the patient's future visits or future protein samples, you are breaking the benchmark. The platform cannot detect this automatically; keep the feature builder honest.

Baselines (`--kind median|process|protein|all`) use the same folds, the same observed-row set, and the same SMAPE+1 implementation.

---

## 11. GPU setup

The platform code is device-agnostic. There is no CUDA-specific path except:

- `experiment.device: auto | cpu | cuda`
- `trainer.amp: true` (uses `torch.amp` only when CUDA is available)
- `pin_memory` is enabled when CUDA is available

So the only difference is the PyTorch wheel and the `--device cuda` flag.

### Check the driver first

```bash
nvidia-smi
```

Look at the driver version, max supported CUDA version, and GPU name.

| GPU | Architecture | Recommended wheel |
|---|---|---|
| RTX 50 series (5070/5080/5090) | Blackwell, sm_120 | PyTorch cu128 or newer |
| RTX 40 series | Ada, sm_89 | cu128 works with a recent driver; cu121/cu124 also fine |
| RTX 30 series | Ampere, sm_86 | cu128 works; cu121/cu124 also fine |
| Older | < sm_80 | use a matching older wheel |

For CUDA 12.8 wheels the NVIDIA driver must be recent enough. If `nvidia-smi` shows a CUDA version below 12.8, update the driver or use a cu121/cu124 wheel.

### Install a CUDA wheel

```bash
# Linux / macOS
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
# Windows PowerShell
# py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python scripts/check_gpu.py
```

Then run with `--device cuda`:

```bash
python -m ampd.cli train --config configs/process_ordinal.yaml --device cuda
```

`--device` overrides `experiment.device` in the YAML, so you do not need to edit configs. `--device auto` selects CUDA when available and falls back to CPU otherwise.

### WSL2 notes

- Install the NVIDIA Windows driver on the host; do not install a Linux display driver inside WSL.
- `nvidia-smi` should work inside WSL; PyTorch uses `/dev/dxg` (no `/dev/nvidia*` required).
- If `torch.cuda.is_available()` is False, update the Windows driver and the WSL kernel.
- Some sandboxes expose `nvidia-smi` and `/dev/dxg` but fail CUDA init (e.g. Error 304). That is an environment restriction, not a code issue — verify on a normal shell with `scripts/check_gpu.py`.

### Docker notes

Run with `--gpus all` or `NVIDIA_VISIBLE_DEVICES=all`, then run `scripts/check_gpu.py` inside the container.

### Performance expectations

This dataset is tiny: 248 patients, ~2,615 clinical visits, 14 process features or 227 protein features. A 2-layer MLP runs in milliseconds per epoch on CPU. A GPU may be slower than CPU for the tiny process-only MLP because of kernel launch overhead; use CPU for process-only and GPU for the ordinal/protein variants. Batch size 64–128 is plenty; 8 GB is more than enough.

### Reproducibility

Seeds are fixed by `experiment.seed`. GPU reductions are not bitwise deterministic by default. For strict reproducibility, enable deterministic algorithms in the runner (this can slow training). Report the device, torch version, CUDA version, and driver version with your results.

### GPU troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` False | CPU wheel / no driver / no passthrough | `pip show torch`; `nvidia-smi`; reinstall the CUDA wheel |
| no kernel image is available | wheel too old for Blackwell | install cu128 or newer |
| CUDA out of memory | batch too large / another process | batch 32/64; `nvidia-smi` |
| Found no NVIDIA driver | driver missing / WSL driver issue | install/update driver; reboot WSL |
| GPU check passes but training is slow | tiny model, overhead | use CPU or increase batch size |

---

## 12. FAQ

| Symptom | Fix |
|---|---|
| ModuleNotFoundError | activate the venv and use its python, not the system python |
| CUDA requested but unavailable | use `--device cpu`, or install a CUDA wheel (see above) |
| NaN loss | lower lr, avoid `masked_smape` at the start, check `data.standardize` |
| no protein features | set `data.proteins.enabled: true`, `data.base_visits: protein` |
| scores differ from a teammate | use the same `folds.csv`, `base_visits`, and feature blocks |
| too many runs to find | `python -m ampd.cli compare --root runs` |
| want a fold curve | `fold_*/history.csv` |

---

## 13. Recommended workflow

1. Run median + Ridge baselines first.
2. Run process MLP / process ordinal and confirm CV near 55.
3. Run protein-only / process+protein to check whether proteins add anything.
4. Run cohort-held-out to quantify the generalization gap.
5. Use `--override` for lr / hidden_dims / dropout / weight_decay sweeps.
6. Copy each final config to `configs/final_xxx.yaml`; do not rely only on overrides.
7. Trace every reported number back to a `run_dir/metrics.json`.
8. Before committing, run `pytest -q`; never commit `runs/` or `amp_data/`.
