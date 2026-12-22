# AMP-PD Progression Prediction — Experiment Platform

A configuration-driven PyTorch experiment platform for the AMP®-Parkinson's Disease Progression Prediction task: predict four MDS-UPDRS scores at 0/6/12/24 months from clinical visit records and CSF proteomics, scored by SMAPE+1.

## Core findings

- **Visit process / cohort structure dominates.** A process-only ordinal model with a SMAPE+1 decision head reaches **54.74** SMAPE+1 on patient-level 5-fold CV (lower is better), close to the top public competition solutions.
- **Proteins add no stable gain at this sample size.** Protein-only MLP scores 67.65 (worse than the 64.68 median baseline); adding proteins to the process model degrades 54.74 → 61.55.
- **Generalization gap is real.** On cohort-held-out evaluation the neural models lose ~7 points (54.28 → 61.45 for ordinal), revealing a cohort-specific shortcut.
- **Strict inference boundary matters.** Re-training under a no-history, current-visit-only protocol lands at 63.92–64.88; the ~55 historical scores use full clinical history and are not restricted-inference results.

### Key results (SMAPE+1, lower is better)

| Setting | Rows | Score |
|---|---:|---:|
| Median baseline | 12,578 | 64.68 |
| Process ordinal + SMAPE+1 decision head | 12,578 | **54.74** |
| Process MLP regression | 12,578 | 55.25 |
| Protein-only MLP | 12,578 | 67.65 |
| Process ordinal, cohort-held-out | 10,718 | 61.45 |
| No-history retrain (current visit only) | 12,520 | 63.99 |

## Features

- Config-driven runs: one YAML config = one experiment
- Patient-level 5-fold CV and cohort-held-out CV
- Strict, causal inference boundary (no future-visit or history leakage)
- OOF predictions, bootstrap CIs, per-target / per-horizon / per-cohort metrics
- Reproducible handoff workspace with source/data hashing and an explicit isolation backend

## Quick start

```bash
git clone https://github.com/Astroic-lin/ampd-progression-predictor.git
cd ampd-progression-predictor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the official Kaggle data in `amp_data/` (git-ignored):

```
amp_data/train_clinical_data.csv
amp_data/train_proteins.csv
amp_data/train_peptides.csv
amp_data/supplemental_clinical_data.csv
amp_data/example_test_files/
```

Run the tests and a sample experiment:

```bash
python -m pytest -q --disable-warnings
python -m ampd.cli train --config configs/process_mlp.yaml
python -m ampd.cli inspect --config configs/process_mlp.yaml
```

## Reproduction

Use the prerequisite-building entry point; it creates a clean workspace under `runs/teammate_reproduction/`, rebuilds ignored prerequisite models, and preserves the published reports:

```bash
python scripts/reproduce_handoff.py --backend python-audit
```

`python-audit` is an explicit, portable Python-level access guard — **not OS-enforced isolation**. On macOS use `--backend macos` for the system sandbox. See the [usage guide](docs/usage_guide.md) for `--prepare-only`, `--resume`, and stage control.

## Documentation

- [Usage guide](docs/usage_guide.md) — configuration reference, workflows, artifacts, leakage rules, GPU setup
- [Project brief](docs/project_brief.md) — task definition, data audit, metric, findings, protocol
- [Research plan](docs/research_plan.md) — research questions, validation design, pre-registration, references
- [Experiment reports index](docs/experiment_reports_index.md) — links and one-line conclusions for every experiment report
- [Report PDF](docs/report.pdf) — the project report

## Project structure

```
ampd-progression-predictor/
├── README.md
├── LICENSE
├── Makefile
├── requirements.txt
├── pyproject.toml
├── folds.csv                 # single source of patient folds (hard-coded by scripts)
├── docs/                     # documentation and the report PDF
├── ampd/                     # platform code (data, evaluation, models, training)
├── configs/                  # YAML experiment configs
├── scripts/                  # auxiliary / reproduction scripts
├── tests/                    # unit tests
├── experiments/              # dated experiment records (protocol, checks, REPORT.md)
└── audits/                   # top-five public-solution leakage audit + sources
```

## Data and citation

The competition data are not distributed with this repository; obtain them from the [AMP-PD competition on Kaggle](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction). If you use this platform, please cite the competition and the corresponding solution write-ups listed in the [project brief](docs/project_brief.md).

## License

MIT — see [LICENSE](LICENSE).
