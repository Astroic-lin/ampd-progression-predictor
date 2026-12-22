# Project Brief

## 1. One-line summary

This is a tabular / time-series regression task: use cerebrospinal-fluid (CSF) protein/peptide measurements plus visit records to predict four MDS-UPDRS scores (parts 1–4) at 0 / 6 / 12 / 24 months ahead. The official metric is **SMAPE+1 (lower is better)**. The competition closed on 2023-05-18 with no late submission, so all comparison here is on held-out patient cross-validation, not a public leaderboard.

The key finding from top solutions is that the strongest signal is in **visit dates / cohort structure** (especially the 6-month visit and the control cohort), not in proteins/peptides. The first-place solution used no protein data at all; the fourth-place solution used 11 visit-date booleans + an MLP; the fifth-place solution used only cohort group + prediction month. So the correct framing is not "build a deeper protein model" but:

> reproduce and improve the visit-date / cohort baseline, validate strictly, then quantify whether proteins/peptides add anything.

---

## 2. Task definition

### 2.1 Prediction unit

A visit with a CSF sample (`visit_id`). For each such visit predict 4 targets x 4 horizons:

- targets: `updrs_1, updrs_2, updrs_3, updrs_4`
- horizons: `0, 6, 12, 24` months

So each base visit produces **16 numbers**.

### 2.2 Information available at prediction time

| Input | Dimension / note | Available |
|---|---|---|
| `visit_id, patient_id, visit_month, group_key` | current visit metadata | yes |
| `test_proteins.csv` | 227 UniProt NPX values | yes |
| `test_peptides.csv` | 968 peptide abundances | yes |
| past visits' proteins/peptides | cached from earlier groups | yes (past only) |
| past visits' `visit_month` | cached from earlier groups | yes (past only) |
| patient current/past UPDRS | not provided by the API | **no** |
| whether a future visit exists | not provided by the API | **no**; encode as unknown |

Validation patients' UPDRS is used only for scoring, never as a feature — this is the cold-start, patient-level CV this platform implements.

### 2.3 Training files

| File | Use |
|---|---|
| `train_clinical_data.csv` | 2,615 visits / 248 patients, UPDRS labels; main data for the visit-date model |
| `train_proteins.csv` | 1,113 visits with samples, 227 proteins |
| `train_peptides.csv` | 1,113 visits, 968 peptides |
| `supplemental_clinical_data.csv` | 2,223 visits / 771 patients, no proteins; usable as auxiliary visit-date data but must not be merged blindly |
| `example_test_files/` | API / submission format sanity check only |

There are 2,615 clinical visits but only 1,113 visits with protein samples (1,068 with clinical labels). Visit-date models can train on all 2,615 visits; protein models only on the 1,068 labeled sample visits. Final evaluation rows are 12,578 (4 targets x 4 horizons, filtered to observed labels).

---

## 3. Data audit

| Item | Value |
|---|---|
| train clinical | 2,615 visits / 248 patients, `visit_month` 0–108 |
| visits with CSF sample | 1,113 (1,068 with clinical labels; 45 sample visits without a clinical row) |
| proteins | 227 UniProt, 232,741 rows; ~209 proteins per sample visit |
| peptides | 968 peptides, 981,834 rows; ~882 peptides per sample visit |
| supplemental clinical | 2,223 visits / 771 patients, no proteins |
| visits per patient (clinical) | mean 10.5, median 10, max 17 |
| sample visits per patient | mean 4.3, median 4, max 9 |
| missing | `updrs_4` 39.7%, medication 50.7%, `updrs_1/2/3` <1% |
| visit gaps (months) | 6: 1,373; 12: 510; 3: 427; 24: 42; 18: 7 |
| controls (first non-zero `visit_month == 12`) | 54 / 248 (21.8%), UPDRS much lower (`updrs_3` mean 2.44 vs 22.45) |
| example test | 2 patients / 4 visits / 64 submission rows |

Key challenges:

- **Small sample, high dimension**: 248 patients vs 227 proteins + 968 peptides. A fourth-place "1000 random columns" experiment showed random features improved CV about as much as proteins, i.e. the protein signal is weak / hard to detect.
- **Missing labels**: `updrs_4` missing ~40%, controls rarely measured; the metric scores only observed rows.
- **Non-random visit process**: sicker patients visit every 6 months, mild/control patients every 12 months. This is the strongest competition signal and also the largest leakage / cohort-artifact source.
- **Train/test shift**: train has 248 patients; test is "less than 1,000 additional patients"; the public/private gap is large (top-5 public 53.44 vs private 60.18), so small-sample leaderboard scores overfit easily.

---

## 4. Metric

Official metric is SMAPE+1 (implemented as `smape_plus_1`; the first-place writeup also uses SMAPE+1):

```
SMAPE+1 = 100 * mean( |A - F| / ( (|A| + |F|)/2 + 1 ) )
```

- `A` = actual, `F` = forecast; lower is better.
- When `A = F = 0`, the numerator is 0; `+1` avoids 0/0.
- Future visits that never actually occurred are ignored by the official scorer.

Why lower is better: each term is a penalty — absolute error over a strictly positive denominator. An exact forecast adds zero; every miss adds a positive amount. Scaling by the average magnitude makes the penalty symmetric under swapping observation and forecast; the `+1` keeps the denominator positive even when both scores are zero. A 2-point miss matters more at the low end of the scale (predicting 6 for a true 4 costs 33.3; predicting 22 for a true 20 costs 9.1).

---

## 5. Key finding: the signal is in visit dates / cohort

### 5.1 First place: ignores proteins entirely

The first-place solution states: "The winning solution fully ignores the results of the blood tests." Features: `visit_month`, forecast horizon, target prediction month, whether blood was drawn, whether supplemental data, visits at months 6/18/48, count of prior non-annual visits, target index. CV uses leave-one-patient-out; an LGB 87-class classifier plus an NN are averaged, with SMAPE+1 used to select the point.

### 5.2 Fourth place: 11 visit-date booleans + MLP

Visit dates become 3-state booleans: `v24 = 1` known visit, `v24 = 0` known no visit, `v24 = -1` unknown (future, since current `visit_month < 24`). Features: `visit_month` + `v0, v6, v12, v18, v24, v36, v48, v60, v72, v84`. A single MLP (10 hidden layers x 24 units, ReLU, MAE) reached CV 55.0 / Public 54.9 / Private 60.1. Crucially, `-1` means "unknown", not 0 — a legal causal encoding.

### 5.3 Fifth place: the control cohort

The 248 patients split into 3 groups; the third group (first non-zero visit at 0/12/24, lowest UPDRS, almost no `updrs_4`) is very likely a healthy control cohort. Rule: `first non-zero visit_month == 12` implies control. A model using only cohort group + prediction month reached Public 54.7. At month 0 you do not yet know whether a patient is a control; the causal version must encode this as unknown.

### 5.4 Proteins: report the negative result

- First place: many protein/peptide methods tried, no CV gain; final model uses none.
- Fourth place: 1000 random columns improved CV about as much as proteins → 248 patients cannot stably detect a weak protein signal.
- 89th place: visit_month + 200 peptides + SVR + bagging gave only ~+0.3 CV.

Conclusion: proteins are not useless, but at this sample size and metric their increment is small and unstable. Report this honestly rather than overselling a protein model.

---

## 6. Protocol position and strict inference boundary

The project treats reconstructing a patient's historical visit window from the full clinical table as information beyond the input boundary — a leakage — under the restricted setting that allows only current-visit information. The main experiments therefore mask the history window and ask whether current proteins beat the strongest no-history baseline.

This is a protocol stance and a research question to validate, not a claim that all original Kaggle winners were cheating. It does not claim "adding proteins achieves SOTA"; "SOTA-like" means the best reproducible baseline under the same restricted protocol.

Allowed inputs: current `visit_month`, current protein/peptide measurements, current sample quality/missingness, requested target/horizon/target_month, trained model parameters, and preprocessing parameters fit only on training folds.

Forbidden in the main experiments: past/future visits, reconstructed windows, `gap/prior_count`, inferred history groups, current or past UPDRS as features, and patient ID as a numeric prediction feature.

Evaluations compare only on the same scoring rows, metric formula, postprocessing, and clearly stated training scope. Bootstrap resampling is paired by patient, not by row.

---

## 7. Verified results (SMAPE+1, lower is better)

| Experiment | Scoring rows | Score |
|---|---:|---:|
| Original regression MLP, with clinical history | 12,578 | 55.249 |
| Original distribution MLP + SMAPE decision, with clinical history | 12,578 | 54.746 |
| Original distribution MLP, no-history retrain, current visit only | 12,578 | 63.993 |
| Same no-history model, top-method comparison row set | 12,520 | 64.038 |
| First-place-style LGB classification distribution, no-history retrain | 12,520 | 63.916 |
| First-place-style NN, no-history retrain | 12,520 | 64.129 |
| First-place-style equal blend, no-history retrain | 12,520 | 63.998 |
| Fourth-place-style MLP, no-history retrain | 12,520 | 64.739 |
| Fifth-place-style group model, groups fully masked, retrained | 12,520 | 64.881 |

A 63.916 vs 64.038 gap is only ~0.122, with a paired interval containing 0 — not a stable lead. The ~55 original scores must not be presented as no-history results; freezing an old model and masking inputs is a different experiment from retraining under restricted inputs.

Platform sanity checks (same setup, seed 42): median baseline 64.68; Ridge process 58.06; process MLP regression 55.25; process ordinal + SMAPE+1 decision head **54.74**; protein-only MLP 67.65; process+protein MLP 61.55. On non-control rows, random 5-fold ordinal 54.28 vs cohort-held-out 61.45 (gap ~7.2), which exposes a cohort-specific shortcut.

Detailed records: see the [experiment report index](experiment_reports_index.md).

---

## 8. Reproduction entry point

For a fresh clone, place the official data in `amp_data/`, install `requirements.txt`, and use the prerequisite-building entry point:

```bash
python scripts/reproduce_handoff.py --backend python-audit
```

This creates a separate workspace under `runs/teammate_reproduction/`, rebuilds ignored prerequisite models, and preserves published reports. `python-audit` is an explicit portable Python-level guard, **not OS-enforced isolation**; on macOS use `--backend macos` for the system sandbox. Use `--prepare-only` to check data and prepare a clean workspace without training, and `--resume` to skip completed stages. Use a new `--workdir` when source, data, or backend changes.

The runner executes stages in order: `original → leakage → top → isolated → nohistory`. Raw data, participant-level predictions, weights, and `runs/` are not committed. See the [usage guide](usage_guide.md) for config details and GPU setup.

---

## 9. References

- [Competition overview](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction)
- [Competition evaluation](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/overview/evaluation)
- [1st place solution](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411505) and [code](https://www.kaggle.com/dott1718/amp-model-stack3)
- [4th place solution](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411398) and [code](https://www.kaggle.com/code/cdeotte/4th-place-solution-public-54-9-private-60-1)
- [5th place: find the control group](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411388) and [code](https://www.kaggle.com/code/ambrosm/pdpp-linear-and-isotonic-groups)
- [89th non-leaky solution](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411561)
