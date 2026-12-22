# Research Plan

## 1. What "research-grade" means

Research-grade is not "the most complex model" or "the highest leaderboard score". It means:

1. **A falsifiable research question**: not "I will predict UPDRS" but "how much of UPDRS predictability comes from the visit process / cohort structure versus protein biology?"
2. **Explicit hypotheses + pre-registration**: write H1/H2, the primary metric, the split, and exclusion criteria before running experiments, so the story is not changed after seeing results.
3. **Rigorous validation**: patient-level split, cold-start, cohort-held-out, fixed seed, the same row set, confidence intervals / significance tests.
4. **Dialogue with the literature**: what is new relative to existing work, not a repeat of a Kaggle notebook.
5. **Honest negative results**: if proteins add nothing, report that rather than tuning until it looks like they do.
6. **Reproducibility**: code, folds, environment, hyperparameters, and random seeds all available.

Not chasing SOTA is fine: a new validation framework + a new decision method + a robust negative result is a solid contribution.

---

## 2. Research questions

### RQ1 (empirical / validation)

**How much of AMP-PD predictive performance comes from the visit process / cohort structure versus CSF proteins/peptides? Does the protein signal survive cohort-held-out evaluation?**

- H1a: process-only models (visit dates + causal cohort state) significantly outperform protein-only models and approach the CV of top competition solutions.
- H1b: adding proteins/peptides to the process model gives little or no improvement, and even less under cohort-held-out.
- H1c: patient-level 5-fold is optimistic relative to cohort-held-out; the gap quantifies a cohort-specific shortcut.

### RQ2 (method / decision theory)

**For ordinal UPDRS, what is the SMAPE+1-optimal point prediction? Does a prediction distribution + SMAPE+1 decision head beat ordinary regression?**

- H2a: the SMAPE+1 optimum is not the conditional mean/median but a weighted-median-like decision obtainable by enumerating integer candidates.
- H2b: an ordinal/multiclass distribution + SMAPE+1 decision head beats MAE/Ridge regression, especially at low/zero scores and on `updrs_4`.
- H2c: SMAPE+1 induces systematic underestimation (because the denominator contains `|F|`); quantify the bias and discuss clinical implications per target/horizon.

### RQ3 (optional, exploratory)

**After removing the cohort shortcut, can the protein signal be recovered?**

- Train a protein encoder with group DRO / an adversarial cohort classifier and evaluate on cohort-held-out.
- If there is still no increment, that is a robust negative result; if there is, it is a meaningful positive result.
- If time is limited, leave this to future work so RQ1/RQ2 are not affected.

---

## 3. Contributions relative to competition replication

1. **Decision-theoretic SMAPE+1 head**. The first-place solution used "classification distribution + pick the SMAPE+1-optimal point" as a heuristic; we formalize it:
   - given `p(y|x)`, `y in {0,...,Ymax}`;
   - for each candidate `c`, compute `E[SMAPE+1(c)]`;
   - select `c* = argmin_c sum_y p(y|x) * |y-c| / ((y+c)/2 + 1)`;
   - derive properties (not median/mean; preference for low/zero scores; relation to rounding);
   - run calibration + ablation to show the gain comes from the decision rule, not extra parameters.

2. **Cohort-held-out benchmark**. The fifth-place solution found 3 cohorts; we turn that into an evaluation protocol: patient-level 5-fold plus leave-one-cohort-out, reporting the gap to quantify how much the cohort shortcut contributes.

3. **Process vs biology decomposition**. Rather than stacking another protein model: process-only / biology-only / combined models; fix process and measure the biology increment `Δ`; use random-column / permutation controls to judge whether `Δ` is significant; conclude rigorously that proteins give no stable increment at the current sample size.

4. **Pre-registration + reproducibility**. Write the research questions, hypotheses, metric, split, exclusion criteria, and main comparisons before running; attach the checklist to the report.

Do not claim absolute novelty. The defensible wording is: "to our knowledge, on AMP-PD / this dataset, combining the SMAPE+1 decision rule with cohort-held-out evaluation has not been systematically studied."

---

## 4. Method design

### 4.1 Cohort definition (for evaluation, not a test-time feature)

Rule-based (from the fifth-place finding):

- control: first non-zero `visit_month == 12`
- frequent: first non-zero `visit_month < 12` and a 6-month visit exists
- annual: first non-zero `visit_month < 12` but mainly 12-month visits

Sensitivity analysis: K-means (k=3) on the visit-month 0/1 vectors to check whether conclusions depend on the rule definition. Cohort labels are only for splitting/analysis; model features may use only causal visit history (future = unknown).

### 4.2 Features

Process features (causal): `visit_month`; `v0, v6, v12, v18, v24, v36, v48, v60, v72, v84` (1 = known visit, 0 = known no visit, -1 = unknown future); control state (-1 = unknown for t<12, 0 = patient, 1 = control); gap to last visit, number of prior visits, target month `t+h`, horizon `h`; optionally whether a past 6/18-month visit occurred and the count of past non-annual visits.

Biology features: 227 proteins (`log1p(NPX)` + training-fold standardization, optional PCA / sparse ridge); 968 peptides aggregated to protein means/std, top-variance, or 200-dim std-scaled; missingness indicators and sample-quality proxies. Only current and past samples are used; future samples are unavailable.

### 4.3 Models

Baselines: global median / median per target x horizon; process-only Ridge / SVR; biology-only Ridge; process + biology Ridge.

Main models: process MLP (10x24 or 2x64, ReLU, MAE / SMAPE+1 loss); ordinal distribution model (ordinal logistic, LightGBM multiclass, or MLP softmax over `0..Ymax`); the SMAPE+1 decision head (core contribution); optionally LGBM classification + decision head, and group DRO / adversarial cohort for RQ3.

### 4.4 SMAPE+1 decision head (implementation)

For each sample `x`, target, and horizon:

1. the model outputs `p(y|x)`, `y = 0..Ymax` (e.g. `updrs_3` to 86);
2. for `c = 0..Ymax` compute `score(c) = sum_y p(y|x) * |y-c| / ((y+c)/2 + 1)`;
3. select `c* = argmin score(c)`;
4. compare with mean, median, rounded mean, and MAE regression;
5. analyze the distribution of `c*`, its bias (underestimation?), and its relation to true scores.

The head only changes how a distribution becomes a point prediction; it does not change model capacity, so any gain should be attributed to the decision rule rather than more parameters.

---

## 5. Validation design

### 5.1 Primary: patient-level 5-fold

Split by `patient_id` into 5 folds; fixed seed 42; output `folds.csv`. Stratify by control vs patient (optionally by visit frequency). For each held-out patient use only current/past information; UPDRS is scoring-only. All models use the same row set; report overall / per-target / per-horizon / per-fold mean±std.

### 5.2 Secondary: leave-one-cohort-out

Three cohorts (control / frequent / annual); hold each out in turn. This is a "new cohort generalization" stress test, closer to deployment than random patient CV. Expect process models to degrade; if proteins carry real signal their relative contribution should rise. Report the random-CV vs cohort-held-out gap.

### 5.3 Statistical tests

- 5-fold x 5 seeds (or at least 3 seeds); report mean±std.
- Paired bootstrap (1000 resamples) on per-row absolute error or per-patient SMAPE, with 95% CI.
- Wilcoxon signed-rank / paired t-test (aggregated per patient) for model comparison.
- Protein increment: permutation test (shuffle protein features within training folds, 20 repeats) or random-column control.
- Multiple comparisons: Bonferroni / FDR where many models are compared.

### 5.4 Leakage checklist

- [ ] patient-level split, not by visit
- [ ] held-out patient UPDRS never enters features
- [ ] future v-boolean = -1, not 0/1
- [ ] future proteins/peptides unavailable; only past groups cached
- [ ] imputer/scaler/PCA/feature selection fit on training folds only
- [ ] cohort label used only for split/analysis, not as a test-time feature (unless causal)
- [ ] hyperparameter search inside inner folds; final 5-fold untouched for tuning
- [ ] report all pre-registered experiments, including failed ones

---

## 6. Experiment matrix

| ID | Question | Features | Model | Evaluation | Expected |
|---|---|---|---|---|---|
| E0 | baseline | median | — | 5-fold | 65.3 |
| E1 | H1a | process | Ridge/SVR | 5-fold | 57–58 |
| E2 | H1a | biology | Ridge | 5-fold | 64–65 |
| E3 | H1b | process+biology | Ridge | 5-fold | 57–58 (small increment) |
| E4 | H1c | process | Ridge | cohort-held-out | degrades |
| E5 | H1c | process+biology | Ridge | cohort-held-out | degrades; smaller protein gain |
| E6 | H2a/b | process | ordinal + SMAPE head | 5-fold | 55–57 |
| E7 | H2b | process | ordinal + mean/median/round | 5-fold | control |
| E8 | H2c | process | bias analysis | 5-fold | underestimation |
| E9 | H3 | process+biology | group DRO / adversarial | cohort-held-out | exploratory |
| E10 | ablation | process subsets | Ridge | 5-fold | quantify features |

Core report tables: (1) data/cohort statistics; (2) main results E0–E7, 5-fold + cohort-held-out; (3) ablations (process features, biology features, decision head); (4) significance tests / confidence intervals. Figures: cohort visit patterns; SMAPE+1 vs prediction bias; per-target/horizon error.

---

## 7. Platform first-pass results (CPU, seed 42)

| Experiment | Row set | SMAPE+1 | MAE |
|---|---|---|---|
| median baseline | all 12,578 | 64.68 | 6.29 |
| Ridge process + updrs_4 median | all 12,578 | 58.06 | 5.36 |
| process MLP regression | all 12,578 | 55.25 | 5.23 |
| process ordinal + SMAPE+1 head | all 12,578 | **54.74** | 5.30 |
| protein-only MLP | all 12,578 | 67.65 | 6.44 |
| process + protein MLP | all 12,578 | 61.55 | 5.77 |
| Ridge process, cohort-held-out | non-control 10,718 | 57.80 | 6.25 |
| process ordinal, cohort-held-out | non-control 10,718 | 61.45 | 6.39 |
| process MLP, cohort-held-out | non-control 10,718 | 62.42 | 6.65 |

Apples-to-apples (frequent+annual only, 10,718 rows): process ordinal random 54.28 → cohort-held-out 61.45 (gap +7.2); process MLP 54.94 → 62.42 (gap +7.5); Ridge process 58.06 → 57.80 (gap ~0, but a lower starting point).

Interpretation: (1) the visit-process signal is strong — process-only drops from median 64.68 to 54.74; (2) proteins add nothing here — protein-only 67.65 is worse than median and process+protein 61.55 is worse than process-only; (3) cohort-held-out exposes a generalization problem — neural models lose ~7 points when the cohort changes, suggesting they learn cohort-specific visit patterns rather than transferable biology; (4) the SMAPE+1 decision head helps — ordinal + head 54.74 < regression 55.25 without extra parameters.

### visit_source ablation (base visits are protein visits)

| Visit history | Model | Overall | Control |
|---|---|---:|---:|
| clinical (all visits) | process MLP | 55.59 | 57.13 |
| sample (CSF visits only) | process MLP | 63.92 | 100.37 |
| sample (CSF visits only) | process ordinal | 62.75 | 92.37 |

Using sample-only history breaks the control rule (117 predicted controls vs 54 by the clinical rule), because many controls have sparse sample visits (0/48/60) whose first non-zero sample is not month 12. The 54.74 CV relies on clinical-only visits to identify cohorts; if the hidden test API exposes only sample visits, that CV is optimistic and must be re-evaluated with sample history.

### control ablation

| Setting | With control | Without control | Delta |
|---|---:|---:|---:|
| clinical history, base all, MLP | 55.25 | 55.38 | +0.13 |
| clinical history, base protein, MLP | 55.59 | 55.75 | +0.16 |
| sample history, base protein, MLP | 63.92 | 63.92 | 0.00 |
| sample history, base protein, ordinal | 62.75 | 62.97 | +0.22 |

Removing control does not fix the sample-history gap; the gap comes from the whole visit-history distribution, not the control flag alone.

Next round (by priority): repeat random 5-fold with 5x5 seeds to give CIs for 54.74 / 55.25; bootstrap CIs for cohort-held-out folds, per cohort; tune MLP regularization to shrink the cohort gap; add protein PCA / strong regularization / permutation control to confirm the negative result; run leave-control-out as an extreme OOD case; compare the SMAPE+1 head with mean/median/round to quantify the decision rule itself.

---

## 8. Pre-registration checklist

Fill this in before running the final experiments.

**Research questions**

- RQ1: how much of the predictive performance comes from the visit process / cohort structure vs CSF proteomics?
- RQ2: what is the SMAPE+1-optimal point prediction for ordinal UPDRS, and does a distributional + decision-theoretic head beat standard regression?

**Hypotheses**

- H1a: process-only > protein-only on patient-level 5-fold CV.
- H1b: adding proteomics to process gives small/no improvement, especially under cohort-held-out.
- H1c: patient-level CV is optimistic vs cohort-held-out.
- H2a: the SMAPE+1 optimum is not the conditional mean/median.
- H2b: ordinal distribution + SMAPE+1 decision head improves over MAE/Ridge.
- H2c: SMAPE+1 induces systematic underestimation.

**Primary metric**: SMAPE+1, overall OOF; secondary: per-target, per-horizon, MAE, bootstrap 95% CI.

**Splits (fixed before modeling)**: patient-level 5-fold stratified by cohort, seed 42, file `folds.csv`; cohort-held-out with `holdout_cohorts = [frequent, annual]`, plus leave-control-out as an OOD stress test; no visit-level split.

**Main comparisons**: (1) median baseline; (2) process-only Ridge / MLP; (3) protein-only Ridge / MLP; (4) process + protein; (5) process + ordinal distribution + SMAPE+1 decision head; (6) leakage ablation with future v-booleans as 0/1 instead of -1 (invalid; only to quantify leakage).

**Exclusion / missing data rules**: only observed targets are scored; missing targets are masked; base visits for evaluation must have a CSF sample; no test-patient clinical history and no future visits as features.

**Stopping / reporting rules**: report all pre-registered comparisons, including negative results; never change the primary metric after seeing results; hyperparameter search inside training folds; final 5-fold untouched for tuning; bootstrap 1000 for final CIs, 200 for quick runs.

**What would falsify the main claim**: if protein-only beats process-only on cohort-held-out, or adding protein gives a consistent significant gain across seeds/cohorts, the "process dominates" claim is false; if the ordinal decision head does not beat MAE/Ridge across seeds, H2b is false.

---

## 9. Reading list

**Metric / decision theory (RQ2)**

1. Kolassa, S. (2020). *Why the "best" point forecast depends on the error or accuracy measure.* International Journal of Forecasting. https://doi.org/10.1016/j.ijforecast.2019.02.017
2. Gneiting, T. (2011). *Making and Evaluating Point Forecasts.* JASA. https://doi.org/10.1198/jasa.2011.r10138
3. Hyndman, R. J., & Koehler, A. B. (2006). *Another look at measures of forecast accuracy.* International Journal of Forecasting. https://doi.org/10.1016/j.ijforecast.2006.03.001
4. Goodwin, P., & Lawton, R. (1999). *On the asymmetry of the symmetric MAPE.* International Journal of Forecasting. https://doi.org/10.1016/S0169-2070(99)00007-2

**Informative visit process / longitudinal data (RQ1)**

5. Liang, Y., Lu, W., & Ying, Z. (2009). *Joint Modeling and Analysis of Longitudinal Data with Informative Observation Times.* Biometrics. https://doi.org/10.1111/j.1541-0420.2008.01104.x
6. Han, M., Song, X., & Sun, L. (2014). *Joint modeling of longitudinal data with informative observation times and dropouts.* Statistica Sinica. https://doi.org/10.5705/ss.2013.063

**Irregular time series / missingness (optional)**

7. Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). *Recurrent Neural Networks for Multivariate Time Series with Missing Values.* Scientific Reports. https://doi.org/10.1038/s41598-018-24271-9
8. Rubanova, Y., Chen, R. T. Q., & Duvenaud, D. (2019). *Latent ODEs for Irregularly-Sampled Time Series.* NeurIPS. https://arxiv.org/abs/1907.03907

**Cohort shift / domain generalization (RQ1/RQ3)**

9. Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). *Distributionally Robust Neural Networks for Group Shifts.* ICML. https://arxiv.org/abs/1911.08731
10. Arjovsky, M., Bottou, L., Gulrajani, I., & Lopez-Paz, D. (2019). *Invariant Risk Minimization.* https://arxiv.org/abs/1907.02893

**Parkinson / competition background**

11. Fereshtehnejad, S.-M., et al. (2015). *New Clinical Subtypes of Parkinson Disease and Their Longitudinal Progression.* JAMA Neurology. https://doi.org/10.1001/jamaneurol.2015.0703
12. Kirsch, L. C., Hausdorff, J. M., Dardov, V. J., et al. (2026). *Crowdsourcing and machine learning contests in Parkinson's disease research - when do they work?* Journal of Parkinson's Disease. https://doi.org/10.1177/1877718X261452116

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| 248 patients, ordinal model unstable | strong regularization, fewer parameters, 5x5 CV, report CIs |
| cohort definition subjective | rule-based + K-means sensitivity analysis; report both |
| protein negative result challenged as "bad features" | random-column / permutation controls; cite the fourth-place experiment |
| SMAPE+1 decision head overfits | nested CV; the head trains no parameters (uses only the distribution) |
| public notebook copying risk | cite ideas only, implement independently, disclose tool usage |

---

## 11. One-line summary

> This project is not "reproduce the Kaggle champion". It is: use cohort-held-out validation to expose the visit-process shortcut, then make a real methodological contribution with the SMAPE+1 decision rule, and finally answer "do proteins actually help?" with a rigorous negative result. This narrative does not depend on SOTA yet is substantive and explainable in a short talk.
