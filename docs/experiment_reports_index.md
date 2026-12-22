# Experiment Reports Index

Each experiment keeps its original record — protocol, checks, OOF summaries, and `REPORT.md` — in its own directory under `experiments/` and `audits/`. These are the evidence chain for the results summarized in the [project brief](project_brief.md) and [research plan](research_plan.md). Nothing here is moved or rewritten; this page only indexes the reports with one-line conclusions.

All scores are pooled out-of-fold SMAPE+1 (lower is better) unless noted.

## Experiment reports

### [Isolated inference](../experiments/isolated_inference_2026-11-10/REPORT.md)

Re-evaluation of the original models under an input boundary that forbids raw training tables from entering inference. Under that boundary the original 54.746 is no longer a valid restricted-inference score: freezing the old model and masking clinical history gives 77.483, while retraining under the restricted input gives 64.621 with arrived sample-event history and 63.993 with the current visit only. The original models depend heavily on clinical-history inputs.

### [Unified patient-level 5-fold and leakage controls](../experiments/leakage_2026-11-10/REPORT.md)

A deliberate leakage-control experiment with a fixed Ridge and row set. Future-visit indicators inflate the score by 2.742 points (59.239 → 56.497); revealing the final inferred group early inflates it by 2.236. Causal visit history beats month-only by 5.544; adding proteins worsens by 2.939 and peptide aggregates by 3.445. This is an intentional invalid-protocol diagnostic, not evidence about the original top teams.

### [Local adaptations of top-ranked methods](../experiments/top_methods_2026-11-10/REPORT.md)

On the same 248 patients / 12,520 observed labels, the best point estimate is a fifth-place-style group model at 55.086, below the 58.301 Ridge at the same expanded training origins (paired CI [1.959, 4.594]). A fourth-place-style deep MLP scores 55.666 and a first-place-style classification distribution 55.388. The same LightGBM distribution drops from 65.189 (mean) to 55.388 under the SMAPE+1 optimal integer decision — a 9.801-point gain from the decision rule alone.

### [Top methods with zero history window](../experiments/top_nohistory_2026-11-10/REPORT.md)

With all history masked and models retrained, the five main methods land in 63.916–64.881 and do not retain the earlier ~55 performance: first-place-style distribution 63.916, NN 64.129, equal blend 63.998, fourth-place-style MLP 64.739, fifth-place-style group model 64.881. The new LightGBM's 63.916 is only 0.122 below the same-row no-history distribution model (64.038), with a paired CI containing zero.

### [Original-config reproduction assessment](../experiments/original_configs_2026-11-10/ASSESSMENT.md)

Re-running the original configs on current data reproduces the historical numbers (process MLP 55.249; process ordinal + SMAPE decision 54.746) and discusses the limitations of that protocol: checkpoint/early-stopping selection on the same outer fold, the use of full clinical history, and the restriction to 12,578 scoring rows.

## Audit report

### [Leakage review of public top-five solutions](../audits/top5_leakage_2026-11-10/REPORT.md)

Review of the publicly available top-five solutions against the real data. Conclusion: the top five cannot be uniformly labeled as peeking at the future or reading test labels; they jointly exploit the strong association between visit scheduling and disease severity / inferred patient group. Beyond that, the third place's public "CV" is not an independent patient split, the fourth place's submission code implements no CV, and the first/second places have source or training evidence gaps. `sources/` holds third-party code snapshots used only for auditing.

---

## How to read the evidence

- `protocol.json` records the config, row set, source hashes, and isolation backend for each run.
- `checks.json` / `artifact_validation.json` / `completed.json` record invariant checks and completion status.
- `summary.csv` / `comparison.csv` / `breakdown.csv` hold the machine-readable result tables.
- `REPORT.md` is the human-readable write-up; `metrics.json` (in `runs/`, not committed) holds per-run detail.
- `folds.csv` at the repository root is the single source of patient folds; per-experiment fold copies are not needed.
