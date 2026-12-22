"""Verify specific leakage claims against the downloaded public code and local data.

This runs selected, reviewed feature-building functions, never model loading or
submission code. It does not reproduce leaderboard scores or train neural nets.
"""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
USE = [0, 6, 12, 18, 24, 36, 48, 60, 72, 84]
TARGETS = [f"updrs_{i}" for i in range(1, 5)]


def source(rank):
    return (HERE / "sources" / f"rank{rank}.py").read_text()


def functions(rank, names, namespace):
    selected = [node for node in ast.parse(source(rank)).body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(rank), "exec"), namespace)


def cell(rank, number):
    text = source(rank)
    marker = f"# %% Original notebook cell {number} (code)\n"
    return text.split(marker, 1)[1].split("# %% Original notebook cell ", 1)[0]


def main():
    # The published notebooks predate pandas' chained-assignment deprecation.
    warnings.filterwarnings("ignore", category=FutureWarning)
    clinical = pd.read_csv(ROOT / "amp_data/train_clinical_data.csv")
    proteins = pd.read_csv(ROOT / "amp_data/train_proteins.csv")
    supplemental = pd.read_csv(ROOT / "amp_data/supplemental_clinical_data.csv")
    result = {
        "scope": "Selected feature checks and split checks, not full model/CV reproduction",
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "data": {"clinical_rows": len(clinical), "patients": clinical.patient_id.nunique(),
                 "train_supplemental_patient_overlap": len(set(clinical.patient_id) & set(supplemental.patient_id))},
        "data_sha256": {name: hashlib.sha256((ROOT / "amp_data" / name).read_bytes()).hexdigest()
                        for name in ["train_clinical_data.csv", "train_proteins.csv", "supplemental_clinical_data.csv"]},
    }
    patients_with6 = set(clinical.loc[clinical.visit_month == 6, "patient_id"])
    at12 = clinical.loc[clinical.visit_month == 12].copy()
    at12["observed_visit_at6"] = at12.patient_id.isin(patients_with6)
    result["data"]["month12_updrs_medians_by_observed_month6_visit"] = {
        str(bool(group)): {"patients": len(rows),
                           **{target: float(rows[target].median()) for target in TARGETS}}
        for group, rows in at12.groupby("observed_visit_at6")
    }

    ns = {}
    functions(2, ["have_month"], ns)
    checks = 0
    for patient, rows in clinical.groupby("patient_id"):
        visits = sorted(set(rows.visit_month))
        for base in visits:
            past = {patient: [m for m in visits if m <= base]}
            all_visits = {patient: visits}
            for month in USE:
                a = ns["have_month"](base, patient, month, past)
                b = ns["have_month"](base, patient, month, all_visits)
                assert a == b
                if month > base:
                    assert a == -1
                checks += 1
    result["rank2"] = {"have_month_checks": checks, "future_visit_dependence_found": False,
                       "training_cv_available": False,
                       "note": "Public notebook loads pretrained weights; training split and preprocessing cannot be certified."}

    ns = {"pd": pd, "np": np}
    functions(3, ["get_smape", "get_diff"], ns)
    wide = proteins.pivot(index=["visit_id", "patient_id", "visit_month"], columns="UniProt", values="NPX").reset_index()
    normalized = ns["get_smape"](wide.copy(), wide.copy(), False)
    perturbed = wide.copy()
    cols = [c for c in wide if c not in ["visit_id", "patient_id", "visit_month"]]
    perturbed.loc[perturbed.visit_month > 0, cols] *= 1000
    altered = ns["get_smape"](perturbed.copy(), perturbed.copy(), False)
    baseline = wide.visit_month == 0
    changed = ~np.isclose(normalized.loc[baseline, cols], altered.loc[baseline, cols], equal_nan=True)
    assert changed.any()
    history = clinical[["patient_id", "visit_month", "visit_id"]].copy()
    history["add_flg"] = 0
    full_groups = ns["get_diff"](history.copy())
    group_checks = 0
    for month in sorted(history.visit_month.unique()):
        truncated = ns["get_diff"](history[history.visit_month <= month].copy())
        actual = truncated.loc[truncated.visit_month == month, "visit_month_cummin_group"]
        expected = full_groups.loc[full_groups.visit_month == month, "visit_month_cummin_group"]
        assert actual.equals(expected)
        group_checks += len(actual)
    result["rank3"] = {"baseline_protein_visits": int(baseline.sum()),
                       "baseline_cells_changed_by_modifying_only_future_proteins": int(changed.sum()),
                       "baseline_rows_changed": int(changed.any(axis=1).sum()),
                       "get_diff_prefix_checks": group_checks,
                       "note": "get_smape uses full reference means; causal grouping alone does not make the complete pipeline causal. No assertion about resulting leaderboard score."}

    ns = {"pd": pd, "np": np, "df1": clinical.copy(), "df2": proteins.copy(),
          "PATS": clinical.patient_id.unique(), "USE": USE, "TARS": TARGETS}
    with contextlib.redirect_stdout(io.StringIO()):
        for number in [8, 9, 10]:
            exec(cell(4, number), ns)
        original = ns["df2"].copy()
        future_checks = 0
        for month in USE:
            mask = original.visit_month < month
            assert (original.loc[mask, f"v{month}"] == -1).all()
            future_checks += int(mask.sum())
        exec(cell(4, 12), ns)
    augmented = pd.DataFrame(ns["rows"])
    visit_sets = clinical.groupby("patient_id").visit_month.apply(set).to_dict()
    invalid = []
    for i, row in augmented.iterrows():
        observed = [row[f"v{m}"] for m in USE]
        possible = []
        for horizon in [0, 6, 12, 24]:
            base = row.visit_month - horizon
            if base not in visit_sets[row.patient_id]:
                continue
            expected = [-1 if m > base else int(m in visit_sets[row.patient_id]) for m in USE]
            if observed == expected:
                possible.append(base)
        if not possible:
            invalid.append(int(i))
    assert not invalid
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell(4, 15), ns)
    assert not (set(ns["FEATURES"]) & set(TARGETS + ["patient_id"]))
    train_cell = cell(4, 21)
    result["rank4"] = {"pre_augmentation_rows": len(original), "future_mask_checks": future_checks,
                       "augmented_rows": len(augmented), "rows_without_causal_history_interpretation": len(invalid),
                       "uses_all_rows_each_repeat": "train_idx = np.arange(len(data))" in train_cell,
                       "active_validation_data": any("validation_data" in line and not line.lstrip().startswith("#")
                                                     for line in train_cell.splitlines()),
                       "note": "Full-data scaling is valid for final training. A new held-out CV must fit scaling separately inside each training fold."}

    ns = {"pd": pd, "np": np, "trcli": clinical.set_index("visit_id"),
          "trpro": proteins.set_index("visit_id")}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell(5, 19), ns)
    df = ns["df"]
    base0 = df.visit_month_x == 0
    assert set(df.loc[base0, "group"]) == {"unknown"}
    groups = df.patient_id
    overlaps = [len(set(groups.iloc[a]) & set(groups.iloc[b]))
                for a, b in GroupKFold(n_splits=10).split(df, groups=groups)]
    assert not any(overlaps)
    changes = 0
    for patient, rows in clinical.groupby("patient_id"):
        visits = sorted(set(rows.visit_month))
        for base in visits:
            past = [m for m in visits if m <= base]
            group = "unknown"
            for month in past:
                group = ns["update_group"](group, month)
            # Appending/removing strictly future visits cannot enter this loop.
            actual = df[(df.patient_id == patient) & (df.visit_month_x == base)]
            assert actual.empty or set(actual.group) == {group}
            changes += len(actual)
    result["rank5"] = {"expanded_samples": len(df), "base_month0_samples": int(base0.sum()),
                       "base_month0_group": "unknown", "patient_overlaps_per_fold": overlaps,
                       "history_prefix_comparisons": changes,
                       "note": "Training groups update chronologically; whole-patient EDA groups are not the model inputs at baseline."}
    # Separately examine the training/API support difference documented in the
    # project: clinical training contains extra 3/9/... month visits.
    support_mismatch = []
    for patient, rows in clinical.groupby("patient_id"):
        visits = sorted(set(rows.visit_month))
        for base in [m for m in visits if m in USE]:
            full, api = "unknown", "unknown"
            for month in [m for m in visits if m <= base]:
                full = ns["update_group"](full, month)
                if month in USE:
                    api = ns["update_group"](api, month)
            if full != api:
                support_mismatch.append({"patient_id": int(patient), "base": int(base),
                                         "clinical_group": full, "api_supported_group": api})
    result["rank5"]["clinical_vs_USE_history_group_mismatches"] = len(support_mismatch)
    result["rank5"]["clinical_vs_USE_history_examples"] = support_mismatch[:5]

    (HERE / "checks.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
