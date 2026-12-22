import pandas as pd

from ampd.data.splits import fold_ids, make_folds


def make_patients(n=30):
    rows = []
    cohorts = ["control", "frequent", "annual"]
    for i in range(n):
        rows.append(
            {
                "uid": f"t_{i}",
                "patient_id": i,
                "cohort": cohorts[i % 3],
                "is_supplemental": 0,
            }
        )
    return pd.DataFrame(rows)


def test_patient_kfold():
    p = make_patients()
    folds = make_folds(p, {"scheme": "patient_kfold", "n_splits": 5, "seed": 42, "stratify_by": "cohort"})
    assert set(folds["uid"]) == set(p["uid"])
    assert folds["fold"].min() >= 0
    assert folds["fold"].nunique() == 5
    for f in fold_ids(folds):
        sub = folds[folds["fold"] == f]
        assert sub["uid"].is_unique


def test_cohort_heldout():
    p = make_patients()
    folds = make_folds(p, {"scheme": "cohort_heldout", "seed": 42})
    assert folds["fold"].nunique() == 3
    for f, g in folds.groupby("fold"):
        assert g["cohort"].nunique() == 1
