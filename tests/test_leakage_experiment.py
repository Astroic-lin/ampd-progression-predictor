import numpy as np
import pandas as pd

from ampd.data.clinical import add_cohorts, build_samples, HORIZONS, TARGETS
from scripts.run_leakage_experiment import features, predictions


def fixture():
    records = []
    for patient, months in [(1, [0, 6, 12]), (2, [0, 12]),
                            (3, [0, 6, 12]), (4, [0, 12])]:
        for month in months:
            records.append({"patient_id": patient, "uid": f"t_{patient}",
                            "visit_id": f"{patient}_{month}", "visit_month": month,
                            "is_supplemental": 0,
                            **{target: float(patient + month) for target in TARGETS}})
    clinical = add_cohorts(pd.DataFrame(records))
    protein = pd.DataFrame({"P1": np.arange(len(clinical)) + 1.0}, index=clinical.visit_id)
    samples = build_samples(clinical, clinical, TARGETS, HORIZONS, list(protein.index))
    return clinical, protein, samples


def test_future_perturbation_changes_only_invalid_calendar_features():
    clinical, protein, samples = fixture()
    base = samples[samples.visit_month == 0].reset_index(drop=True)
    full, _ = features(base, clinical, protein, protein)
    truncated, _ = features(base, clinical[clinical.visit_month == 0], protein, protein)
    np.testing.assert_array_equal(full["causal_api"], truncated["causal_api"])
    assert not np.array_equal(full["INVALID_future_visits"], truncated["INVALID_future_visits"])


def test_fold_preprocessing_excludes_validation_and_oof_is_complete(tmp_path):
    clinical, protein, samples = fixture()
    X = samples[["visit_month"]].to_numpy(float)
    assignment = (samples.patient_id % 2).to_numpy()
    frame = predictions(samples, X, assignment, "month", 100.0, tmp_path)
    n_observed = samples[[f"y_{t}_{h}" for t in TARGETS for h in HORIZONS]].notna().sum().sum()
    assert len(frame) == n_observed
    assert not frame.duplicated(["visit_id", "target", "horizon"]).any()
    for fold in [0, 1]:
        state = np.load(tmp_path / f"fold_{fold}_preprocess.npz")
        train, valid = state["train_rows"], state["valid_rows"]
        assert not (set(samples.iloc[train].uid) & set(samples.iloc[valid].uid))
        np.testing.assert_array_equal(state["fit_rows"], train)
        np.testing.assert_allclose(state["mean"], X[train].mean(axis=0))


def test_global_preprocessing_control_is_explicitly_contaminated(tmp_path):
    clinical, protein, samples = fixture()
    X = samples[["visit_month"]].to_numpy(float)
    assignment = (samples.patient_id % 2).to_numpy()
    predictions(samples, X, assignment, "INVALID_global_preprocess", 100.0, tmp_path)
    for fold in [0, 1]:
        state = np.load(tmp_path / f"fold_{fold}_preprocess.npz")
        assert set(state["valid_rows"]).issubset(set(state["fit_rows"]))
