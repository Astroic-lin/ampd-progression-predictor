from pathlib import Path

import numpy as np
import pandas as pd

from ampd.top_methods import GroupTrends, decision_from_distribution, history_groups, load_fifth_optimizers
from scripts.run_top_methods import long_form


def test_decision_minimizes_expected_metric_instead_of_rounding_mean():
    p = np.array([[.6, 0., .4], [.1, .2, .7]])
    prediction = decision_from_distribution(p, candidates=3)
    brute = []
    for distribution in p:
        scores = [sum(distribution[y] * 200 * abs(y-c)/(y+c+2) for y in range(3)) for c in range(3)]
        brute.append(np.argmin(scores))
    np.testing.assert_array_equal(prediction, brute)
    assert prediction[0] != np.rint(p[0] @ np.arange(3))


def test_group_history_does_not_know_future_and_ill_is_sticky():
    clinical = pd.DataFrame({"uid": ["a"]*4, "visit_month": [0, 12, 18, 24]})
    samples = pd.DataFrame({"uid": ["a"]*4, "visit_month": [0, 12, 18, 24]})
    assert list(history_groups(samples, clinical, [0, 6, 12, 18, 24])) == ["unknown", "healthy", "ill", "ill"]
    for i, sample in samples.iterrows():
        truncated = clinical[clinical.visit_month <= sample.visit_month]
        assert history_groups(samples.iloc[[i]], truncated, [0, 6, 12, 18, 24])[0] == history_groups(samples.iloc[[i]], clinical, [0, 6, 12, 18, 24])[0]


def test_fifth_prediction_ignores_validation_labels_and_handles_unseen_months():
    functions = load_fifth_optimizers(Path("audits/top5_leakage_2026-11-10/sources/rank5.py"))
    training = pd.DataFrame({"target": ["updrs_1"]*4, "group": ["unknown", "unknown", "healthy", "healthy"],
                             "target_month": [0, 6, 12, 24], "y_true": [3., 4., 1., 2.]})
    model = GroupTrends(functions).fit(training)
    valid = pd.DataFrame({"target": ["updrs_1"]*3, "group": ["healthy"]*3,
                          "target_month": [6, 18, 108], "y_true": [99., 99., 99.]}, index=[7, 8, 9])
    first = model.predict(valid)
    valid.y_true = 0
    np.testing.assert_array_equal(first, model.predict(valid))
    assert np.isfinite(first).all() and (np.diff(first) >= 0).all()


def test_first_style_features_ignore_observed_target_values():
    samples = pd.DataFrame({"uid": ["a"], "patient_id": [1], "visit_id": ["1_0"],
                            "visit_month": [0], "cohort": ["control"], "has_protein": [1]})
    for target in ["updrs_1", "updrs_2", "updrs_3", "updrs_4"]:
        for horizon in [0, 6, 12, 24]:
            samples[f"y_{target}_{horizon}"] = 1.
    clinical = pd.DataFrame({"uid": ["a", "a"], "visit_month": [0, 12]})
    process = np.zeros((1, 14))
    _, original = long_form(samples, process, clinical)
    samples.loc[:, samples.columns.str.startswith("y_")] = 80.
    _, changed = long_form(samples, process, clinical)
    np.testing.assert_array_equal(original, changed)
