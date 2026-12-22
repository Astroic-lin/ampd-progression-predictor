import numpy as np
import pandas as pd

from ampd.evaluation.metrics import aggregate_metrics, mae, prediction_frame, smape_plus_1


def test_smape_edges():
    assert smape_plus_1([0.0], [0.0]) == 0.0
    assert np.isclose(smape_plus_1([0.0], [1.0]), 66.666666, atol=1e-4)
    assert np.isclose(smape_plus_1([1.0], [3.0]), 66.666666, atol=1e-4)
    assert smape_plus_1([2.0, 2.0], [2.0, 2.0]) == 0.0


def test_mae():
    assert mae([1.0, 2.0], [2.0, 4.0]) == 1.5


def test_prediction_frame_and_aggregate():
    meta = pd.DataFrame(
        {
            "uid": ["t_1"],
            "patient_id": [1],
            "visit_id": ["1_0"],
            "visit_month": [0],
            "cohort": ["frequent"],
            "is_supplemental": [0],
            "fold": [0],
        }
    )
    Y = np.array([[1.0, 2.0]])
    P = np.array([[2.0, 2.0]])
    M = np.array([[1.0, 0.0]])
    cols = ["y_updrs_1_0", "y_updrs_1_6"]
    df = prediction_frame(Y, P, M, meta, cols)
    assert len(df) == 1
    assert df.iloc[0]["target"] == "updrs_1"
    assert df.iloc[0]["horizon"] == 0
    metrics = aggregate_metrics(df, bootstrap=0)
    assert "smape_plus_1" in metrics
