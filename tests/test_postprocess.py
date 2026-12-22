import pandas as pd

from ampd.evaluation.postprocess import updrs4_fallback


def test_updrs4_median_fallback():
    pred = pd.DataFrame(
        {
            "target": ["updrs_1", "updrs_4", "updrs_4"],
            "horizon": [0, 0, 6],
            "y_pred": [3.0, 9.0, 9.0],
        }
    )
    train = pd.DataFrame(
        {
            "y_updrs_1_0": [1.0, 2.0],
            "m_updrs_1_0": [1, 1],
            "y_updrs_4_0": [0.0, 0.0],
            "m_updrs_4_0": [1, 1],
            "y_updrs_4_6": [1.0, 3.0],
            "m_updrs_4_6": [1, 1],
        }
    )
    out = updrs4_fallback(pred, train, ["y_updrs_1_0", "y_updrs_4_0", "y_updrs_4_6"], ["m_updrs_1_0", "m_updrs_4_0", "m_updrs_4_6"], "median")
    assert out.loc[out.target == "updrs_4", "y_pred"].tolist() == [0.0, 2.0]
    assert out.loc[out.target == "updrs_1", "y_pred"].tolist() == [3.0]
