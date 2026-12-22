import numpy as np
import pandas as pd

from ampd.top_history_mask import current_process, prediction_grid, group_from_current, group_predictions
from scripts.run_top_history_ablation import training_long


def event(patient, month):
    return {"visit_id": f"{patient}_{month}", "patient_id": patient, "visit_month": month}


def test_zero_history_current_row_independent_of_other_events():
    alone = current_process([event(1,12)], [0,6,12,24])[0]
    together = current_process([event(1,0),event(1,6),event(1,12),event(2,24)], [0,6,12,24])[2]
    np.testing.assert_array_equal(alone,together)
    np.testing.assert_array_equal(alone[:4],[-1,-1,1,-1])
    np.testing.assert_array_equal(alone[4:7],[-1,-1,-1])


def test_prediction_grid_uses_current_month_and_requested_future_only():
    first,fourth,month,target,horizon = prediction_grid([event(1,6)], [0,6,12,18,24,36,48,60,72,84])
    assert first.shape == (16,21) and fourth.shape == (16,11)
    np.testing.assert_array_equal(horizon[:4],[0,6,12,24])
    np.testing.assert_array_equal(fourth[:4,0],[6,12,18,30])
    assert (fourth[:,2] == 1).all()  # current v6
    assert (fourth[:,3] == -1).all()  # v12 stays unknown for all horizons
    np.testing.assert_array_equal(target,np.repeat(np.arange(4),4))


def test_current_group_never_infers_health_from_annual_visit():
    np.testing.assert_array_equal(group_from_current([0,6,12,18,24],"current_signal"),
                                  ["unknown","ill","unknown","ill","unknown"])
    assert set(group_from_current([0,6,12,18,24])) == {"unknown"}


def test_training_features_ignore_targets_and_retrospective_cohort():
    sample = pd.DataFrame({"uid":["t_1"],"patient_id":[1],"visit_id":["1_0"],
                           "visit_month":[0],"has_protein":[1],"cohort":["control"]})
    for t in ["updrs_1","updrs_2","updrs_3","updrs_4"]:
        for h in [0,6,12,24]: sample[f"y_{t}_{h}"] = 1.
    frame,x,x4 = training_long(sample)
    sample.cohort = "frequent"
    sample.loc[:,sample.columns.str.startswith("y_")] = 80.
    _,changed,changed4 = training_long(sample)
    np.testing.assert_array_equal(x,changed)
    np.testing.assert_array_equal(x4,changed4)
    assert set(frame.group) == {"unknown"}


def test_group_prediction_current_signal_uses_no_health_assignment():
    params = [{"target":"updrs_1","group":"unknown","type":"constant","values":[3.]},
              {"target":"updrs_1","group":"ill","type":"linear","values":[[4.,.1]]}]
    pred = group_predictions(params,np.array([6,12]),np.array([0,0]),np.array([12,12]),"current_signal")
    np.testing.assert_array_equal(pred,[6.,3.])
