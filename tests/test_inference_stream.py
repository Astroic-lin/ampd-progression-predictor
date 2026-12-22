import numpy as np
import pytest

from ampd.inference_stream import StreamProcessFeatures, features_for_events


def event(patient, month):
    return {"visit_id": f"{patient}_{month}", "patient_id": patient, "visit_month": month}


def test_future_metadata_not_needed_for_current_features():
    events = [event(1, 0), event(1, 12), event(1, 24)]
    full, _, names = features_for_events(events, [0, 6, 12, 24])
    prefix, _, _ = features_for_events(events[:1], [0, 6, 12, 24])
    np.testing.assert_array_equal(full[0], prefix[0])
    assert full[0, names.index("control")] == -1
    assert full[0, names.index("v12")] == -1
    assert full[1, names.index("control")] == 1


def test_other_patient_history_cannot_change_features():
    mixed, ids, _ = features_for_events([event(1, 0), event(2, 6), event(1, 12)], [0, 6, 12])
    alone, _, _ = features_for_events([event(1, 0), event(1, 12)], [0, 6, 12])
    np.testing.assert_array_equal(mixed[ids.index("1_12")], alone[-1])


def test_current_only_ignores_all_previous_events():
    mixed, _, names = features_for_events([event(1, 0), event(1, 6), event(1, 12)], [0, 6, 12], "current_only")
    alone, _, _ = features_for_events([event(1, 12)], [0, 6, 12], "current_only")
    np.testing.assert_array_equal(mixed[-1], alone[0])
    assert mixed[-1, names.index("v0")] == -1
    assert mixed[-1, names.index("prior_count")] == -1


def test_inference_rejects_clinical_labels_and_cohort_fields():
    for field in ["updrs_1", "y_true", "cohort", "fold", "has6"]:
        with pytest.raises(ValueError, match="exactly"):
            StreamProcessFeatures([0, 6, 12]).update({**event(1, 0), field: 1})


def test_out_of_order_and_duplicate_events_are_rejected():
    stream = StreamProcessFeatures([0, 6, 12])
    stream.update(event(1, 6))
    with pytest.raises(ValueError, match="chronological"):
        stream.update(event(1, 0))
    with pytest.raises(ValueError, match="Duplicate"):
        stream.update(event(1, 6))
