import numpy as np
import pandas as pd

from ampd.data.clinical import add_cohorts, build_process_features, build_samples


def make_clinical():
    rows = []
    for pid, visits in [(1, [0, 3, 6, 12]), (2, [0, 12, 24]), (3, [0, 6, 12])]:
        for m in visits:
            rows.append(
                {
                    "uid": f"t_{pid}",
                    "patient_id": pid,
                    "visit_id": f"{pid}_{m}",
                    "visit_month": m,
                    "is_supplemental": 0,
                    "updrs_1": float(m // 6),
                    "updrs_2": float(m // 6),
                    "updrs_3": float(m // 6),
                    "updrs_4": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_cohorts():
    df = add_cohorts(make_clinical())
    assert df[df.uid == "t_1"].cohort.iloc[0] == "frequent"
    assert df[df.uid == "t_2"].cohort.iloc[0] == "control"
    assert df[df.uid == "t_3"].cohort.iloc[0] == "annual"


def test_causal_v_booleans():
    df = add_cohorts(make_clinical())
    base = df[(df.uid == "t_1") & (df.visit_month == 12)].copy()
    X, names = build_process_features(
        base,
        df,
        {
            "months": [0, 6, 12, 18, 24],
            "include_control": True,
            "include_gap": True,
            "include_prior_count": True,
            "include_visit_month": True,
        },
    )
    d = dict(zip(names, X[0]))
    assert d["v0"] == 1.0
    assert d["v6"] == 1.0
    assert d["v12"] == 1.0
    assert d["v18"] == -1.0
    assert d["v24"] == -1.0
    assert d["control"] == 0.0
    assert d["gap"] == 6.0
    assert d["prior_count"] == 3.0
    assert d["visit_month"] == 12.0


def test_control_unknown_before_12():
    df = add_cohorts(make_clinical())
    base = df[(df.uid == "t_2") & (df.visit_month == 0)].copy()
    X, names = build_process_features(
        base,
        df,
        {"months": [0, 6, 12, 18, 24], "include_control": True, "include_gap": True, "include_prior_count": True, "include_visit_month": True},
    )
    d = dict(zip(names, X[0]))
    assert d["control"] == -1.0
    assert d["v12"] == -1.0
    assert d["gap"] == -1.0


def test_sample_history_vs_clinical_history():
    df = add_cohorts(make_clinical())
    base = df[(df.uid == "t_1") & (df.visit_month == 12)].copy()
    cfg = {
        "months": [0, 6, 12, 18, 24],
        "visit_source": "sample",
        "include_control": True,
        "include_gap": True,
        "include_prior_count": True,
        "include_visit_month": True,
    }
    Xs, names = build_process_features(base, df, cfg, protein_visits=["1_0", "1_12"])
    ds = dict(zip(names, Xs[0]))
    assert ds["v6"] == 0.0
    assert ds["gap"] == 12.0
    assert ds["prior_count"] == 1.0

    cfg["visit_source"] = "clinical"
    Xc, names = build_process_features(base, df, cfg, protein_visits=["1_0", "1_12"])
    dc = dict(zip(names, Xc[0]))
    assert dc["v6"] == 1.0
    assert dc["gap"] == 6.0
    assert dc["prior_count"] == 3.0


def test_targets_and_masks():
    df = add_cohorts(make_clinical())
    base = df[(df.uid == "t_1") & (df.visit_month == 0)].copy()
    s = build_samples(df, base, ["updrs_1"], [0, 6, 12, 24], list(df.visit_id))
    assert s.loc[0, "y_updrs_1_0"] == 0.0
    assert s.loc[0, "m_updrs_1_0"] == 1
    assert s.loc[0, "m_updrs_1_24"] == 0
