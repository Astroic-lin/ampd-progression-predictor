"""Fixed-protocol patient-level leakage ablations; invalid controls stay here.

Run from the repository root with a Python environment containing numpy, pandas,
scikit-learn, pyyaml and matplotlib. No neural-network dependency is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "amp-leakage-matplotlib"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from ampd.data.clinical import (
    HORIZONS, TARGETS, add_cohorts, build_process_features, build_protein_features,
    build_samples, load_clinical, load_peptides, load_proteins,
)
from ampd.data.preprocess import FeaturePreprocessor
from ampd.evaluation.metrics import aggregate_metrics


MONTHS = [0, 6, 12, 18, 24, 36, 48, 60, 72, 84]
ARMS = [
    ("median", "训练折目标中位数", True),
    ("month", "仅月份 Ridge", True),
    ("protein_month", "月份+蛋白 Ridge", True),
    ("peptide_month", "月份+肽段聚合 Ridge", True),
    ("causal_api", "因果访视历史 Ridge（API月份）", True),
    ("causal_api_protein", "因果历史+蛋白 Ridge", True),
    ("causal_api_peptide", "因果历史+肽段聚合 Ridge", True),
    ("causal_clinical", "因果历史 Ridge（完整临床月份）", True),
    ("causal_sample", "因果历史 Ridge（仅采血访视）", True),
    ("INVALID_future_visits", "无效：未来访视标志", False),
    ("INVALID_future_control", "无效：提前知道最终组别", False),
    ("INVALID_global_preprocess", "无效：全量预处理", False),
    ("INVALID_visit_split", "无效：按访视随机分折", False),
]
CONFIG = {"months": MONTHS, "include_control": True, "include_gap": True,
          "include_prior_count": True, "include_visit_month": True}


def save_json(value, path):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def features(samples, clinical, protein, peptide):
    api = clinical[clinical.visit_month.isin(MONTHS)]
    process, names = build_process_features(samples, api, CONFIG)
    full, _ = build_process_features(samples, clinical, CONFIG)
    sample, _ = build_process_features(samples, clinical, {**CONFIG, "visit_source": "sample"},
                                       protein_visits=list(protein.index))
    prot, prot_names = build_protein_features(samples, protein, {"log1p": True})
    pep, pep_names = build_protein_features(samples, peptide, {"log1p": True}, prefix="pep")
    month = samples[["visit_month"]].to_numpy(dtype=float)
    future = process.copy()
    lists = api.groupby("uid").visit_month.apply(set).to_dict()
    for i, row in enumerate(samples.itertuples()):
        for j, m in enumerate(MONTHS):
            if m > row.visit_month:
                future[i, j] = float(m in lists[row.uid])
    future_control = process.copy()
    eventual = clinical.groupby("uid").cohort.first().eq("control")
    future_control[:, names.index("control")] = samples.uid.map(eventual).astype(float)
    arrays = {
        "median": month, "month": month,
        "protein_month": np.c_[month, prot], "peptide_month": np.c_[month, pep],
        "causal_api": process, "causal_api_protein": np.c_[process, prot],
        "causal_api_peptide": np.c_[process, pep], "causal_clinical": full,
        "causal_sample": sample, "INVALID_future_visits": future,
        "INVALID_future_control": future_control,
        "INVALID_global_preprocess": np.c_[process, prot],
        "INVALID_visit_split": process,
    }
    feature_names = {"process": names, "protein": prot_names, "peptide": pep_names}
    return arrays, feature_names


def check_information_boundaries(samples, clinical, protein, X):
    # Remove every patient's future relative to each batch of base months.
    comparisons = 0
    for month in sorted(samples.visit_month.unique()):
        mask = (samples.visit_month == month).to_numpy()
        history = clinical[clinical.visit_month.isin(MONTHS) & (clinical.visit_month <= month)]
        truncated, _ = build_process_features(samples[mask], history, CONFIG)
        np.testing.assert_array_equal(truncated, X["causal_api"][mask])
        comparisons += int(mask.sum())
    # Held-out labels are not feature inputs, including cohort metadata in samples.
    corrupted = clinical.copy()
    corrupted[TARGETS] = -99999
    check, _ = build_process_features(samples, corrupted[corrupted.visit_month.isin(MONTHS)], CONFIG)
    np.testing.assert_array_equal(check, X["causal_api"])
    protein_truncated = protein.loc[protein.index.isin(samples.visit_id)]
    check, _ = build_protein_features(samples, protein_truncated, {"log1p": True})
    np.testing.assert_array_equal(check, X["protein_month"][:, 1:])
    return {"causal_history_prefix_rows_checked": comparisons,
            "labels_changed_features_unchanged": True,
            "current_visit_protein_selection_checked": True}


def predictions(samples, array, assignment, arm, alpha, output):
    targets = [f"y_{target}_{h}" for target in TARGETS for h in HORIZONS]
    Y = samples[targets].to_numpy(dtype=float)
    pred = np.full_like(Y, np.nan)
    fold_audit = []
    all_pre = None
    if arm == "INVALID_global_preprocess":
        all_pre = FeaturePreprocessor().fit(array)
    for fold in sorted(set(assignment)):
        train = np.flatnonzero(assignment != fold)
        valid = np.flatnonzero(assignment == fold)
        overlap = set(samples.iloc[train].uid) & set(samples.iloc[valid].uid)
        if arm != "INVALID_visit_split":
            assert not overlap
        pre = all_pre or FeaturePreprocessor().fit(array[train])
        xtr, xva = pre.transform(array[train]), pre.transform(array[valid])
        fit_rows = np.arange(len(samples)) if all_pre else train
        # Save fitted parameters and explicit row assignments for external audit.
        np.savez_compressed(output / f"fold_{fold}_preprocess.npz", impute=pre.impute_values_,
                            mean=pre.mean_, std=pre.std_, fit_rows=fit_rows,
                            train_rows=train, valid_rows=valid)
        for j, target in enumerate(targets):
            observed = np.isfinite(Y[train, j])
            y = Y[train, j][observed]
            value = float(np.median(y)) if len(y) else 0.0
            if arm == "median" or target.startswith("y_updrs_4_") or len(y) < 2:
                pred[valid, j] = value
            else:
                model = Ridge(alpha=alpha, solver="cholesky")
                model.fit(xtr[observed], y)
                pred[valid, j] = model.predict(xva)
        fold_audit.append({"fold": int(fold), "train_base_visits": len(train),
                           "valid_base_visits": len(valid), "patient_overlap": len(overlap),
                           "preprocessor_fit_rows": len(fit_rows)})
    # Fixed metric-aware rounding is specified before fitting; no threshold search.
    pred = np.rint(np.clip(pred, 0, None))
    assert np.isfinite(pred).all()
    i, j = np.where(np.isfinite(Y))
    oof = samples.iloc[i][["uid", "patient_id", "visit_id", "visit_month", "cohort"]].reset_index(drop=True)
    oof["fold"] = assignment[i]
    oof["target"] = [targets[k].rsplit("_", 1)[0][2:] for k in j]
    oof["horizon"] = [int(targets[k].rsplit("_", 1)[1]) for k in j]
    oof["y_true"] = Y[i, j]
    oof["y_pred"] = pred[i, j]
    oof["error"] = 200 * np.abs(oof.y_true - oof.y_pred) / (np.abs(oof.y_true) + np.abs(oof.y_pred) + 2)
    oof.to_csv(output / "oof.csv", index=False)
    save_json(fold_audit, output / "fold_audit.json")
    return oof


def bootstrap(frames, n_boot):
    # Cluster totals preserve the row-weighted metric and paired model comparisons.
    reference = frames["causal_api"]
    patients = sorted(reference.uid.unique())
    n = reference.groupby("uid").size().reindex(patients).to_numpy()
    totals = np.column_stack([df.groupby("uid").error.sum().reindex(patients).to_numpy()
                              for df in frames.values()])
    weights = np.random.default_rng(42).multinomial(len(patients), np.full(len(patients), 1 / len(patients)), n_boot)
    boot = weights @ totals / (weights @ n)[:, None]
    ref = list(frames).index("causal_api")
    result = {}
    for j, name in enumerate(frames):
        ci = np.percentile(boot[:, j], [2.5, 97.5])
        delta_ci = np.percentile(boot[:, j] - boot[:, ref], [2.5, 97.5])
        result[name] = {"ci_low": float(ci[0]), "ci_high": float(ci[1]),
                        "delta_vs_causal": float(frames[name].error.mean() - reference.error.mean()),
                        "delta_ci_low": float(delta_ci[0]), "delta_ci_high": float(delta_ci[1])}
    comparisons = []
    pairs = [("month", "median"), ("protein_month", "month"), ("peptide_month", "month"),
             ("causal_api", "month"), ("causal_api_protein", "causal_api"),
             ("causal_api_peptide", "causal_api"), ("causal_clinical", "causal_api"),
             ("causal_sample", "causal_api"), ("INVALID_future_visits", "causal_api"),
             ("INVALID_future_control", "causal_api"),
             ("INVALID_global_preprocess", "causal_api_protein"),
             ("INVALID_visit_split", "causal_api")]
    for current, reference in pairs:
        i, j = list(frames).index(current), list(frames).index(reference)
        low, high = np.percentile(boot[:, i] - boot[:, j], [2.5, 97.5])
        comparisons.append({"arm": current, "reference": reference,
                            "delta": float(frames[current].error.mean() - frames[reference].error.mean()),
                            "ci_low": float(low), "ci_high": float(high)})
    return result, pd.DataFrame(comparisons)


def table_markdown(df):
    columns = list(df.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in row) + " |")
    return "\n".join(lines)


def draw(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summary.iloc[::-1].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1, 1]})
    for i, row in s.iterrows():
        color = "#147d64" if row.valid else "#c05a21"
        axes[0].errorbar(row.smape_plus_1, i,
                         xerr=[[row.smape_plus_1 - row.ci_low], [row.ci_high - row.smape_plus_1]],
                         fmt="o", color=color, capsize=3)
        axes[1].errorbar(row.delta_vs_causal, i,
                         xerr=[[row.delta_vs_causal - row.delta_ci_low], [row.delta_ci_high - row.delta_vs_causal]],
                         fmt="o", color=color, capsize=3)
    axes[0].set_yticks(range(len(s)), s.arm)
    axes[1].set_yticks(range(len(s)), [""] * len(s))
    axes[1].axvline(0, color="gray", lw=1)
    axes[0].set_xlabel("OOF SMAPE+1 (lower is better)")
    axes[1].set_xlabel("Difference vs causal_api (negative is better)")
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Fixed Ridge, shared patient 5-fold; orange = invalid diagnostic controls\n95% patient-cluster bootstrap intervals; 2,000 resamples")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def run(args):
    report = Path(args.report)
    artifacts = Path(args.output)
    if (report / "summary.csv").exists():
        raise FileExistsError("Completed report exists; choose a new --report and --output for another run")
    report.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    # Written before data building/model fitting, so all comparisons are declared.
    protocol = {
        "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "objective": "Quantify process features, proteomics and deliberate leakage under shared patient folds",
        "arms": [{"name": a, "description": d, "valid": v} for a, d, v in ARMS],
        "alpha": 100.0, "hyperparameter_search": False, "seed": 42,
        "base_visits": "Protein sampled, present in clinical table, month in fixed MONTHS",
        "history_months": MONTHS, "train_and_eval_base_rows": "Identical for every arm",
        "targets": TARGETS, "horizons": HORIZONS, "supplemental": False,
        "folds": "Existing root folds.csv, reused without regeneration",
        "primary_metric": "Row-weighted pooled OOF SMAPE+1, actual observed labels only",
        "postprocess": "Nonnegative clip then numpy round; UPDRS4 uses training-fold horizon-specific median in all arms",
        "peptides": "log1p mean PeptideAbundance per visit and UniProt, not full sequence features",
        "bootstrap": {"unit": "patient", "paired": True, "n_resamples": 2000, "seed": 42,
                      "limitation": "Fixed fitted OOF predictions; does not refit models or estimate training/split variability"},
        "cohort_stress": "Leave each retrospective rule-defined cohort out; month, causal_api, causal_api_protein",
        "invalid_controls": "Diagnostics only; never eligible final models",
        "script_sha256": digest(__file__), "folds_sha256": digest(ROOT / "folds.csv"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "artifacts": str(artifacts),
    }
    save_json(protocol, report / "protocol.json")
    clinical = add_cohorts(load_clinical(args.data))
    protein = load_proteins(args.data)
    peptide = load_peptides(args.data, "protein_mean")
    base = clinical[clinical.visit_id.isin(protein.index) & clinical.visit_month.isin(MONTHS)].copy()
    samples = build_samples(clinical, base, TARGETS, HORIZONS, list(protein.index))
    assert samples.visit_id.is_unique
    samples.to_csv(artifacts / "samples.csv", index=False)
    folds = pd.read_csv(ROOT / "folds.csv")
    assert folds.uid.is_unique and len(folds) == 248
    assert set(clinical.uid) == set(folds.uid)
    assignment = samples.uid.map(folds.set_index("uid").fold).to_numpy(dtype=int)
    assert set(assignment) == set(range(5))
    folds.to_csv(report / "folds.csv", index=False)
    arrays, names = features(samples, clinical, protein, peptide)
    checks = check_information_boundaries(samples, clinical, protein, arrays)
    checks.update({"patients_total": clinical.patient_id.nunique(), "patients_evaluated": samples.uid.nunique(),
                   "base_visits": len(samples), "same_folds_for_valid_arms": True,
                   "data_sha256": {p: digest(Path(args.data) / p) for p in
                                   ["train_clinical_data.csv", "train_proteins.csv", "train_peptides.csv"]}})
    save_json(names, report / "feature_names.json")
    frames = {}
    summaries = []
    for arm, description, valid in ARMS:
        folder = artifacts / arm
        folder.mkdir(exist_ok=True)
        current = assignment.copy()
        if arm == "INVALID_visit_split":
            for fold, (_, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(samples)):
                current[va] = fold
        frame = predictions(samples, arrays[arm], current, arm, protocol["alpha"], folder)
        if frames:
            reference = frames["median"]
            pd.testing.assert_frame_equal(frame[["visit_id", "target", "horizon", "y_true"]],
                                          reference[["visit_id", "target", "horizon", "y_true"]])
        frames[arm] = frame
        metric = aggregate_metrics(frame, bootstrap=0)
        save_json(metric, folder / "metrics.json")
        fold_scores = list(x["smape_plus_1"] for x in metric["per_fold"].values())
        summaries.append({"arm": arm, "description": description, "valid": valid,
                          "features": arrays[arm].shape[1], "n_rows": len(frame),
                          "smape_plus_1": metric["smape_plus_1"], "mae": metric["mae"],
                          "fold_mean": float(np.mean(fold_scores)), "fold_std": float(np.std(fold_scores, ddof=1))})
        print(f'{arm}: SMAPE+1={metric["smape_plus_1"]:.4f} MAE={metric["mae"]:.4f}', flush=True)
    ci, comparisons = bootstrap(frames, 2000)
    comparisons.to_csv(report / "comparisons.csv", index=False)
    summary = pd.DataFrame([{**row, **ci[row["arm"]]} for row in summaries])
    summary.to_csv(report / "summary.csv", index=False)
    breakdown = []
    for arm, frame in frames.items():
        for scope in ["fold", "target", "horizon", "cohort"]:
            for key, g in frame.groupby(scope):
                breakdown.append({"arm": arm, "scope": scope, "group": key, "n_rows": len(g),
                                  "smape_plus_1": float(g.error.mean()), "mae": float(np.abs(g.y_true-g.y_pred).mean())})
    pd.DataFrame(breakdown).to_csv(report / "breakdown.csv", index=False)
    save_json({**checks, "same_scoring_rows_all_arms": True, "observed_target_rows": len(frames["median"])}, report / "checks.json")
    heldout = []
    for cohort in sorted(samples.cohort.unique()):
        is_valid = (samples.cohort == cohort).to_numpy()
        # The helper uses both partitions as held-out exactly once; retain only the
        # requested cohort predictions. Each selected prediction was fit excluding it.
        split = is_valid.astype(int)
        for arm in ["month", "causal_api", "causal_api_protein"]:
            folder = artifacts / "cohort_heldout" / cohort / arm
            folder.mkdir(parents=True, exist_ok=True)
            frame = predictions(samples, arrays[arm], split, arm, protocol["alpha"], folder)
            frame = frame[frame.cohort == cohort]
            frame.to_csv(folder / "heldout.csv", index=False)
            ordinary = frames[arm][frames[arm].cohort == cohort].error.mean()
            heldout.append({"heldout_cohort": cohort, "arm": arm, "n_rows": len(frame),
                            "patient_cv_same_cohort": ordinary, "cohort_heldout_smape": frame.error.mean(),
                            "gap": frame.error.mean() - ordinary})
    heldout = pd.DataFrame(heldout)
    heldout.to_csv(report / "cohort_heldout.csv", index=False)
    print("Cohort stress tests complete", flush=True)
    draw(summary, report / "comparison.png")
    display = summary[["description", "smape_plus_1", "fold_std", "delta_vs_causal", "delta_ci_low", "delta_ci_high"]].copy()
    display.columns = ["实验", "OOF SMAPE+1", "折间SD", "相对因果历史差值", "差值95%CI下界", "差值95%CI上界"]
    text = f"""# 统一患者级 5-fold：访视过程与泄漏对照实验

本轮全部使用预先固定的 Ridge(alpha=100)，没有搜索超参数、选择最佳 epoch 或读取 Kaggle 隐藏标签。结果限定于这些特征和这个模型，不是前五名模型的重新复现。

评估使用现有 folds.csv 的五折，{samples.uid.nunique()} 名可评分患者、{len(samples)} 个采血起点、{len(frames['median'])} 个实际观测标签。起点月份固定为公开方案使用的 {MONTHS}。各组训练和评分使用同一批起点；缺失目标不插值，supplemental 不加入。所有模型的 UPDRS-4 都固定使用训练折相应跨度的中位数，输出统一非负截断和四舍五入。

{table_markdown(display)}

差值 = 当前实验减 causal_api；负值表示误差更低。95% CI 是 2,000 次患者级配对 bootstrap，保持同一患者所有记录一起抽样。它是对固定 OOF 预测的抽样区间，没有包含重新训练或更换分折造成的波动，也未做多重比较校正；13 组均完整报告，不按结果筛选。

以下为预先指定的直接配对比较，尤其全量预处理组以相同特征的 causal_api_protein 为参照：

{table_markdown(comparisons)}

`INVALID_` 组仅用于泄漏诊断，不能作为有效模型分数。前三个无效组沿用患者折；按访视随机分折组故意改变划分，使同一患者进入训练与验证。全量预处理组应与 causal_api_protein 比较；未来访视、未来组别和按访视分折组应与 causal_api 比较。

临床完整历史与仅采血历史是可见信息范围的敏感性对照：前者包含额外临床访视，后者丢弃未采血访视，不能不加说明地视作同一 API 输入。肽段版本仅使用每次访视按 UniProt 聚合的平均肽段丰度，未检验所有序列特征与模型。

## 队列留出压力测试

队列是依据完整随访模式回顾性推断的分组，仅用于划分和误差统计，不作为模型的完整组别输入。此测试同时改变人群分布和训练样本量，差值不应全部归因于泄漏。

{table_markdown(heldout)}

## 复查材料

- [固定实验协议](protocol.json)在模型拟合前写入，包含脚本/分折哈希和依赖版本。
- [完整汇总](summary.csv)、[直接配对比较](comparisons.csv)、[目标/跨度/队列/分折明细](breakdown.csv)、[队列留出](cohort_heldout.csv)、[检查结果](checks.json)。
- [结果图](comparison.png)。
- 原始 OOF、每折预处理参数及明确的拟合/训练/验证行索引保存在 `{artifacts}`，数据与运行文件均未加入 Git。

复现：`python scripts/run_leakage_experiment.py --output runs/leakage_replication --report experiments/leakage_replication`。依赖版本见仓库根目录 requirements.txt；必须使用本地 amp_data 和原始 folds.csv。
"""
    (report / "REPORT.md").write_text(text)
    save_json({"completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
               "summary_sha256": digest(report / "summary.csv"), "protocol_sha256": digest(report / "protocol.json")},
              report / "completed.json")
    print(f"Report: {report / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="amp_data")
    parser.add_argument("--output", default="runs/leakage_2026-11-10")
    parser.add_argument("--report", default="experiments/leakage_2026-11-10")
    with threadpool_limits(limits=1):
        run(parser.parse_args())
