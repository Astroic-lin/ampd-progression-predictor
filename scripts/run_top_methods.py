"""Evaluate first/fourth/fifth-place inspired methods on frozen patient folds."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "amp-leakage-matplotlib"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# On this macOS environment Torch supplies the shared OpenMP runtime also used
# by LightGBM; load it before LightGBM instead of requiring a system install.
import torch
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ampd.data.clinical import add_cohorts, build_process_features, build_samples, load_clinical
from ampd.data.preprocess import FeaturePreprocessor
from ampd.evaluation.metrics import aggregate_metrics
from ampd.top_methods import (GroupTrends, decision_from_distribution, history_groups,
                             load_fifth_optimizers, nn_predict, rounded, smape, train_nn)
from scripts.run_leakage_experiment import MONTHS, CONFIG, TARGETS, HORIZONS, digest, save_json, table_markdown


METHODS = {
    "ridge_previous": "上轮 Ridge（采血起点训练）",
    "ridge_expanded": "Ridge（扩展临床起点训练）",
    "rank4_deep_mlp": "第四名式 10层×24 MLP",
    "rank5_group_trends": "第五名式分组线性/保序",
    "rank1_lgb_distribution": "第一名思路 LGB分类+SMAPE决策",
    "rank1_lgb_mean": "相同LGB分布取期望值",
    "rank1_smape_nn": "第一名思路 SMAPE神经网络",
    "rank1_equal_blend": "第一名思路 LGB/NN等权融合",
}
LGB_PARAMS = {"objective": "multiclass", "num_class": 87, "metric": "None",
              "learning_rate": .03, "num_leaves": 7, "max_depth": 3,
              "min_data_in_leaf": 30, "lambda_l2": 10., "max_bin": 63,
              "verbosity": -1, "num_threads": 1, "force_col_wise": True,
              "deterministic": True, "feature_pre_filter": False}


def long_form(samples, process, clinical):
    target_cols = [f"y_{t}_{h}" for t in TARGETS for h in HORIZONS]
    labels = samples[target_cols].to_numpy(float)
    i, j = np.where(np.isfinite(labels))
    frame = samples.iloc[i][["uid", "patient_id", "visit_id", "visit_month", "cohort"]].reset_index(drop=True)
    frame["target"] = [TARGETS[k // 4] for k in j]
    frame["horizon"] = [HORIZONS[k % 4] for k in j]
    frame["target_month"] = frame.visit_month + frame.horizon
    frame["y_true"] = labels[i, j]
    frame["group"] = history_groups(samples, clinical, MONTHS)[i]
    onehot = np.eye(4)[j // 4]
    features = np.c_[process[i], frame.target_month, frame.horizon,
                     samples.has_protein.to_numpy()[i], onehot]
    return frame, features


def source_cell(path, number):
    source = Path(path).read_text()
    return source.split(f"# %% Original notebook cell {number} (code)\n", 1)[1].split("# %% Original notebook cell ", 1)[0]


def fourth_training(clinical, raw_protein, source):
    namespace = {"pd": pd, "np": np, "df1": clinical.copy(), "df2": raw_protein.copy(),
                 "PATS": clinical.patient_id.unique(), "USE": MONTHS, "TARS": TARGETS}
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in [8, 9, 10, 12]:
            exec(source_cell(source, cell), namespace)
    df = pd.DataFrame(namespace["rows"])
    df["uid"] = "t_" + df.patient_id.astype(int).astype(str)
    return df


def fit_ridge(train_samples, train_x, eval_x):
    pre = FeaturePreprocessor().fit(train_x)
    a, b = pre.transform(train_x), pre.transform(eval_x)
    prediction = np.zeros((len(eval_x), 16))
    for j, (target, horizon) in enumerate((t, h) for t in TARGETS for h in HORIZONS):
        y = train_samples[f"y_{target}_{horizon}"].to_numpy(float)
        observed = np.isfinite(y)
        if target == "updrs_4" or observed.sum() < 2:
            prediction[:, j] = np.median(y[observed]) if observed.any() else 0.
        else:
            model = Ridge(alpha=100., solver="cholesky").fit(a[observed], y[observed])
            prediction[:, j] = model.predict(b)
    return prediction, pre


def lgb_metric(probabilities, dataset):
    prediction = decision_from_distribution(probabilities)
    return "smape_plus_1", smape(dataset.get_label(), prediction), False


def summarize(frames, report):
    patients = sorted(frames["ridge_previous"].uid.unique())
    counts = frames["ridge_previous"].groupby("uid").size().reindex(patients).to_numpy()
    totals = np.column_stack([g.groupby("uid").error.sum().reindex(patients) for g in frames.values()])
    weights = np.random.default_rng(42).multinomial(len(patients), np.full(len(patients), 1 / len(patients)), 2000)
    boot = weights @ totals / (weights @ counts)[:, None]
    summaries, details = [], []
    for j, (method, frame) in enumerate(frames.items()):
        metric = aggregate_metrics(frame, bootstrap=0)
        fold_values = [m["smape_plus_1"] for m in metric["per_fold"].values()]
        low, high = np.percentile(boot[:, j], [2.5, 97.5])
        lo, hi = np.percentile(boot[:, j] - boot[:, 0], [2.5, 97.5])
        summaries.append({"method": method, "description": METHODS[method], "n_rows": len(frame),
                          "smape_plus_1": metric["smape_plus_1"], "mae": metric["mae"],
                          "fold_std": float(np.std(fold_values, ddof=1)), "ci_low": low, "ci_high": high,
                          "delta_vs_previous": metric["smape_plus_1"] - frames["ridge_previous"].error.mean(),
                          "delta_ci_low": lo, "delta_ci_high": hi})
        for scope in ["fold", "target", "horizon", "cohort"]:
            for key, group in frame.groupby(scope):
                details.append({"method": method, "scope": scope, "group": key, "n_rows": len(group),
                                "smape_plus_1": float(group.error.mean())})
    comparison = []
    names = list(frames)
    for arm, reference in [("ridge_expanded", "ridge_previous"),
                           ("rank4_deep_mlp", "ridge_expanded"),
                           ("rank5_group_trends", "ridge_expanded"),
                           ("rank1_lgb_distribution", "rank1_lgb_mean"),
                           ("rank1_equal_blend", "ridge_expanded")]:
        i, j = names.index(arm), names.index(reference)
        lo, hi = np.percentile(boot[:, i] - boot[:, j], [2.5, 97.5])
        comparison.append({"method": arm, "reference": reference,
                           "delta": frames[arm].error.mean() - frames[reference].error.mean(),
                           "ci_low": lo, "ci_high": hi})
    summary = pd.DataFrame(summaries)
    summary.to_csv(report / "summary.csv", index=False)
    pd.DataFrame(details).to_csv(report / "breakdown.csv", index=False)
    pd.DataFrame(comparison).to_csv(report / "comparisons.csv", index=False)
    return summary, pd.DataFrame(comparison)


def run(args):
    report, output = Path(args.report), Path(args.output)
    if (report / "completed.json").exists():
        raise FileExistsError("Completed experiment exists; choose a new output/report directory")
    report.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = ROOT / "audits/top5_leakage_2026-11-10/sources"
    protocol = {
        "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "methods": METHODS, "outer_cv": "Unmodified folds.csv; same 12,520 scoring labels as previous experiment",
        "selection": "LGB rounds and first-style NN epochs selected on inner held-out patients only; then refit full outer training patients",
        "inner_split": "20% of outer training patients, seed 42+outer_fold, shared by LGB and NN",
        "rank4": {"hidden_layers": 10, "hidden_size": 24, "loss": "MAE", "batch": 32,
                  "schedule": "12 epochs Adam lr=.001 + fresh Adam 12 epochs lr=.0001",
                  "replicates_per_fold": 1, "framework": "PyTorch, replacing original TensorFlow",
                  "training": "Original public cells 8/9/10/12 augmentation, selecting training patients before scaling/training",
                  "selection": "Fixed original 24 epochs; no outer-label checkpoint selection"},
        "rank5": {"optimizers": "Original public fifth-place constant/linear/isotonic optimizers",
                  "history": "API-month prefix; unknown baseline; ill group stays ill",
                  "adaptation": "5 folds and common scoring rows; observed labels only; boundary-safe healthy step prediction"},
        "rank1": {"status": "Inspired by author writeup; original source unavailable, not exact winning reproduction",
                  "lgb_params": LGB_PARAMS, "max_boost_rounds": 300, "inner_early_stopping_rounds": 30,
                  "classes": 87, "decision": "Integer minimizing expected SMAPE+1 vs distribution mean ablation",
                  "nn": "64/64 ReLU + LeakyReLU output; Adam lr=.001 cosine horizon100; SMAPE+1 loss; batch256; max100 inner epochs; min30/patience20",
                  "blend": "0.5 LGB SMAPE-optimal point + 0.5 unrounded NN; fixed before scoring"},
        "training_scope": "First/fifth/Ridge-expanded use API-month clinical origins at/after first protein collection; evaluation origins remain protein-sampled only",
        "supplemental": False, "proteomics_values": False,
        "postprocess": "Nonnegative clip and numpy rounding. Only Ridge uses its previous fixed UPDRS4 median fallback; other methods learn all four targets.",
        "bootstrap": "2,000 paired patient-cluster resamples of fixed OOF predictions, seed42; no multiple-comparison correction or refitting",
        "seed": 42, "script_sha256": digest(__file__), "methods_sha256": digest(ROOT / "ampd/top_methods.py"),
        "sources_sha256": {f"rank{rank}": digest(sources / f"rank{rank}.py") for rank in [4, 5]},
        "folds_sha256": digest(ROOT / "folds.csv"),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "lightgbm": lgb.__version__},
    }
    save_json(protocol, report / "protocol.json")
    clinical = add_cohorts(load_clinical(args.data))
    raw_protein = pd.read_csv(Path(args.data) / "train_proteins.csv", usecols=["patient_id", "visit_id", "visit_month"])
    protein_visits = raw_protein.visit_id.unique().tolist()
    first = raw_protein.groupby("patient_id").visit_month.min()
    allowed = clinical.visit_month.isin(MONTHS)
    base_train = clinical[allowed & (clinical.visit_month >= clinical.patient_id.map(first))]
    base_eval = clinical[allowed & clinical.visit_id.isin(protein_visits)]
    train_samples = build_samples(clinical, base_train, TARGETS, HORIZONS, protein_visits)
    eval_samples = build_samples(clinical, base_eval, TARGETS, HORIZONS, protein_visits)
    history = clinical[allowed]
    train_process, feature_names = build_process_features(train_samples, history, CONFIG)
    eval_process, _ = build_process_features(eval_samples, history, CONFIG)
    train_long, train_x = long_form(train_samples, train_process, clinical)
    eval_long, eval_x = long_form(eval_samples, eval_process, clinical)
    assert train_long.y_true.between(0, 86).all()
    reference = pd.read_csv("runs/leakage_2026-11-10/causal_api/oof.csv")
    keys = ["uid", "visit_id", "target", "horizon", "y_true"]
    pd.testing.assert_frame_equal(eval_long[keys], reference[keys], check_dtype=False)
    folds = pd.read_csv(ROOT / "folds.csv")
    mapping = folds.set_index("uid").fold
    train_long["fold"] = train_long.uid.map(mapping)
    eval_long["fold"] = eval_long.uid.map(mapping)
    source4 = fourth_training(clinical, raw_protein, sources / "rank4.py")
    fifth_functions = load_fifth_optimizers(sources / "rank5.py")
    fourth_cols = ["visit_month"] + [f"v{m}" for m in MONTHS]
    fourth_eval_x = np.c_[eval_long.target_month, eval_x[:, :10]]
    assert len(source4) == 6139
    train_samples.to_csv(output / "training_samples.csv", index=False)
    train_long.to_csv(output / "training_long.csv", index=False)
    eval_long.to_csv(output / "evaluation_long.csv", index=False)
    folds.to_csv(report / "folds.csv", index=False)
    save_json({"training_origins": len(train_samples), "evaluation_origins": len(eval_samples),
               "training_labels": len(train_long), "evaluation_labels": len(eval_long),
               "rank4_augmented_rows": len(source4), "patient_count": len(folds),
               "data_sha256": {name: digest(Path(args.data) / name) for name in
                               ["train_clinical_data.csv", "train_proteins.csv"]}}, report / "data.json")
    predicted = {name: np.full(len(eval_long), np.nan) for name in METHODS if name != "ridge_previous"}
    selections, audits = [], []
    for fold in range(5):
        directory = output / f"fold_{fold}"
        directory.mkdir(exist_ok=True)
        tr = (train_long.fold != fold).to_numpy()
        va = (eval_long.fold == fold).to_numpy()
        outer_patients = sorted(train_long.loc[tr, "uid"].unique())
        inner_train_uids, inner_valid_uids = train_test_split(outer_patients, test_size=.2, random_state=42 + fold)
        inner_train = tr & train_long.uid.isin(inner_train_uids).to_numpy()
        inner_valid = tr & train_long.uid.isin(inner_valid_uids).to_numpy()
        assert not set(inner_train_uids) & set(inner_valid_uids)
        assert not set(outer_patients) & set(eval_long.loc[va, "uid"])
        save_json({"outer_train_patients": outer_patients, "outer_valid_patients": sorted(eval_long.loc[va, "uid"].unique()),
                   "inner_train_patients": inner_train_uids, "inner_valid_patients": inner_valid_uids}, directory / "splits.json")
        print(f"Fold {fold}: {tr.sum()} training labels, {va.sum()} held-out labels", flush=True)

        wide_train = train_samples.uid.map(mapping).ne(fold).to_numpy()
        wide_valid = eval_samples.uid.map(mapping).eq(fold).to_numpy()
        ridge, pre = fit_ridge(train_samples.loc[wide_train], train_process[wide_train], eval_process[wide_valid])
        observed = eval_samples.loc[wide_valid, [f"y_{t}_{h}" for t in TARGETS for h in HORIZONS]].notna().to_numpy()
        predicted["ridge_expanded"][va] = rounded(ridge)[observed]
        pre.save(directory / "ridge_preprocessor.pkl")

        group_model = GroupTrends(fifth_functions).fit(train_long.loc[tr].reset_index(drop=True))
        predicted["rank5_group_trends"][va] = group_model.predict(eval_long.loc[va].reset_index(drop=True))
        group_parameters = [{"target": t, "group": g, "type": spec[0],
                             "values": [np.asarray(x).tolist() for x in spec[1:]]}
                            for (t, g), spec in group_model.parameters.items()]
        save_json(group_parameters, directory / "rank5_parameters.json")
        print(f"Fold {fold}: fifth-place grouping fitted", flush=True)

        fourth_mask = source4.uid.map(mapping).ne(fold).to_numpy()
        pre4 = FeaturePreprocessor().fit(source4.loc[fourth_mask, fourth_cols].to_numpy())
        pre4.std_ *= np.sqrt(fourth_mask.sum() / (fourth_mask.sum() - 1))
        pre4.save(directory / "rank4_preprocessor.pkl")
        fourth_a = pre4.transform(source4.loc[fourth_mask, fourth_cols].to_numpy())
        fourth_b = pre4.transform(fourth_eval_x[va])
        fold_predictions = np.zeros(va.sum())
        validation_targets = eval_long.loc[va, "target"].to_numpy()
        for target_index, target in enumerate(TARGETS):
            y = source4.loc[fourth_mask, target].to_numpy(float)
            ok = np.isfinite(y)
            model, log, _ = train_nn(fourth_a[ok], y[ok], 42 + fold * 10 + target_index, "fourth", 24)
            pd.DataFrame(log).to_csv(directory / f"rank4_{target}_history.csv", index=False)
            torch.save(model.state_dict(), directory / f"rank4_{target}.pt")
            mask = validation_targets == target
            fold_predictions[mask] = nn_predict(model, fourth_b[mask])
        predicted["rank4_deep_mlp"][va] = rounded(fold_predictions)
        print(f"Fold {fold}: fourth-place 4 deep networks trained", flush=True)

        params = {**LGB_PARAMS, "seed": 42 + fold}
        inner_booster = lgb.train(params, lgb.Dataset(train_x[inner_train], label=train_long.loc[inner_train, "y_true"]),
                                 num_boost_round=300,
                                 valid_sets=[lgb.Dataset(train_x[inner_valid], label=train_long.loc[inner_valid, "y_true"])],
                                 feval=lgb_metric, callbacks=[lgb.early_stopping(30, verbose=False)])
        rounds = int(inner_booster.best_iteration or 300)
        pd.DataFrame({"iteration": range(1, rounds + 1)}).to_csv(directory / "rank1_lgb_selected_rounds.csv", index=False)
        booster = lgb.train(params, lgb.Dataset(train_x[tr], label=train_long.loc[tr, "y_true"]), num_boost_round=rounds)
        booster.save_model(str(directory / "rank1_lgb.txt"))
        probabilities = booster.predict(eval_x[va])
        lgb_point = decision_from_distribution(probabilities)
        predicted["rank1_lgb_distribution"][va] = lgb_point
        predicted["rank1_lgb_mean"][va] = rounded(probabilities @ np.arange(87))
        np.savez_compressed(directory / "rank1_distribution.npz", evaluation_rows=np.flatnonzero(va), probabilities=probabilities)
        print(f"Fold {fold}: first-style LGB inner-selected {rounds} rounds and refit", flush=True)

        inner_pre = FeaturePreprocessor().fit(train_x[inner_train])
        _, log, epochs = train_nn(inner_pre.transform(train_x[inner_train]), train_long.loc[inner_train, "y_true"].to_numpy(),
                                 42 + fold, "first", 100,
                                 validation=(inner_pre.transform(train_x[inner_valid]), train_long.loc[inner_valid, "y_true"].to_numpy()))
        pd.DataFrame(log).to_csv(directory / "rank1_nn_inner_history.csv", index=False)
        pre_nn = FeaturePreprocessor().fit(train_x[tr])
        pre_nn.save(directory / "rank1_nn_preprocessor.pkl")
        model, log, _ = train_nn(pre_nn.transform(train_x[tr]), train_long.loc[tr, "y_true"].to_numpy(),
                                 42 + fold, "first", epochs)
        pd.DataFrame(log).to_csv(directory / "rank1_nn_refit_history.csv", index=False)
        torch.save(model.state_dict(), directory / "rank1_nn.pt")
        nn_point = nn_predict(model, pre_nn.transform(eval_x[va]))
        predicted["rank1_smape_nn"][va] = rounded(nn_point)
        predicted["rank1_equal_blend"][va] = rounded(.5 * lgb_point + .5 * nn_point)
        selections.append({"fold": fold, "lgb_rounds": rounds, "nn_epochs": epochs})
        audits.append({"fold": fold, "outer_patient_overlap": 0, "inner_patient_overlap": 0,
                       "outer_validation_used_for_selection": False})
        fold_frame = reference.loc[va].copy()
        for method in predicted:
            fold_frame[method] = predicted[method][va]
        fold_frame.to_csv(directory / "predictions.csv", index=False)
        print(f"Fold {fold}: NN selected {epochs} epochs; held-out predictions saved", flush=True)

    frames = {"ridge_previous": reference}
    for method, values in predicted.items():
        assert np.isfinite(values).all()
        frame = reference.copy()
        frame["y_pred"] = rounded(values)
        frame["error"] = 200 * np.abs(frame.y_true - frame.y_pred) / (np.abs(frame.y_true) + np.abs(frame.y_pred) + 2)
        directory = output / method
        directory.mkdir(exist_ok=True)
        frame.to_csv(directory / "oof.csv", index=False)
        frames[method] = frame
    summary, comparisons = summarize(frames, report)
    pd.DataFrame(selections).to_csv(report / "inner_selection.csv", index=False)
    save_json(audits, report / "split_audit.json")
    plot(summary, report / "comparison.png")
    display = summary[["description", "smape_plus_1", "mae", "fold_std", "delta_vs_previous", "delta_ci_low", "delta_ci_high"]].copy()
    display.columns = ["方法", "OOF SMAPE+1", "MAE", "折间SD", "对上轮Ridge差值", "差值CI下界", "差值CI上界"]
    text = f"""# 高排名方法的本地适配实验

本轮全部使用原 folds.csv，在与上轮完全相同的 248 名患者、1,059 个采血起点和 12,520 个实际观测标签上评分。分数为 pooled OOF SMAPE+1，越低越好。没有使用未来访视、验证患者标签或外层验证集选择 epoch/融合权重。

{table_markdown(display)}

差值为当前方法减上轮 Ridge。区间来自 2,000 次固定 OOF 预测的患者级配对 bootstrap，不包含重新训练/分折波动，也未做多重比较校正。全部预先指定方法均报告；从表中事后选最优者的成绩不能再当作独立测试成绩。

## 公平比较与复现边界

- 第一名原源码缺失，本轮实现的是作者方案说明中的多分类分布、SMAPE 最优决策、直接 SMAPE 神经网络及等权融合思路；不声称复现原获胜模型。特征和超参数是明确列出的本地适配。
- 第四名复用已审计的原始训练扩增，保留 11 个特征、10×24 网络、MAE 和 12+12 epoch Adam 学习率。框架替换为 PyTorch，每折每目标只训练一次，没有原提交的五次全量重复集成；标准化只拟合训练患者。
- 第五名直接调用已归档公开代码的数值优化函数，使用 unknown/healthy/ill 的历史分组。月份限制为共同 API 集合，评分改为共同五折、共同标签行；缺失标签不插值。对训练中未覆盖的 healthy 月份延用最近的保序阶梯值，边界常数外推。
- 上轮 Ridge 的训练起点只含采血访视。本轮第一名/第五名式方法及 Ridge-expanded 使用首次采血起、API 月份内的临床起点，训练标签量会增加。请先比较 Ridge-expanded，再判断方法增益；第四名使用原始的专用扩增方式，训练行权重也有差异。
- supplemental 与蛋白/肽段数值均未加入，保持这轮研究聚焦于高排名过程模型。Ridge 延续上轮 UPDRS4 中位数回退；其余方法学习所有目标，因此方法差异包含输出策略。
- LightGBM 轮数和第一名式 NN 的 epoch 仅用外层训练患者内部的 20% 留出集确定，再使用选定预算在整个外层训练集重新拟合。第四名使用预先固定 24 epoch，第五名仅优化训练折目标。

## 直接配对比较

{table_markdown(comparisons)}

## 可复查材料

- [固定协议](protocol.json)、[数据行数和哈希](data.json)、[内层选择](inner_selection.csv)、[患者隔离审计](split_audit.json)。
- [完整汇总](summary.csv)、[配对比较](comparisons.csv)、[分目标/跨度/队列/分折明细](breakdown.csv)、[结果图](comparison.png)。
- 原始预测、每折患者名单、训练日志、模型权重、分布概率和预处理器位于 `{output}`。
- 运行：`python scripts/run_top_methods.py --output runs/top_methods_replication --report experiments/top_methods_replication`。当前源码哈希和归档来源哈希写入协议；依赖版本见 requirements.txt。

来源：[第一名说明](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/writeups/connecting-dotts-1st-place-solution)、[第四名代码](https://www.kaggle.com/code/cdeotte/4th-place-solution-public-54-9-private-60-1)、[第五名代码](https://www.kaggle.com/code/ambrosm/pdpp-linear-and-isotonic-groups)。本地 CV 与这些作者的历史 CV/LB 口径不同，不能据此宣称复现排名。
"""
    (report / "REPORT.md").write_text(text)
    save_json({"completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
               "summary_sha256": digest(report / "summary.csv")}, report / "completed.json")
    print(summary[["method", "smape_plus_1", "delta_vs_previous"]].to_string(index=False), flush=True)


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, row in summary.iterrows():
        color = "#147d64" if "rank" in row.method else "#666666"
        ax.hlines(i, row.ci_low, row.ci_high, color=color, lw=2)
        ax.scatter(row.smape_plus_1, i, color=color)
    ax.set_yticks(range(len(summary)), summary.method)
    ax.invert_yaxis()
    ax.set_xlabel("Shared patient 5-fold OOF SMAPE+1 (lower is better)")
    ax.set_title("Top-solution adaptations: 95% patient-cluster bootstrap intervals")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="amp_data")
    parser.add_argument("--output", default="runs/top_methods_2026-11-10")
    parser.add_argument("--report", default="experiments/top_methods_2026-11-10")
    with threadpool_limits(limits=1):
        run(parser.parse_args())
