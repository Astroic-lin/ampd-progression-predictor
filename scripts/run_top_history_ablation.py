"""Zero-history reruns of the first/fourth/fifth-place local adaptations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "amp-top-nohistory-matplotlib"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ampd.data.clinical import add_cohorts, load_clinical, build_samples
from ampd.data.preprocess import FeaturePreprocessor
from ampd.isolation_runtime import isolation_backend, prediction_command
from ampd.evaluation.metrics import aggregate_metrics
from ampd.top_history_mask import current_process, first_features, group_from_current
from ampd.top_methods import GroupTrends, load_fifth_optimizers, train_nn
from scripts.run_isolated_inference import ordered_events
from scripts.run_top_methods import LGB_PARAMS, lgb_metric
from scripts.run_leakage_experiment import MONTHS, TARGETS, HORIZONS, digest, save_json, table_markdown


METHODS = ["rank4_deep_mlp", "rank5_group_trends", "rank5_current_signal",
           "rank1_lgb_distribution", "rank1_lgb_mean", "rank1_smape_nn", "rank1_equal_blend"]


def training_long(samples):
    columns = [f"y_{t}_{h}" for t in TARGETS for h in HORIZONS]
    i, j = np.where(samples[columns].notna().to_numpy())
    events = [{"visit_id": row.visit_id, "patient_id": int(row.patient_id), "visit_month": int(row.visit_month)}
              for row in samples.itertuples()]
    process = current_process(events, MONTHS)[i]
    frame = samples.iloc[i][["uid", "patient_id", "visit_id", "visit_month", "cohort"]].reset_index(drop=True)
    target, horizon = j//4, np.asarray(HORIZONS)[j%4]
    frame["target"] = np.asarray(TARGETS)[target]
    frame["horizon"] = horizon
    frame["target_month"] = frame.visit_month + horizon
    frame["y_true"] = samples[columns].to_numpy(float)[i, j]
    frame["group"] = "unknown"
    X = first_features(process, frame.visit_month.to_numpy(), target, horizon, samples.has_protein.to_numpy()[i])
    X4 = np.c_[frame.target_month, process[:, :10]]
    return frame, X, X4


def save_preprocessor(pre, path):
    np.savez(path, impute=pre.impute_values_, mean=pre.mean_, std=pre.std_)


def save_groups(model, path):
    rows = [{"target": t, "group": g, "type": spec[0],
             "values": [np.asarray(value).tolist() for value in spec[1:]]}
            for (t, g), spec in model.parameters.items()]
    save_json(rows, path)


def copy_frozen(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for file in ["rank1_lgb.txt", "rank1_nn.pt"] + [f"rank4_{t}.pt" for t in TARGETS]:
        shutil.copyfile(source/file, destination/file)
    for family in ["rank1_nn", "rank4"]:
        pre = FeaturePreprocessor.load(source/f"{family}_preprocessor.pkl")
        save_preprocessor(pre, destination/f"{family}_preprocessor.npz")
    shutil.copyfile(source/"rank5_parameters.json", destination/"rank5_parameters.json")
    shutil.copyfile(source/"rank5_parameters.json", destination/"rank5_current_parameters.json")


def write_policy(bundle):
    save_json({"months": MONTHS, "history_window": 0, "methods": METHODS}, bundle/"model.json")
    q = lambda path: json.dumps(str(Path(path).resolve()))
    (bundle/"sandbox.sb").write_text(f'''(version 1)
(allow default)
(deny network*)
(deny file-read-data
 (subpath {q(ROOT/'amp_data')})
 (subpath {q(Path.home()/'Downloads')})
 (subpath {q(ROOT/'experiments')})
 (require-all (subpath {q(ROOT/'runs')}) (require-not (subpath {q(bundle)}))))
''')


def infer(bundle, events):
    command = prediction_command(bundle, ROOT/"scripts/predict_top_isolated.py")
    results = {f"{version}_{method}": {} for version in ["frozen", "retrained"] for method in METHODS}
    error_path = bundle/"child_stderr.txt"
    with error_path.open("w") as error:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error,
                              text=True, cwd=str(bundle.resolve()), bufsize=1) as process:
            for month in sorted({event["visit_month"] for event in events}):
                batch = [event for event in events if event["visit_month"] == month]
                process.stdin.write(json.dumps({"command": "predict", "events": batch})+"\n")
                process.stdin.flush()
                response = process.stdout.readline()
                if not response:
                    process.wait()
                    raise RuntimeError(error_path.read_text())
                for row in json.loads(response)["predictions"]:
                    for method, value in row["methods"].items():
                        results[method][row["visit_id"]] = value
            process.stdin.write(json.dumps({"command": "finish"})+"\n")
            process.stdin.close()
            if process.wait(timeout=60):
                raise RuntimeError(error_path.read_text())
    audit = json.loads((bundle/"access_audit.json").read_text())
    assert len(audit["raw_file_probes_denied"]) == 3
    assert audit["events_processed"] == len(events)
    assert audit["history_window"] == 0 and not audit["patient_history_cache"]
    return results, audit


def prediction_frame(reference, lookup):
    frame = reference.copy()
    frame["y_pred"] = [lookup[row.visit_id][TARGETS.index(row.target)*4+HORIZONS.index(row.horizon)]
                       for row in frame.itertuples()]
    assert np.isfinite(frame.y_pred).all()
    frame["error"] = 200*(frame.y_true-frame.y_pred).abs()/(frame.y_true.abs()+frame.y_pred.abs()+2)
    return frame


def summarize(frames, original, report):
    patients = sorted(next(iter(frames.values())).uid.unique())
    counts = next(iter(frames.values())).groupby("uid").size().reindex(patients).to_numpy()
    weights = np.random.default_rng(42).multinomial(len(patients), np.full(len(patients), 1/len(patients)), 2000)
    summary, breakdown = [], []
    for name, frame in frames.items():
        version, method = name.split("_", 1)
        reference = original["rank5_group_trends" if method == "rank5_current_signal" else method]
        total = frame.groupby("uid").error.sum().reindex(patients).to_numpy()
        baseline = reference.groupby("uid").error.sum().reindex(patients).to_numpy()
        boot = weights@total/(weights@counts)
        delta = weights@(total-baseline)/(weights@counts)
        lo, hi = np.percentile(boot, [2.5,97.5]);dlo,dhi = np.percentile(delta,[2.5,97.5])
        metrics = aggregate_metrics(frame, bootstrap=0)
        summary.append({"version": version, "method": method, "n_rows": len(frame),
                        "previous_history_score": float(reference.error.mean()), "smape_plus_1": metrics["smape_plus_1"],
                        "mae": metrics["mae"], "ci_low": lo, "ci_high": hi,
                        "delta_vs_previous_history": float(frame.error.mean()-reference.error.mean()),
                        "delta_ci_low": dlo, "delta_ci_high": dhi})
        for scope in ["fold", "target", "horizon", "cohort"]:
            for key, group in frame.groupby(scope):
                breakdown.append({"version": version, "method": method, "scope": scope, "group": key,
                                  "n_rows": len(group), "smape_plus_1": float(group.error.mean())})
    summary = pd.DataFrame(summary)
    summary.to_csv(report/"summary.csv", index=False)
    pd.DataFrame(breakdown).to_csv(report/"breakdown.csv", index=False)
    return summary


def run(args):
    backend = isolation_backend()
    output, report = Path(args.output).resolve(), Path(args.report).resolve()
    if (report/"completed.json").exists():
        raise FileExistsError("Completed experiment exists; use different output/report paths")
    output.mkdir(parents=True, exist_ok=True);report.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old = ROOT/"runs/top_methods_2026-11-10"
    protocol = {
        "isolation_backend": backend,
        "os_enforced": backend == "macos",
        "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "methods": METHODS, "history_window": 0,
        "masked_information": "All previous visits, visit gaps/counts, historical group identity, and all future visits; control/gap/count and noncurrent visit flags unknown",
        "visible_information": "Current visit month/current presence flag, requested target, horizon/target month, current sample indicator; no protein/peptide values",
        "fifth_primary": "group always unknown, faithful removal of history-derived group identity",
        "fifth_secondary": "current_signal: ill only if current visit month is nonannual, otherwise unknown; no healthy inference from current annual month",
        "comparisons": "Freeze old models/scalers and mask inference; then retrain with masking applied in training and inference",
        "training_origins": "Same 1811 expanded clinical origins and 21083 observed labels as preceding top-method adaptation",
        "rank4_adaptation": "Same 10x24 architecture/24-epoch schedule, now explicit current-origin/target-month pairs from shared expanded origins; old dedicated augmentation replaced so current origin is unambiguous",
        "first_models": {"lgb": LGB_PARAMS, "max_rounds": 300, "inner_early_stop": 30,
                         "nn": "same 64/64 SMAPE network; max100 epochs, same inner selection and cosine schedule",
                         "blend": "fixed 0.5 LGB SMAPE decision + 0.5 unrounded NN"},
        "selection": "Inner 20% patient holdout, seed42+fold, within outer train; no outer-label model selection",
        "evaluation": "Same original folds.csv and same 12520 labels as prior top-method run",
        "inference": "macOS OS sandbox" if backend == "macos" else "Portable Python audit-hook guard; not OS-enforced; native extensions can bypass hooks",
        "bootstrap": "2000 paired patient-cluster resamples of fixed OOF predictions, seed42; no retraining or multiplicity correction",
        "scope": "Local adaptations of ranks1/4/5; rank1 original source unavailable; not audits of every original winning submission",
        "source_sha256": {path: digest(ROOT/path) for path in
                          ["ampd/top_methods.py", "ampd/top_history_mask.py", "ampd/inference_stream.py",
                           "scripts/run_top_history_ablation.py", "scripts/predict_top_isolated.py", "folds.csv"]},
    }
    save_json(protocol, report/"protocol.json")
    folds = pd.read_csv(ROOT/"folds.csv");mapping = folds.set_index("uid").fold
    clinical = add_cohorts(load_clinical(ROOT/"amp_data"))
    protein = pd.read_csv(ROOT/"amp_data/train_proteins.csv", usecols=["visit_id","patient_id","visit_month"])
    first = protein.groupby("patient_id").visit_month.min()
    base = clinical[clinical.visit_month.isin(MONTHS) & (clinical.visit_month >= clinical.patient_id.map(first))]
    samples = build_samples(clinical, base, TARGETS, HORIZONS, list(protein.visit_id.unique()))
    long, X, X4 = training_long(samples)
    prior_training = pd.read_csv(old/"training_long.csv")
    keys = ["uid", "visit_id", "target", "horizon", "y_true"]
    pd.testing.assert_frame_equal(long[keys], prior_training[keys], check_dtype=False)
    original = {method: pd.read_csv(old/method/"oof.csv") for method in METHODS if method != "rank5_current_signal"}
    for frame in original.values():
        frame["error"] = 200*(frame.y_true-frame.y_pred).abs()/(frame.y_true.abs()+frame.y_pred.abs()+2)
    reference = original["rank5_group_trends"]
    assert len(reference) == 12520
    long["fold"] = long.uid.map(mapping)
    events = ordered_events(protein[protein.visit_month.isin(MONTHS)])
    optimizers = load_fifth_optimizers(ROOT/"audits/top5_leakage_2026-11-10/sources/rank5.py")
    parts, audits, selections = {}, [], []
    for fold in range(5):
        directory = output/f"fold_{fold}";directory.mkdir(exist_ok=True)
        bundle = directory/"inference_bundle";bundle.mkdir(exist_ok=True)
        copy_frozen(old/f"fold_{fold}", bundle/"frozen")
        trained = bundle/"retrained";trained.mkdir(exist_ok=True)
        tr = long.fold.ne(fold).to_numpy()
        train_uids = sorted(long.loc[tr,"uid"].unique())
        val_uids = sorted(folds.loc[folds.fold == fold,"uid"])
        assert not set(train_uids)&set(val_uids)
        ia,ib = train_test_split(train_uids, test_size=.2, random_state=42+fold)
        a = tr & long.uid.isin(ia).to_numpy();b = tr & long.uid.isin(ib).to_numpy()
        save_json({"outer_train":train_uids,"outer_valid":val_uids,"inner_train":ia,"inner_valid":ib}, directory/"splits.json")

        # The primary fifth-place ablation removes group identity completely.
        group = GroupTrends(optimizers).fit(long.loc[tr].reset_index(drop=True))
        save_groups(group, trained/"rank5_parameters.json")
        current = long.loc[tr].reset_index(drop=True).copy()
        current["group"] = group_from_current(current.visit_month.to_numpy(), "current_signal")
        save_groups(GroupTrends(optimizers).fit(current), trained/"rank5_current_parameters.json")
        pre4 = FeaturePreprocessor().fit(X4[tr])
        pre4.std_ *= np.sqrt(tr.sum()/(tr.sum()-1))
        save_preprocessor(pre4, trained/"rank4_preprocessor.npz")
        for i,target in enumerate(TARGETS):
            use = tr & long.target.eq(target).to_numpy()
            network, history, _ = train_nn(pre4.transform(X4[use]),long.loc[use,"y_true"].to_numpy(),
                                           42+fold*10+i,"fourth",24)
            torch.save(network.state_dict(),trained/f"rank4_{target}.pt")
            pd.DataFrame(history).to_csv(directory/f"rank4_{target}_history.csv",index=False)
        print(f"Fold {fold}: zero-history fourth/fifth adaptations trained",flush=True)

        evaluation = {}
        params = {**LGB_PARAMS,"seed":42+fold}
        inner = lgb.train(params,lgb.Dataset(X[a],label=long.loc[a,"y_true"]),num_boost_round=300,
                          valid_sets=[lgb.Dataset(X[b],label=long.loc[b,"y_true"])],feval=lgb_metric,
                          callbacks=[lgb.record_evaluation(evaluation),lgb.early_stopping(30,verbose=False)])
        rounds = int(inner.best_iteration or 300)
        save_json(evaluation,directory/"lgb_inner_history.json")
        booster = lgb.train(params,lgb.Dataset(X[tr],label=long.loc[tr,"y_true"]),num_boost_round=rounds)
        booster.save_model(str(trained/"rank1_lgb.txt"))
        inner_pre = FeaturePreprocessor().fit(X[a])
        _,history,epochs = train_nn(inner_pre.transform(X[a]),long.loc[a,"y_true"].to_numpy(),42+fold,"first",100,
                                    validation=(inner_pre.transform(X[b]),long.loc[b,"y_true"].to_numpy()))
        pd.DataFrame(history).to_csv(directory/"rank1_nn_inner_history.csv",index=False)
        pre = FeaturePreprocessor().fit(X[tr]);save_preprocessor(pre,trained/"rank1_nn_preprocessor.npz")
        network,history,_ = train_nn(pre.transform(X[tr]),long.loc[tr,"y_true"].to_numpy(),42+fold,"first",epochs)
        torch.save(network.state_dict(),trained/"rank1_nn.pt")
        pd.DataFrame(history).to_csv(directory/"rank1_nn_refit_history.csv",index=False)
        selections.append({"fold":fold,"lgb_rounds":rounds,"nn_epochs":epochs})

        write_policy(bundle)
        valid_ids={int(uid.split("_")[1]) for uid in val_uids}
        test_events=[e for e in events if e["patient_id"] in valid_ids]
        result,audit=infer(bundle,test_events);audits.append({"fold":fold,**audit})
        valid_reference=reference[reference.fold==fold].reset_index(drop=True)
        for name,lookup in result.items():
            parts.setdefault(name,[]).append(prediction_frame(valid_reference,lookup))
        print(f"Fold {fold}: LGB={rounds} rounds, NN={epochs} epochs; all masked predictions saved",flush=True)

    frames={}
    for name,values in parts.items():
        frame=pd.concat(values,ignore_index=True).sort_values(keys).reset_index(drop=True)
        expected=reference.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[keys],expected[keys])
        folder=output/"oof"/name;folder.mkdir(parents=True,exist_ok=True)
        frame.to_csv(folder/"oof.csv",index=False);frames[name]=frame
    summary=summarize(frames,original,report)
    pd.DataFrame(selections).to_csv(report/"inner_selection.csv",index=False)
    save_json(audits,report/"inference_access_audits.json")
    save_json({"history_window":0,"same_prior_training_labels":len(long),"same_prior_scoring_labels":12520,
               "same_prior_folds":True,"isolated_processes":len(audits),
               "raw_file_probes_denied":sum(len(a["raw_file_probes_denied"]) for a in audits)},report/"checks.json")
    main=summary[summary.method.isin(["rank4_deep_mlp","rank5_group_trends","rank1_lgb_distribution","rank1_smape_nn","rank1_equal_blend"])]
    comparison=main.pivot(index="method",columns="version",values="smape_plus_1").reset_index()
    comparison["previous_history_score"]=comparison.method.map({m:float(original[m].error.mean()) for m in original})
    comparison=comparison[["method","previous_history_score","frozen","retrained"]]
    comparison.to_csv(report/"comparison.csv",index=False)
    plot(comparison,report/"comparison.png")
    (report/"REPORT.md").write_text(f'''# 前几名适配方法：历史窗口为0的隔离实验

模型仅看当前访视信息和预测请求；以前访视、未来访视、历史间隔/次数及历史组别全部屏蔽。使用同一患者五折、同一12,520个观测标签。SMAPE+1越低越好。

{table_markdown(comparison)}

previous_history_score 为上一轮含访视历史的适配结果；frozen 为冻结相同旧模型和预处理、只屏蔽推理历史；retrained 为训练和推理都屏蔽历史后重新拟合。

## 协议与边界

- 本次隔离后端为 **{backend}**，操作系统强制隔离为 **{backend == 'macos'}**。python-audit 仅限制 Python 审计到的文件/网络调用，原生扩展可绕过，不能作为 OS 沙箱证据。
- 推理只接收当前无标签元信息批次和学习后的模型参数，隔离后端限制原始数据/评分目录读取和网络调用。代码不维护患者历史缓存。
- 第一名式模型保留当前月份、当前访视标志、预测月份/跨度、目标类别、当前是否采血；第五名主对照将历史组别全部设为 unknown，不利用全随访分组。
- 第五名另有 current_signal 对照：只在当前为非年度访视时识别为 ill；年度当前访视仍为 unknown，不假设其健康，不查任何过去访视。
- 第一名/第五名重训复用前轮完全相同的1,811个临床训练起点、21,083个实际观测训练标签。第四名使用同一行集的显式起点/预测月份对，以明确屏蔽历史；其原先专用扩增的权重与行数因此不同。冻结模型组保留原训练，可单独判断推理输入改变的影响。
- 第四名架构仍为10×24、MAE、12+12 epoch；第一名式 LightGBM 与 NN 的轮数/epoch 只在训练患者内部的20%留出集选择，等权融合预先固定。外层标签只用于预测后的算分。
- 所有方法是前次本地适配，并非每个原获奖提交的逐字复现。窗口0结果只说明这些适配模型对信息范围的依赖，不判定原参赛方案是否违规。
- 冻结模型屏蔽输入同时造成分布失配；重训也改变了第四名训练扩增和部分模型选择。因此不同分数差值不能全部归因于一个因素。

## 完整结果

{table_markdown(summary)}

区间为2,000次固定OOF预测的患者级配对bootstrap，未包含重新训练/分折波动或多重比较校正。

## 复查

[固定协议](protocol.json)、[检查结果](checks.json)、[文件访问拒绝记录](inference_access_audits.json)、[内层选择](inner_selection.csv)、[汇总](summary.csv)、[目标/跨度/分折明细](breakdown.csv)、[结果图](comparison.png)。

模型包、策略、日志与原始OOF位于 `{output}`。运行：`python scripts/run_top_history_ablation.py --output runs/top_nohistory_replication --report experiments/top_nohistory_replication`。macOS需要允许启动额外受限的sandbox；失败会终止，不会降级到可读取原始表的推理。
''')
    save_json({"completed_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
               "summary_sha256":digest(report/"summary.csv")},report/"completed.json")
    print(comparison.to_string(index=False),flush=True)


def plot(frame,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure,axis=plt.subplots(figsize=(11,5))
    y=np.arange(len(frame))
    for offset,column,color,label in [(-.2,"previous_history_score","#147d64","Previous history"),
                                       (0.,"frozen","#bd5b28","Frozen: history masked"),
                                       (.2,"retrained","#315d9f","Retrained: zero history")]:
        axis.scatter(frame[column],y+offset,color=color,label=label)
    axis.set_yticks(y,frame.method);axis.invert_yaxis()
    axis.set_xlabel("Shared patient 5-fold OOF SMAPE+1 (lower is better)")
    axis.set_title("Top-solution adaptations: history-window ablation")
    axis.grid(axis="x",alpha=.2);axis.legend();figure.tight_layout()
    figure.savefig(path,dpi=180);plt.close(figure)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="runs/top_nohistory_2026-11-10")
    parser.add_argument("--report",default="experiments/top_nohistory_2026-11-10")
    with threadpool_limits(limits=1):
        run(parser.parse_args())
