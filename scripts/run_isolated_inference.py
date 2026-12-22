"""Block raw training tables during inference and rerun the original models.

The scoring/training coordinator launches prediction-only children under a macOS
file-access sandbox. Children receive only a learned model package and one batch
of arrived, label-free test metadata through stdin; future batches stay outside.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "amp-isolated-matplotlib"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ampd.config import load_config
from ampd.data.clinical import add_cohorts, build_samples, load_clinical
from ampd.data.preprocess import FeaturePreprocessor
from ampd.inference_stream import features_for_events
from ampd.isolation_runtime import isolation_backend, prediction_command
from ampd.models import build_model
from ampd.evaluation.decision import point_from_output
from ampd.evaluation.metrics import aggregate_metrics
from ampd.training.losses import build_loss
from ampd.training.optimizers import build_optimizer
from scripts.run_leakage_experiment import digest, save_json, table_markdown


def ordered_events(table):
    ordered = table[["visit_id", "patient_id", "visit_month"]].drop_duplicates().sort_values(["visit_month", "patient_id"])
    return [{"visit_id": str(row.visit_id), "patient_id": int(row.patient_id), "visit_month": int(row.visit_month)}
            for row in ordered.itertuples()]


def event_features(events, visit_ids, months, mode):
    values, ids, names = features_for_events(events, months, mode)
    lookup = dict(zip(ids, values))
    return np.stack([lookup[visit] for visit in visit_ids]), names


def train_network(X, Y, M, cfg, epochs, seed, validation=None):
    torch.manual_seed(seed)
    model = build_model(cfg["model"], X.shape[1], Y.shape[1])
    optimizer = build_optimizer(cfg["optimizer"], model.parameters())
    maximum = int(cfg["trainer"]["max_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=maximum,
                                                          eta_min=cfg["scheduler"]["params"]["eta_min"])
    loss_fn = build_loss(cfg["loss"])
    x, y, mask = map(lambda a: torch.tensor(a, dtype=torch.float32), [X, np.nan_to_num(Y), M])
    rng = np.random.default_rng(seed)
    batch = int(cfg["trainer"]["batch_size"])
    log, best, selected, stale = [], float("inf"), epochs, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        permutation = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            rows = permutation[start:start + batch]
            prediction = model(x[rows])
            loss = loss_fn(prediction, y[rows], mask[rows])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["trainer"]["grad_clip"])
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        record = {"epoch": epoch, "train_loss": total / len(x), "lr": optimizer.param_groups[0]["lr"]}
        if validation is not None:
            vx, vy, vm = validation
            model.eval()
            with torch.no_grad():
                output = model(torch.tensor(vx, dtype=torch.float32))
                point = point_from_output(output, cfg["model"]["output_type"]).numpy()
            true, pred = vy[vm > 0], point[vm > 0]
            score = float(np.mean(200 * np.abs(true - pred) / (np.abs(true) + np.abs(pred) + 2)))
            record["inner_smape"] = score
            if score < best - .0001:
                best, selected, stale = score, epoch, 0
            else:
                stale += 1
        log.append(record)
        scheduler.step()
        if validation is not None and stale >= int(cfg["trainer"]["early_stopping"]["patience"]):
            break
    model.eval()
    return model, pd.DataFrame(log), selected


def export_bundle(directory, model_config, state, preprocessor, months, mode):
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(state, directory / "weights.pt")
    np.savez(directory / "preprocessor.npz", impute=preprocessor.impute_values_,
             mean=preprocessor.mean_, std=preprocessor.std_)
    specification = {"model": model_config, "input_dim": len(months) + 4, "output_dim": 16,
                     "months": months, "history_mode": mode}
    save_json(specification, directory / "model.json")
    # Bundle contains learned numeric parameters, never clinical records, labels,
    # patient lists, training matrices, or the complete future test stream.
    q = lambda p: json.dumps(str(Path(p).resolve()))
    policy = f'''(version 1)
(allow default)
(deny network*)
(deny file-read-data
  (subpath {q(ROOT / 'amp_data')})
  (subpath {q(Path.home() / 'Downloads')})
  (subpath {q(ROOT / 'experiments')})
  (require-all (subpath {q(ROOT / 'runs')})
    (require-not (subpath {q(directory)}))))
'''
    (directory / "sandbox.sb").write_text(policy)


def isolated_predictions(directory, events):
    command = prediction_command(directory, ROOT / "scripts/predict_isolated.py")
    predictions = {}
    error_path = directory / "child_stderr.txt"
    with error_path.open("w") as error:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error,
                              text=True, cwd=str(directory.resolve()), bufsize=1) as child:
            for month in sorted({event["visit_month"] for event in events}):
                batch = [event for event in events if event["visit_month"] == month]
                child.stdin.write(json.dumps({"command": "predict", "events": batch}) + "\n")
                child.stdin.flush()
                line = child.stdout.readline()
                if not line:
                    child.wait()
                    raise RuntimeError(f"Isolated inference failed: {error_path.read_text()}")
                result = json.loads(line)
                for record in result["predictions"]:
                    predictions[record["visit_id"]] = record["predictions"]
            child.stdin.write(json.dumps({"command": "finish"}) + "\n")
            child.stdin.close()
            status = child.wait(timeout=60)
            if status:
                raise RuntimeError(f"Isolated inference failed: {error_path.read_text()}")
    audit = json.loads((directory / "access_audit.json").read_text())
    assert len(audit["raw_data_probes_denied"]) == 3
    assert audit["events_processed"] == len(events)
    return predictions, audit


def score_predictions(reference, lookup):
    frame = reference.copy()
    columns = {f"{target}_{horizon}": i for i, (target, horizon) in enumerate(
        (target, horizon) for target in ["updrs_1", "updrs_2", "updrs_3", "updrs_4"] for horizon in [0, 6, 12, 24])}
    frame["y_pred"] = [lookup[row.visit_id][columns[f"{row.target}_{row.horizon}"]] for row in frame.itertuples()]
    assert np.isfinite(frame.y_pred).all()
    frame["error"] = 200 * (frame.y_true - frame.y_pred).abs() / (frame.y_true.abs() + frame.y_pred.abs() + 2)
    return frame


def run(args):
    backend = isolation_backend()
    output, report = Path(args.output).resolve(), Path(args.report).resolve()
    if (report / "completed.json").exists():
        raise FileExistsError("Completed experiment exists; choose new output/report directories")
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    sources = ["ampd/inference_stream.py", "scripts/predict_isolated.py", __file__, "folds.csv"]
    protocol = {
        "isolation_backend": backend,
        "os_enforced": backend == "macos",
        "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "models": ["process_mlp", "process_ordinal"],
        "history_modes": ["observed", "current_only"],
        "inference_isolation": "Separate macOS OS sandbox" if backend == "macos" else "Portable Python audit-hook guard; not OS-enforced; native extensions can bypass hooks",
        "inference_inputs": "Learned weights + train-fitted numeric preprocessing parameters + current label-free sample metadata batch through stdin",
        "event_fields": ["visit_id", "patient_id", "visit_month"],
        "event_source": "Protein collection metadata for held-out patients, including collections lacking clinical labels",
        "observed_mode": "Only already-arrived sample events of this held-out patient; no clinical-only visits",
        "current_only_mode": "No patient history; historical flags/control/gap/count unknown; current month visible",
        "diagnostic": "Freeze original fitted model and scaler, mask clinical history only at inference; retains original checkpoint-selection bias",
        "retraining": "Original architectures/loss/optimizer/batch/budget; training origins restricted to observed sample events; features from same stream mode as prediction",
        "selection": "Inner 20% patient holdout of outer training fold, seed42+fold; refit full outer training using selected epochs; outer labels only used after prediction",
        "score_rows": "Same 12,578 observed target rows as original configurations; original folds.csv unchanged",
        "no_posthoc_rounding": True, "bootstrap": "2000 paired patient-cluster resamples of fixed OOF predictions, seed42",
        "source_sha256": {str(p): digest(p) for p in sources},
        "limitations": "Observed stream is a conservative sample-only simulation, not the hidden competition API. Retraining also changes training origins and epoch selection; only frozen-model masking isolates input removal.",
    }
    save_json(protocol, report / "protocol.json")
    folds = pd.read_csv(ROOT / "folds.csv")
    clinical = add_cohorts(load_clinical(ROOT / "amp_data"))
    raw_events = pd.read_csv(ROOT / "amp_data/train_proteins.csv", usecols=["visit_id", "patient_id", "visit_month"]).drop_duplicates()
    events = ordered_events(raw_events)
    base = clinical[clinical.visit_id.isin(raw_events.visit_id)]
    samples = build_samples(clinical, base, ["updrs_1", "updrs_2", "updrs_3", "updrs_4"], [0, 6, 12, 24], list(raw_events.visit_id))
    target_cols = [f"y_{target}_{h}" for target in ["updrs_1", "updrs_2", "updrs_3", "updrs_4"] for h in [0, 6, 12, 24]]
    mask_cols = [col.replace("y_", "m_", 1) for col in target_cols]
    mapping = folds.set_index("uid").fold
    original = json.loads((ROOT / "experiments/original_configs_2026-11-10/results.json").read_text())
    frames, prediction_parts, selections, audits = {}, {}, [], []
    for record in original:
        name = record["name"]
        cfg = load_config(ROOT / f"configs/{name}.yaml")
        months = cfg["data"]["process"]["months"]
        reference = pd.read_csv(ROOT / record["run_dir"] / "oof.csv")
        reference["error"] = 200 * (reference.y_true-reference.y_pred).abs() / (reference.y_true.abs()+reference.y_pred.abs()+2)
        frames[f"{name}_original"] = reference
        for fold in range(5):
            directory = output / name / f"fold_{fold}"
            directory.mkdir(parents=True, exist_ok=True)
            training_uids = set(folds.loc[folds.fold != fold, "uid"])
            validation_uids = set(folds.loc[folds.fold == fold, "uid"])
            assert not training_uids & validation_uids
            train = samples[samples.uid.isin(training_uids)].reset_index(drop=True)
            train_patients = {int(uid.split("_")[1]) for uid in training_uids}
            valid_patients = {int(uid.split("_")[1]) for uid in validation_uids}
            train_events = [event for event in events if event["patient_id"] in train_patients]
            test_events = [event for event in events if event["patient_id"] in valid_patients]
            valid_reference = reference[reference.fold == fold].reset_index(drop=True)
            inner_train_uids, inner_valid_uids = train_test_split(sorted(training_uids), test_size=.2, random_state=42+fold)
            a, b = train.uid.isin(inner_train_uids).to_numpy(), train.uid.isin(inner_valid_uids).to_numpy()
            assert not set(inner_train_uids) & set(inner_valid_uids)
            save_json({"outer_training_uids": sorted(training_uids), "outer_validation_uids": sorted(validation_uids),
                       "inner_training_uids": inner_train_uids, "inner_validation_uids": inner_valid_uids}, directory / "splits.json")
            Y, M = train[target_cols].to_numpy(float), train[mask_cols].to_numpy(float)

            # Diagnostic A: same weights and scaler, only change inference data.
            original_dir = ROOT / record["run_dir"] / f"fold_{fold}"
            old_pre = FeaturePreprocessor.load(original_dir / "preprocessor.pkl")
            payload = torch.load(original_dir / "checkpoints/best.pt", weights_only=False, map_location="cpu")
            package = directory / "frozen_model_observed"
            export_bundle(package, cfg["model"], payload["model_state"], old_pre, months, "observed")
            lookup, audit = isolated_predictions(package, test_events)
            key = f"{name}_frozen_masked"
            prediction_parts.setdefault(key, []).append(score_predictions(valid_reference, lookup))
            audits.append({"model": key, "fold": fold, **audit})
            print(f"{name} fold {fold}: original weights inferred without clinical table", flush=True)

            for mode in ["observed", "current_only"]:
                X, names = event_features(train_events, train.visit_id, months, mode)
                inner_pre = FeaturePreprocessor().fit(X[a])
                _, log, epochs = train_network(inner_pre.transform(X[a]), Y[a], M[a], cfg,
                                                cfg["trainer"]["max_epochs"], 42+fold,
                                                validation=(inner_pre.transform(X[b]), Y[b], M[b]))
                log.to_csv(directory / f"{mode}_inner_history.csv", index=False)
                pre = FeaturePreprocessor().fit(X)
                model, log, _ = train_network(pre.transform(X), Y, M, cfg, epochs, 42+fold)
                log.to_csv(directory / f"{mode}_refit_history.csv", index=False)
                package = directory / f"retrained_{mode}"
                export_bundle(package, cfg["model"], model.state_dict(), pre, months, mode)
                lookup, audit = isolated_predictions(package, test_events)
                key = f"{name}_retrained_{mode}"
                prediction_parts.setdefault(key, []).append(score_predictions(valid_reference, lookup))
                audits.append({"model": key, "fold": fold, **audit})
                selections.append({"model": name, "fold": fold, "mode": mode, "epochs": epochs,
                                   "train_origins": len(train), "test_events": len(test_events)})
                print(f"{name} fold {fold}: {mode}, inner-selected {epochs} epochs; sandbox predictions saved", flush=True)

    summary = []
    for name, parts in prediction_parts.items():
        frames[name] = pd.concat(parts, ignore_index=True)
    reference_keys = ["uid", "visit_id", "target", "horizon", "y_true"]
    reference_frame = next(iter(frames.values())).sort_values(reference_keys).reset_index(drop=True)
    for name, frame in frames.items():
        frame = frame.sort_values(reference_keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[reference_keys], reference_frame[reference_keys])
        folder = output / "oof" / name
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(folder / "oof.csv", index=False)
        metric = aggregate_metrics(frame, bootstrap=0)
        save_json(metric, folder / "metrics.json")
        baseline = frames["process_mlp_original"] if name.startswith("process_mlp") else frames["process_ordinal_original"]
        patients = sorted(frame.uid.unique())
        n = frame.groupby("uid").size().reindex(patients).to_numpy()
        total = frame.groupby("uid").error.sum().reindex(patients).to_numpy()
        original_total = baseline.groupby("uid").error.sum().reindex(patients).to_numpy()
        weights = np.random.default_rng(42).multinomial(len(patients), np.full(len(patients), 1/len(patients)), 2000)
        boot = weights @ total / (weights @ n)
        delta = weights @ (total-original_total) / (weights @ n)
        lo, hi = np.percentile(boot, [2.5,97.5]); dlo,dhi = np.percentile(delta, [2.5,97.5])
        summary.append({"model": name, "n_rows": len(frame), "smape_plus_1": metric["smape_plus_1"],
                        "mae": metric["mae"], "ci_low": lo, "ci_high": hi,
                        "delta_vs_original": metric["smape_plus_1"]-baseline.error.mean(),
                        "delta_ci_low": dlo, "delta_ci_high": dhi})
    summary = pd.DataFrame(summary)
    summary.to_csv(report / "summary.csv", index=False)
    pd.DataFrame(selections).to_csv(report / "inner_selection.csv", index=False)
    save_json(audits, report / "inference_access_audits.json")
    save_json({"same_original_folds": True, "same_original_scoring_rows": len(reference_frame),
               "sandbox_children": len(audits), "raw_file_read_probes_blocked": sum(len(a["raw_data_probes_denied"]) for a in audits),
               "training_features_from_events_only": True, "outer_labels_excluded_from_selection": True,
               "future_batches_delivered_only_after_previous_predictions": True}, report / "checks.json")
    (report / "REPORT.md").write_text(f'''# 屏蔽原始训练表后的独立推理实验

本轮使用原 folds.csv、同一批 248 名患者与 12,578 个实际观测标签。SMAPE+1 越低越好。

{table_markdown(summary)}

## 数据边界

本次隔离后端：**{backend}**，操作系统强制隔离：**{backend == 'macos'}**。python-audit 只限制 Python 审计到的文件/网络调用，原生扩展可绕过，不能作为 OS 沙箱证据。

预测子进程只加载模型权重和训练折拟合的数值预处理参数；隔离后端限制原始 amp_data、实验报告与其他运行目录读取，以及网络调用。模型包没有训练记录、标签、患者名单或完整未来测试流。每批无标签元信息经 stdin 传入，返回当前批预测后才发送下一批。

测试事件只有 visit_id、patient_id、visit_month，来源为留出患者的采血样本元信息，包含无临床标签的采血事件；不包含由临床表额外恢复的访视、UPDRS、cohort 或目标是否缺失等字段。

## 如何解释各组

- original：上次原流程的保存结果，作为同一评分行集的参照。
- frozen_masked：冻结相同的旧模型和旧预处理，只把推理输入改为已经到达的无标签采血事件。它最直接衡量旧模型对临床历史输入的依赖，但仍继承旧模型选择方式。
- retrained_observed：训练和推理均用采血事件历史。epoch 仅用训练患者内部的 20% 留出集选择，再重训整个外层训练集；预测子进程只能看到当前及过去的采血事件。
- retrained_current_only：训练和推理均只看当前访视月份，全部历史访视标志、组别、间隔及历史次数设为 unknown。模型仍按原有架构训练。

原始两套模型的结构、损失、优化器、batch 和最大训练预算保留。严格重训仅使用带临床记录的采血起点；原流程使用全部临床起点。因此重训分数变化同时包含历史范围、训练起点和内层模型选择变化，不能把全部差值直接叫作泄漏造成的增益。这里的 sample-only 测试流是按用户要求采用的保守模拟，不是对隐藏 Kaggle API 内容的确认。

置信区间为 2,000 次固定 OOF 预测的患者级配对 bootstrap，未包含重训或更换分折的波动。原始表被屏蔽不影响使用已经训练完成的模型和预处理参数。

## 复查

- [固定协议](protocol.json)、[文件读取拒绝审计及后端标记](inference_access_audits.json)、[检查结果](checks.json)、[内层选择](inner_selection.csv)、[完整汇总](summary.csv)。
- 模型包、sandbox 策略、子进程日志、训练日志和 OOF 位于 `{output}`。
- 运行：`python scripts/run_isolated_inference.py --output runs/isolated_replication --report experiments/isolated_replication`。macOS 下需允许启动额外受限的 sandbox-exec；启动失败会直接终止，没有静默降级。
''')
    save_json({"completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
               "summary_sha256": digest(report / "summary.csv")}, report / "completed.json")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/isolated_inference_2026-11-10")
    parser.add_argument("--report", default="experiments/isolated_inference_2026-11-10")
    with threadpool_limits(limits=1):
        run(parser.parse_args())
