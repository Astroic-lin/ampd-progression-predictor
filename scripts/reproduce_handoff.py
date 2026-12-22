"""Prepare a clean workspace and rebuild all ignored prerequisite artifacts.

Examples:
  python scripts/reproduce_handoff.py --prepare-only
  python scripts/reproduce_handoff.py --backend python-audit
  python scripts/reproduce_handoff.py --resume --backend python-audit
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["original", "leakage", "top", "isolated", "nohistory"]
DATA = ["train_clinical_data.csv", "train_proteins.csv", "train_peptides.csv"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files(root):
    files = []
    for directory in ["ampd", "scripts", "configs", "audits"]:
        files.extend(p for p in (root/directory).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and p.suffix != ".pyc")
    files.extend(root/name for name in ["folds.csv", "requirements.txt"])
    return {str(p.relative_to(root)): sha(p) for p in sorted(files)}


def prepare(root, job, data, resume=False):
    for name in DATA:
        if not (data/name).is_file():
            raise FileNotFoundError(f"Missing dataset: {data/name}")
    workspace = job/"workspace"
    manifest = job/"manifest.json"
    sources = source_files(root)
    if workspace.exists():
        if not resume:
            raise FileExistsError(f"{workspace} already exists; use --resume or a new --workdir")
        previous = json.loads(manifest.read_text())
        if previous["source_sha256"] != sources or previous["data_dir"] != str(data):
            raise ValueError("Sources or data location changed; start a new --workdir")
        for name, value in previous["data_sha256"].items():
            if sha(data/name) != value:
                raise ValueError(f"Dataset changed: {name}")
        return workspace
    job.mkdir(parents=True, exist_ok=True)
    workspace.mkdir()
    for name in ["ampd", "scripts", "configs", "audits"]:
        shutil.copytree(root/name, workspace/name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ["folds.csv", "requirements.txt", "README.md"]:
        if (root/name).exists():
            shutil.copyfile(root/name, workspace/name)
    # Carry the documentation set as a directory (renamed from the old Chinese folder).
    if (root/"docs").is_dir():
        shutil.copytree(root/"docs", workspace/"docs",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Copying is deliberate: Windows teammates do not need symlink privileges.
    shutil.copytree(data, workspace/"amp_data")
    (workspace/"experiments").mkdir()
    manifest.write_text(json.dumps({"started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root), "data_dir": str(data), "source_sha256": sources,
        "data_sha256": {name: sha(data/name) for name in DATA},
        "workspace": str(workspace)}, indent=2)+"\n")
    return workspace


def original_worker():
    sys.path.insert(0, str(ROOT))
    import torch
    from ampd.config import load_config
    from ampd.runner import ExperimentRunner
    torch.set_num_threads(1)
    out = ROOT/"experiments/original_configs_2026-11-10"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in ["process_mlp", "process_ordinal"]:
        cfg = load_config(ROOT/f"configs/{name}.yaml", ["experiment.output_dir=runs/original_configs_2026-11-10"])
        runner = ExperimentRunner(cfg)
        result = runner.run()
        results.append({"name": name, "run_dir": result["run_dir"], "metrics": result["metrics"]})
        (out/"results.json").write_text(json.dumps(results, indent=2)+"\n")


def command(stage):
    if stage == "original":
        return [sys.executable, "scripts/reproduce_handoff.py", "--worker-original"]
    script = {"leakage": "run_leakage_experiment.py", "top": "run_top_methods.py",
              "isolated": "run_isolated_inference.py", "nohistory": "run_top_history_ablation.py"}[stage]
    return [sys.executable, "-u", "scripts/"+script]


def main(args):
    backend = args.backend or ("macos" if sys.platform == "darwin" else None)
    if backend is None:
        raise ValueError("On Linux/Windows select --backend python-audit explicitly; it is weaker than the macOS OS sandbox.")
    if backend == "macos" and sys.platform != "darwin":
        raise ValueError("macos backend requires macOS")
    job, data = Path(args.workdir).resolve(), Path(args.data).resolve()
    if job == ROOT or ROOT.is_relative_to(job) or data.is_relative_to(job):
        raise ValueError("Workdir must be separate from the source/data directories")
    workspace = prepare(ROOT, job, data, args.resume)
    print(f"Clean reproduction workspace: {workspace}", flush=True)
    if args.prepare_only:
        return
    env = os.environ.copy()
    env.update({"AMPD_ISOLATION_BACKEND": backend, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "MPLCONFIGDIR": str(job/"matplotlib-cache"), "PYTHONUNBUFFERED": "1"})
    manifest = json.loads((job/"manifest.json").read_text())
    if "isolation_backend" in manifest and manifest["isolation_backend"] != backend:
        raise ValueError("Cannot resume using a different isolation backend")
    manifest["isolation_backend"] = backend
    manifest["os_enforced"] = backend == "macos"
    (job/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    logs = job/"logs";logs.mkdir(exist_ok=True)
    markers = job/"stages";markers.mkdir(exist_ok=True)
    for stage in STAGES[:STAGES.index(args.stop_after)+1]:
        marker = markers/f"{stage}.json"
        if marker.exists():
            print(f"Skip completed stage: {stage}", flush=True)
            continue
        print(f"Running {stage}; log: {logs/(stage+'.log')}", flush=True)
        with (logs/f"{stage}.log").open("w") as log:
            status = subprocess.run(command(stage), cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT)
        if status.returncode:
            raise RuntimeError(f"Stage {stage} failed; inspect {logs/(stage+'.log')} then use --resume. Nothing in the original source/results was overwritten.")
        marker.write_text(json.dumps({"stage": stage, "completed_at_utc": datetime.now(timezone.utc).isoformat()})+"\n")
        print(f"Completed {stage}", flush=True)
    print(f"Reports: {workspace/'experiments'}", flush=True)
    print(f"Manifest: {job/'manifest.json'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workdir", default="runs/teammate_reproduction")
    p.add_argument("--data", default="amp_data")
    p.add_argument("--backend", choices=["macos", "python-audit"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--stop-after", choices=STAGES, default="nohistory")
    p.add_argument("--worker-original", action="store_true", help=argparse.SUPPRESS)
    parsed = p.parse_args()
    if parsed.worker_original:
        original_worker()
    else:
        main(parsed)
