import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ampd.isolation_runtime import isolation_backend, prediction_command
from scripts.reproduce_handoff import DATA, prepare


def test_backend_requires_explicit_portable_choice(monkeypatch, tmp_path):
    monkeypatch.delenv("AMPD_ISOLATION_BACKEND", raising=False)
    monkeypatch.setattr("ampd.isolation_runtime.platform.system", lambda: "Linux")
    with pytest.raises(RuntimeError, match="explicitly weaker"):
        isolation_backend()
    monkeypatch.setenv("AMPD_ISOLATION_BACKEND", "python-audit")
    assert "predict_audit_guard.py" in prediction_command(tmp_path, tmp_path/"scripts/predict_isolated.py")[1]


def test_prepare_excludes_historical_reports_and_can_resume(tmp_path):
    source, data, job = tmp_path/"source", tmp_path/"data", tmp_path/"job"
    for name in ["ampd", "scripts", "configs", "audits", "experiments"]:
        (source/name).mkdir(parents=True)
        (source/name/"dummy.py").write_text("# test\n")
    for name in ["folds.csv", "requirements.txt"]:
        (source/name).write_text("test\n")
    data.mkdir()
    for name in DATA:
        (data/name).write_text("synthetic\n")
    workspace = prepare(source, job, data)
    assert not list((workspace/"experiments").iterdir())
    assert (workspace/"amp_data/train_proteins.csv").read_text() == "synthetic\n"
    assert prepare(source, job, data, resume=True) == workspace
    (data/DATA[0]).write_text("changed\n")
    with pytest.raises(ValueError, match="Dataset changed"):
        prepare(source, job, data, resume=True)


def test_portable_child_denies_raw_data_but_reads_model_bundle(tmp_path):
    root, bundle = tmp_path/"project", tmp_path/"project/runs/model_bundle"
    (root/"scripts").mkdir(parents=True)
    (root/"amp_data").mkdir()
    (root/"amp_data/train.csv").write_text("not available\n")
    bundle.mkdir(parents=True)
    (bundle/"weights.txt").write_text("learned parameters\n")
    probe = root/"scripts/probe.py"
    probe.write_text('''import json,sys
from pathlib import Path
bundle=Path(sys.argv[2]);root=Path(__file__).parents[1]
try:
 (root/'amp_data/train.csv').read_text()
except PermissionError:
 assert (bundle/'weights.txt').read_text()=='learned parameters\\n'
 (bundle/'access_audit.json').write_text(json.dumps({'raw_read_denied':True}))
else:
 raise RuntimeError('raw file was accessible')
''')
    guard = Path(__file__).resolve().parents[1]/"scripts/predict_audit_guard.py"
    subprocess.run([sys.executable, str(guard), "--script", str(probe), "--bundle", str(bundle)], check=True)
    result = json.loads((bundle/"access_audit.json").read_text())
    assert result["raw_read_denied"] and result["isolation_backend"] == "python-audit" and not result["os_enforced"]
