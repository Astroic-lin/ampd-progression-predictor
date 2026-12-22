"""Prediction-only, zero-history child for top-solution ablations."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "amp-top-nohistory-matplotlib"))


def run(bundle):
    denied = []
    for file in [ROOT/"amp_data/train_clinical_data.csv", ROOT/"amp_data/train_proteins.csv",
                 ROOT/"experiments/top_methods_2026-11-10/summary.csv"]:
        try:
            with file.open("rb") as stream:
                stream.read(1)
        except PermissionError:
            denied.append(str(file))
        else:
            raise RuntimeError(f"Raw-file isolation failed: {file}")
    import torch
    from ampd.top_history_mask import TopCurrentPredictor
    torch.set_num_threads(1)
    predictor = TopCurrentPredictor(bundle)
    count = batches = 0
    for line in sys.stdin:
        message = json.loads(line)
        if message["command"] == "finish":
            break
        if set(message) != {"command", "events"} or message["command"] != "predict":
            raise ValueError("Unsupported inference request")
        events = message["events"]
        predictions = predictor.predict(events)
        response = [{"visit_id": event["visit_id"],
                     "methods": {name: values[i].tolist() for name, values in predictions.items()}}
                    for i, event in enumerate(events)]
        print(json.dumps({"predictions": response}), flush=True)
        count += len(events)
        batches += 1
    (bundle/"access_audit.json").write_text(json.dumps({
        "pid": os.getpid(), "raw_file_probes_denied": denied, "events_processed": count,
        "batches_processed": batches, "history_window": 0, "patient_history_cache": False,
        "event_fields": ["visit_id", "patient_id", "visit_month"],
        "trained_model_parameters_only": True,
    }, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True)
    run(Path(p.parse_args().bundle).resolve())
