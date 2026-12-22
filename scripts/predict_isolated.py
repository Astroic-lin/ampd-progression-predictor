"""Prediction-only child: model package + one arrived batch via stdin.

Launched by run_isolated_inference.py under a macOS sandbox denying raw data,
scoring files and every run directory other than this model package.
"""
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
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "amp-isolated-matplotlib"))


def run(bundle):
    reads = []

    def audit(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            reads.append(os.fsdecode(args[0]))

    sys.addaudithook(audit)
    # These files exist; failure must come from the OS access policy.
    denied = []
    for probe in [ROOT / "amp_data/train_clinical_data.csv",
                  ROOT / "amp_data/train_proteins.csv",
                  ROOT / "experiments/original_configs_2026-11-10/results.json"]:
        try:
            with probe.open("rb") as stream:
                stream.read(1)
        except PermissionError:
            denied.append(str(probe))
        else:
            raise RuntimeError(f"Raw-data isolation failed: {probe}")

    import numpy as np
    import torch
    from ampd.models import build_model
    from ampd.evaluation.decision import point_from_output
    from ampd.inference_stream import StreamProcessFeatures

    torch.set_num_threads(1)
    specification = json.loads((bundle / "model.json").read_text())
    model = build_model(specification["model"], specification["input_dim"], specification["output_dim"])
    model.load_state_dict(torch.load(bundle / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    pre = np.load(bundle / "preprocessor.npz")
    builder = StreamProcessFeatures(specification["months"], specification["history_mode"])
    processed, batches = 0, 0
    for line in sys.stdin:
        message = json.loads(line)
        if message["command"] == "finish":
            break
        if set(message) != {"command", "events"} or message["command"] != "predict":
            raise ValueError("Unsupported inference input")
        events = message["events"]
        raw = np.stack([builder.update(event) for event in events])
        inputs = np.where(np.isfinite(raw), raw, pre["impute"])
        inputs = ((inputs - pre["mean"]) / pre["std"]).astype(np.float32)
        with torch.no_grad():
            output = model(torch.from_numpy(inputs))
            point = point_from_output(output, specification["model"]["output_type"]).numpy()
        result = [{"visit_id": event["visit_id"], "predictions": point[i].tolist()}
                  for i, event in enumerate(events)]
        print(json.dumps({"predictions": result}), flush=True)
        processed += len(events)
        batches += 1
    (bundle / "access_audit.json").write_text(json.dumps({
        "pid": os.getpid(), "raw_data_probes_denied": denied,
        "events_processed": processed, "batches_processed": batches,
        "event_fields": sorted(StreamProcessFeatures.FIELDS),
        "history_mode": specification["history_mode"],
        "bundle_reads": sorted(set(p for p in reads if str(bundle) in p)),
        "label_or_clinical_table_inputs": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    run(Path(parser.parse_args().bundle).resolve())
