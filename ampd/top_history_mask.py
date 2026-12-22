"""Current-visit-only features and inference for the top-solution adaptations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import lightgbm as lgb

from .inference_stream import StreamProcessFeatures
from .top_methods import first_mlp, fourth_mlp, nn_predict, decision_from_distribution, rounded


TARGETS = [f"updrs_{i}" for i in range(1, 5)]
HORIZONS = [0, 6, 12, 24]


def current_process(events, months):
    # A fresh builder per event makes access to any preceding event impossible.
    return np.stack([StreamProcessFeatures(months, "current_only").update(e) for e in events])


def first_features(process, visit_months, target_indices, horizons, has_protein):
    target_months = np.asarray(visit_months) + np.asarray(horizons)
    return np.c_[process, target_months, horizons, has_protein, np.eye(4)[target_indices]]


def group_from_current(months, rule="unknown"):
    if rule == "unknown":
        return np.full(len(months), "unknown", dtype=object)
    if rule == "current_signal":
        # The current nonannual visit itself is visible. An annual current visit
        # cannot establish absence of earlier nonannual visits, so stays unknown.
        return np.where(np.asarray(months) % 12 != 0, "ill", "unknown")
    raise ValueError(rule)


def prediction_grid(events, months):
    process = current_process(events, months)
    n = len(events)
    index = np.repeat(np.arange(n), 16)
    target = np.tile(np.repeat(np.arange(4), 4), n)
    horizon = np.tile(HORIZONS, 4*n)
    visit_month = np.asarray([e["visit_month"] for e in events])[index]
    p = process[index]
    first = first_features(p, visit_month, target, horizon, np.ones(len(index)))
    fourth = np.c_[visit_month + horizon, p[:, :len(months)]]
    return first, fourth, visit_month, target, horizon


def transform(X, path):
    pre = np.load(path)
    a = np.where(np.isfinite(X), X, pre["impute"])
    return ((a-pre["mean"])/pre["std"]).astype(np.float32)


def group_predictions(parameters, visit_months, target, horizon, rule):
    lookup = {(item["target"], item["group"]): item for item in parameters}
    groups = group_from_current(visit_months, rule)
    values = np.zeros(len(target))
    for ti, name in enumerate(TARGETS):
        for group in ["unknown", "ill"]:
            use = (target == ti) & (groups == group)
            if not use.any():
                continue
            item = lookup[(name, group)]
            months = visit_months[use] + horizon[use]
            spec = item["values"]
            if item["type"] == "constant":
                values[use] = spec[0]
            elif item["type"] == "linear":
                if name == "updrs_4":
                    months = np.clip(months, 60, None)
                values[use] = np.clip(np.rint(spec[0][0] + months*spec[0][1]), 0, None)
            elif item["type"] == "step":
                indices = np.searchsorted(spec[0], months, side="right")-1
                values[use] = np.asarray(spec[1])[np.clip(indices, 0, len(spec[1])-1)]
            else:
                raise ValueError(item["type"])
    return values


class TopCurrentPredictor:
    def __init__(self, bundle):
        self.bundle = Path(bundle)
        self.spec = json.loads((self.bundle/"model.json").read_text())
        self.models = {}
        for version in ["frozen", "retrained"]:
            directory = self.bundle/version
            nn = first_mlp(21)
            nn.load_state_dict(torch.load(directory/"rank1_nn.pt", weights_only=True, map_location="cpu"))
            nn.eval()
            deep = []
            for name in TARGETS:
                model = fourth_mlp(11)
                model.load_state_dict(torch.load(directory/f"rank4_{name}.pt", weights_only=True, map_location="cpu"))
                model.eval()
                deep.append(model)
            self.models[version] = {
                "nn": nn, "fourth": deep, "lgb": lgb.Booster(model_file=str(directory/"rank1_lgb.txt")),
                "groups": json.loads((directory/"rank5_parameters.json").read_text()),
                "current_groups": json.loads((directory/"rank5_current_parameters.json").read_text()),
            }

    def predict(self, events):
        first, fourth, month, target, horizon = prediction_grid(events, self.spec["months"])
        results = {}
        for version, models in self.models.items():
            directory = self.bundle/version
            probabilities = models["lgb"].predict(first)
            point = decision_from_distribution(probabilities)
            nn = nn_predict(models["nn"], transform(first, directory/"rank1_nn_preprocessor.npz"))
            fourth_x = transform(fourth, directory/"rank4_preprocessor.npz")
            fourth_point = np.zeros(len(first))
            for i, model in enumerate(models["fourth"]):
                use = target == i
                fourth_point[use] = nn_predict(model, fourth_x[use])
            methods = {
                "rank4_deep_mlp": rounded(fourth_point),
                "rank5_group_trends": group_predictions(models["groups"], month, target, horizon, "unknown"),
                "rank5_current_signal": group_predictions(models["current_groups"], month, target, horizon, "current_signal"),
                "rank1_lgb_distribution": point,
                "rank1_lgb_mean": rounded(probabilities @ np.arange(87)),
                "rank1_smape_nn": rounded(nn),
                "rank1_equal_blend": rounded(.5*point+.5*nn),
            }
            for name, values in methods.items():
                results[f"{version}_{name}"] = np.asarray(values).reshape(len(events), 16)
        return results
