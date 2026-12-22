import numpy as np
import torch

from ampd.config import load_config
from ampd.data.clinical import build_all_data
from ampd.data.dataset import make_loader
from ampd.models import build_model
from ampd.training.losses import masked_mae


def test_data_and_forward():
    cfg = load_config("configs/smoke.yaml")
    bundle = build_all_data(cfg)
    assert len(bundle.feature_names) > 0
    assert bundle.X_all.shape[0] == len(bundle.samples_all)
    assert bundle.X_eval.shape[0] == len(bundle.samples_eval)
    loader = make_loader(
        bundle.X_all[:16],
        bundle.samples_all.iloc[:16],
        bundle.target_cols,
        bundle.mask_cols,
        batch_size=8,
    )
    batch = next(iter(loader))
    model = build_model(cfg["model"], input_dim=bundle.X_all.shape[1], output_dim=len(bundle.target_cols))
    pred = model(batch["x"])
    loss = masked_mae(pred, batch["y"], batch["mask"])
    assert pred.shape == (8, len(bundle.target_cols))
    assert torch.isfinite(loss)
