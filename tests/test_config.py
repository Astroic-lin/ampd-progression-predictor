from ampd.config import load_config


def test_load_smoke():
    cfg = load_config("configs/smoke.yaml")
    assert cfg["model"]["name"] == "mlp"
    assert cfg["trainer"]["max_epochs"] == 2


def test_override():
    cfg = load_config("configs/smoke.yaml", ["trainer.max_epochs=1", "data.standardize=false"])
    assert cfg["trainer"]["max_epochs"] == 1
    assert cfg["data"]["standardize"] is False
