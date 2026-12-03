"""Tests for the model and training loop (issue #10). Fake images, no real data, no downloads."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from src.labels import CLASSES
from src.model import build_model
from src.split import COLUMNS
from src.train import majority_baseline, pick_device, train

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_build_model_output_shape():
    model = build_model("resnet18", num_classes=len(CLASSES), pretrained=False)
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, len(CLASSES))


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError, match="vgg"):
        build_model("vgg", num_classes=3, pretrained=False)


def test_majority_baseline():
    assert majority_baseline([0, 0, 1], [0, 1, 1, 0]) == 0.5


def test_pick_device_prefers_mps_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device("auto").type == "mps"


@pytest.fixture
def cfg(tmp_path):
    """Config pointing at a fake data dir and a temporary output dir."""
    rng = np.random.default_rng(0)
    (tmp_path / "crops").mkdir()
    (tmp_path / "splits").mkdir()
    for split in ("train", "val", "test"):
        rows = []
        for i, label in enumerate(CLASSES * 2):
            path = f"crops/{split}_{i:02d}.png"
            Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(tmp_path / path)
            rows.append((path, label, f"taco_official:{split}_{i}", "taco_official"))
        pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp_path / f"splits/{split}.csv", index=False)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["data"]["data_dir"] = str(tmp_path)
    config["loader"].update(batch_size=4, num_workers=0)
    config["train"].update(output_dir=str(tmp_path / "out"), pretrained=False, device="cpu", epochs=2)
    return config


def test_train_writes_run_folder(cfg, tmp_path):
    metrics = train(cfg, limit_batches=2)
    run = tmp_path / "out" / cfg["train"]["run_name"]
    for name in ("best.pt", "metrics.json", "log.csv", "config.yaml"):
        assert (run / name).exists()
    saved = json.loads((run / "metrics.json").read_text())
    assert saved["seed"] == cfg["data"]["seed"]
    assert saved["epochs_run"] == 2
    assert 0 <= saved["majority_baseline_val_acc"] <= 1
    assert len(pd.read_csv(run / "log.csv")) == 2
    assert metrics == saved
    ckpt = torch.load(run / "best.pt", weights_only=False)
    assert set(ckpt) >= {"model_state", "config"}
    assert ckpt["config"]["train"]["model"] == "resnet18"

def test_train_never_loads_test_split(cfg, tmp_path):
    (tmp_path / "splits" / "test.csv").unlink()
    train(cfg, epochs=1, limit_batches=1)  # would raise if the test CSV were read


def test_early_stopping(cfg):
    cfg["train"].update(lr=0.0, patience=1, epochs=5)  # lr 0: val loss never improves after epoch 1
    metrics = train(cfg, limit_batches=1)
    assert metrics["stopped_early"] and metrics["epochs_run"] == 2
