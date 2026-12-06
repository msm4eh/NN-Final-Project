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
import src.train
from src.train import (
    apply_overrides,
    class_weights,
    macro_f1_without,
    majority_baseline,
    make_optimizer,
    pick_device,
    run_epoch,
    train,
)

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


def test_freeze_backbone_trains_only_the_final_layer():
    model = build_model("resnet18", num_classes=len(CLASSES), pretrained=False, freeze_backbone=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fc.weight", "fc.bias"}
    assert all(p.requires_grad for p in build_model("resnet18", 3, pretrained=False).parameters())


def test_frozen_backbone_batchnorm_statistics_do_not_change():
    model = build_model("resnet18", num_classes=len(CLASSES), pretrained=False, freeze_backbone=True)
    before = model.layer1[0].bn1.running_mean.clone()
    data = [(torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]))]
    optimizer = make_optimizer(model, {"lr": 0.1, "weight_decay": 0.0, "backbone_lr_factor": 1.0})
    run_epoch(model, data, torch.nn.CrossEntropyLoss(), torch.device("cpu"), optimizer)
    assert torch.equal(model.layer1[0].bn1.running_mean, before)


def test_make_optimizer_uses_separate_learning_rates():
    tcfg = {"lr": 0.01, "weight_decay": 0.0, "backbone_lr_factor": 0.1}
    model = build_model("resnet18", num_classes=len(CLASSES), pretrained=False)
    head, backbone = make_optimizer(model, tcfg).param_groups
    assert head["lr"] == pytest.approx(0.01) and backbone["lr"] == pytest.approx(0.001)
    frozen = build_model("resnet18", num_classes=len(CLASSES), pretrained=False, freeze_backbone=True)
    assert len(make_optimizer(frozen, tcfg).param_groups) == 1


def test_apply_overrides():
    train_cfg = {"freeze_backbone": False, "backbone_lr_factor": 1.0, "device": "auto"}
    cfg = {"data": {"seed": 42}, "train": dict(train_cfg)}
    assert apply_overrides(cfg) == {"data": {"seed": 42}, "train": train_cfg}
    apply_overrides(cfg, seed=7, freeze_backbone=True, backbone_lr_factor=0.1, device="cpu")
    assert cfg == {"data": {"seed": 7}, "train": {"freeze_backbone": True, "backbone_lr_factor": 0.1, "device": "cpu"}}


def test_full_run_reports_macro_f1_and_gap(cfg):
    metrics = train(cfg, epochs=1)  # no limit_batches: the val metrics are computed
    assert 0 <= metrics["val_macro_f1"] <= 1
    assert metrics["train_val_gap"] == pytest.approx(metrics["best_train_acc"] - metrics["best_val_acc"])
    assert set(metrics["val_accuracy_per_source"]) == {"taco_official"}


def test_smoke_run_skips_val_metrics(cfg):
    assert train(cfg, epochs=1, limit_batches=1)["val_macro_f1"] is None


def test_train_runs_with_frozen_backbone(cfg):
    cfg["train"].update(freeze_backbone=True, backbone_lr_factor=0.1)
    assert train(cfg, epochs=1, limit_batches=1)["epochs_run"] == 1


def test_class_weights():
    weights = class_weights([0, 0, 0, 1], n_classes=2)  # 4 / (2 * 3) and 4 / (2 * 1)
    assert weights.tolist() == pytest.approx([2 / 3, 2.0])
    assert class_weights([0, 1, 2], n_classes=3).tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_class_weights_rejects_empty_class():
    with pytest.raises(ValueError, match=r"\[1\]"):
        class_weights([0, 0, 2], n_classes=3)


def test_macro_f1_without():
    per_class = {"madaffald": {"f1": 1.0}, "plast": {"f1": 0.8}, "pap": {"f1": 0.2}}
    assert macro_f1_without(per_class, "madaffald") == pytest.approx(0.5)


def test_apply_overrides_imbalance():
    cfg = {"data": {"seed": 42}, "train": {"imbalance": "none"}}
    assert apply_overrides(cfg)["train"]["imbalance"] == "none"
    assert apply_overrides(cfg, imbalance="oversample")["train"]["imbalance"] == "oversample"


@pytest.mark.parametrize("option", ["none", "weighted_loss", "oversample"])
def test_val_loss_is_always_unweighted(cfg, monkeypatch, option):
    seen = []  # (training?, criterion weight) per run_epoch call

    def spy(model, loader, criterion, device, optimizer=None, limit_batches=None):
        seen.append((optimizer is not None, criterion.weight))
        return run_epoch(model, loader, criterion, device, optimizer, limit_batches)

    train_csv = Path(cfg["data"]["data_dir"]) / "splits" / "train.csv"
    rows = pd.read_csv(train_csv)
    plast = rows[rows["label"] == "plast"]
    pd.concat([rows, plast, plast]).to_csv(train_csv, index=False)  # plast 6 images, every other class 2

    monkeypatch.setattr(src.train, "run_epoch", spy)
    cfg["train"]["imbalance"] = option
    train(cfg, epochs=1, limit_batches=1)
    (train_step, train_weight), (val_step, val_weight) = seen
    assert train_step and not val_step
    assert val_weight is None
    if option == "weighted_loss":
        n_total, n = 2 * len(CLASSES) + 4, len(CLASSES)
        expected = [n_total / (n * (6 if c == "plast" else 2)) for c in CLASSES]
        assert train_weight.tolist() == pytest.approx(expected)
    else:
        assert train_weight is None


def test_full_run_reports_macro_f1_without_madaffald(cfg):
    metrics = train(cfg, epochs=1)
    assert 0 <= metrics["val_macro_f1_without_madaffald"] <= 1
    assert train(cfg, epochs=1, limit_batches=1)["val_macro_f1_without_madaffald"] is None
