"""Tests for the evaluation script (issue #11). Fake predictions, a tiny fake model and an untrained checkpoint."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data import ROOT
from src.evaluate import KNOWN_LIMITATION, compute_metrics, load_model, main, predict, save_misclassified_grid
from src.labels import CLASSES
from src.model import build_model
from src.split import COLUMNS

Y_TRUE = [0, 0, 1, 1, 2, 4, 4, 4, 5, 6]
Y_PRED = [0, 1, 1, 1, 2, 4, 4, 3, 6, 6]
SOURCES = ["tuwien", "tuwien"] + ["taco_official"] * 8


def test_metrics_match_scikit_learn():
    metrics = compute_metrics(Y_TRUE, Y_PRED, SOURCES)
    expected = classification_report(
        Y_TRUE, Y_PRED, labels=list(range(len(CLASSES))), target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    assert metrics["n"] == 10
    assert metrics["accuracy"] == pytest.approx(7 / 10)
    assert metrics["macro_f1"] == pytest.approx(
        f1_score(Y_TRUE, Y_PRED, labels=list(range(len(CLASSES))), average="macro", zero_division=0)
    )
    for name in CLASSES:
        assert metrics["per_class"][name]["precision"] == pytest.approx(expected[name]["precision"])
        assert metrics["per_class"][name]["recall"] == pytest.approx(expected[name]["recall"])
        assert metrics["per_class"][name]["f1"] == pytest.approx(expected[name]["f1-score"])
        assert metrics["per_class"][name]["support"] == expected[name]["support"]


def test_every_class_listed_even_without_images():
    metrics = compute_metrics(Y_TRUE, Y_PRED, SOURCES)
    assert list(metrics["per_class"]) == CLASSES  # class 3 (pap) has no true images here
    assert metrics["per_class"][CLASSES[3]]["support"] == 0


def test_accuracy_per_source():
    metrics = compute_metrics(Y_TRUE, Y_PRED, SOURCES)
    assert metrics["accuracy_per_source"] == {"taco_official": pytest.approx(6 / 8), "tuwien": pytest.approx(1 / 2)}


@pytest.mark.parametrize("y_pred, sources", [([0], SOURCES), (Y_PRED, ["tuwien"])])
def test_mismatched_lengths_raise(y_pred, sources):
    with pytest.raises(ValueError):
        compute_metrics(Y_TRUE, y_pred, sources)


def _fake_model_and_data(n=10):
    """Tiny linear model on random 3x8x8 'images', with fixed seed."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, len(CLASSES)))
    images, labels = torch.randn(n, 3, 8, 8), torch.arange(n) % len(CLASSES)
    return model, TensorDataset(images, labels)


def test_predict_keeps_order_and_matches_model():
    model, data = _fake_model_and_data()
    y_true, y_pred, conf = predict(model, DataLoader(data, batch_size=4))
    probs = torch.softmax(model(data.tensors[0]), dim=1)
    assert y_true == data.tensors[1].tolist()  # same order as the dataset, across batches
    assert y_pred == probs.argmax(dim=1).tolist()
    assert conf == pytest.approx(probs.max(dim=1).values.tolist())
    assert all(0 < c <= 1 for c in conf)


def test_predict_refuses_shuffled_loader():
    model, data = _fake_model_and_data()
    with pytest.raises(ValueError, match="shuffle"):
        predict(model, DataLoader(data, batch_size=4, shuffle=True))


@pytest.fixture
def run(tmp_path):
    """Fake data dir (val/test split CSVs with tiny images), config file and untrained checkpoint."""
    (tmp_path / "crops").mkdir()
    (tmp_path / "splits").mkdir()
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        rows = []
        for i, label in enumerate(CLASSES):
            path = f"crops/{split}_{i}.png"
            Image.fromarray(rng.integers(0, 256, (40, 30, 3), dtype=np.uint8)).save(tmp_path / path)
            source = "tuwien" if label == "madaffald" else "taco_official"
            rows.append((path, label, f"{split}/{i}.jpg", source))
        pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp_path / f"splits/{split}.csv", index=False)

    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["data"]["data_dir"] = str(tmp_path)
    cfg["loader"].update(batch_size=4, num_workers=0)
    cfg["train"]["device"] = "cpu"
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    torch.manual_seed(0)
    model = build_model(cfg["train"]["model"], len(CLASSES), pretrained=False)
    ckpt = tmp_path / "run" / "best.pt"
    ckpt.parent.mkdir()
    torch.save({"model_state": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": 3}, ckpt)
    return tmp_path, ckpt


def test_main_writes_outputs_in_csv_order(run):
    tmp, ckpt = run
    main(["--ckpt", str(ckpt), "--config", str(tmp / "cfg.yaml")])
    out = ckpt.parent / "eval_val"
    assert {p.name for p in out.iterdir()} == {"metrics.json", "predictions.csv", "confusion_matrix.png",
                                               "misclassified.png"}
    preds, val = pd.read_csv(out / "predictions.csv"), pd.read_csv(tmp / "splits/val.csv")
    assert list(preds.columns) == ["path", "image_id", "source", "true", "pred", "confidence"]
    assert preds["path"].tolist() == sorted(val["path"])  # same order as the split CSV (sorted by path)
    assert set(preds["pred"]) <= set(CLASSES)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["split"] == "val" and metrics["epoch"] == 3 and metrics["n"] == len(CLASSES)
    assert metrics["known_limitations"] == [KNOWN_LIMITATION]
    assert set(metrics["accuracy_per_source"]) == {"taco_official", "tuwien"}


def test_test_split_only_on_request(run):
    tmp, ckpt = run
    test_csv = tmp / "splits/test.csv"
    main(["--ckpt", str(ckpt), "--config", str(tmp / "cfg.yaml"), "--split", "test"])
    assert (ckpt.parent / "eval_test" / "metrics.json").is_file()
    test_csv.unlink()  # the default (val) run must not even open the test CSV
    main(["--ckpt", str(ckpt), "--config", str(tmp / "cfg.yaml")])


def test_load_model_rejects_wrong_classes(run):
    _, ckpt = run
    saved = torch.load(ckpt)
    torch.save({**saved, "classes": list(reversed(CLASSES))}, ckpt)
    with pytest.raises(ValueError, match="classes"):
        load_model(ckpt)

def _fake_images(folder, n):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        paths.append(f"img{i}.png")
        Image.fromarray(rng.integers(0, 256, (40, 30, 3), dtype=np.uint8)).save(folder / paths[-1])
    return paths


def test_misclassified_grid_picks_most_confident_wrong(tmp_path):
    rows = pd.DataFrame({"path": _fake_images(tmp_path, 6), "label": [CLASSES[0]] * 6})
    y_pred = [0, 1, 1, 2, 0, 1]  # rows 0 and 4 are right, so they are skipped even though confident
    confidence = [0.9, 0.5, 0.8, 0.7, 0.99, 0.6]
    out = tmp_path / "misclassified.png"
    assert save_misclassified_grid(out, rows, y_pred, confidence, tmp_path, n=2) == [2, 3]
    assert out.is_file()


def test_misclassified_grid_with_fewer_mistakes_than_n(tmp_path):
    rows = pd.DataFrame({"path": _fake_images(tmp_path, 6), "label": [CLASSES[0]] * 6})
    out = tmp_path / "misclassified.png"
    shown = save_misclassified_grid(out, rows, [0, 1, 1, 2, 0, 1], [0.9, 0.5, 0.8, 0.7, 0.99, 0.6], tmp_path, n=16)
    assert shown == [2, 3, 5, 1] and out.is_file()
    assert save_misclassified_grid(out, rows, [0] * 6, [0.9] * 6, tmp_path, n=16) == []  # no mistakes: no crash