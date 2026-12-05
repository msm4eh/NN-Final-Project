"""Tests for the evaluation script (issue #11). Uses hard-coded predictions and a tiny fake model."""
import pytest
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import compute_metrics, predict
from src.labels import CLASSES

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
