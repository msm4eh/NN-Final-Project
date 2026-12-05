"""Evaluate a trained checkpoint on the val (or, explicitly, test) split (issue #11).

Class names and their order come from ``src/labels.py``.
"""
from __future__ import annotations

import torch
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader, SequentialSampler

from src.labels import CLASSES


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: str = "cpu") -> tuple[list[int], list[int], list[float]]:
    """Run the model on every image of a loader, keeping the CSV order.

    Args:
        model: Trained classifier that outputs one score per class.
        loader: Val or test loader from ``get_dataloaders``. Must not shuffle, so row ``i`` of
            the results is row ``i`` of the split CSV.
        device: Where to run the model (``"cpu"``, ``"cuda"`` or ``"mps"``).

    Returns:
        ``(y_true, y_pred, confidence)``: true class, predicted class and the softmax
        probability of the predicted class, one entry per image.

    Raises:
        ValueError: If the loader shuffles.
    """
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("predict needs a loader that does not shuffle (val/test), so rows keep the CSV order")
    model.eval().to(device)
    y_true, y_pred, confidence = [], [], []
    for images, labels in loader:
        probs = torch.softmax(model(images.to(device)), dim=1)
        conf, pred = probs.max(dim=1)
        y_true += labels.tolist()
        y_pred += pred.cpu().tolist()
        confidence += conf.cpu().tolist()
    return y_true, y_pred, confidence


def compute_metrics(y_true: list[int], y_pred: list[int], sources: list[str]) -> dict:
    """Compute overall, per-class and per-source metrics.

    Args:
        y_true: True class index of each image.
        y_pred: Predicted class index of each image, in the same order.
        sources: ``source`` of each image (e.g. ``taco_official``, ``tuwien``), in the same order.

    Returns:
        Dict with ``n``, ``accuracy``, ``macro_f1``, ``per_class`` (precision, recall, f1 and
        support for every class in ``CLASSES``) and ``accuracy_per_source``.

    Raises:
        ValueError: If the three lists have different lengths or are empty.
    """
    if not len(y_true) == len(y_pred) == len(sources) or not y_true:
        raise ValueError("y_true, y_pred and sources must be non-empty and the same length")

    report = classification_report(
        y_true, y_pred, labels=list(range(len(CLASSES))), target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    per_class = {
        name: {"precision": report[name]["precision"], "recall": report[name]["recall"],
               "f1": report[name]["f1-score"], "support": int(report[name]["support"])}
        for name in CLASSES
    }
    per_source = {}
    for source in sorted(set(sources)):
        rows = [i for i, s in enumerate(sources) if s == source]
        per_source[source] = accuracy_score([y_true[i] for i in rows], [y_pred[i] for i in rows])

    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": per_class,
        "accuracy_per_source": per_source,
    }
