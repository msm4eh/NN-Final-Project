"""Evaluate a trained checkpoint on the val (or, explicitly, test) split (issue #11).

Usage, from the repo root: python -m src.evaluate --ckpt outputs/<run>/best.pt --split val
Class names and their order come from ``src/labels.py``.
"""
from __future__ import annotations

import argparse
import json
import math 
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from torch.utils.data import DataLoader, SequentialSampler  # noqa: E402

from src.data import ROOT, get_dataloaders  # noqa: E402
from src.labels import CLASSES  # noqa: E402
from src.model import build_model  # noqa: E402
from src.split import load_crops  # noqa: E402

KNOWN_LIMITATION = (
    "No hazardous-waste class (D-07): batteries, aerosols, paint and bulbs will be sorted "
    "into a wrong bin, which is wrong in Copenhagen."
)


def load_model(ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    """Rebuild the trained model from a ``best.pt`` written by ``src/train.py`` (#10).

    Args:
        ckpt_path: Path to ``best.pt`` (keys ``model_state``, ``config``, ``classes``, ``epoch``).

    Returns:
        The model in eval mode, and the checkpoint dict.

    Raises:
        ValueError: If the checkpoint's classes differ from ``src/labels.py``.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if ckpt["classes"] != CLASSES:
        raise ValueError(f"Checkpoint classes {ckpt['classes']} differ from configs/categories.yaml {CLASSES}")
    model = build_model(ckpt["config"]["train"]["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.eval(), ckpt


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


def save_outputs(out_dir: Path, metrics: dict, rows: pd.DataFrame, y_pred: list[int], confidence: list[float],
                 cmap: str) -> None:
    """Write metrics.json, predictions.csv and confusion_matrix.png.

    Args:
        out_dir: Folder to write into; created if missing.
        metrics: Output of ``compute_metrics`` (plus any extra keys to store).
        rows: The split CSV rows, in the same order as ``y_pred``.
        y_pred: Predicted class index per row.
        confidence: Probability of the predicted class per row.
        cmap: Matplotlib colormap for the confusion matrix.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    preds = rows[["path", "image_id", "source"]].assign(
        true=rows["label"], pred=[CLASSES[i] for i in y_pred], confidence=np.round(confidence, 4))
    preds.to_csv(out_dir / "predictions.csv", index=False)

    y_true = [CLASSES.index(label) for label in rows["label"]]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))), normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(np.nan_to_num(cm), cmap=cmap, vmin=0, vmax=1)
    ax.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True", title="Confusion matrix (share of each true class)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for (i, j), value in np.ndenumerate(np.nan_to_num(cm)):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

def save_misclassified_grid(out_path: Path, rows: pd.DataFrame, y_pred: list[int], confidence: list[float],
                            data_dir: Path, n: int) -> list[int]:
    """Save a grid of the wrong predictions the model was most confident about.

    Args:
        out_path: PNG file to write.
        rows: The split CSV rows (``path``, ``label``), in the same order as ``y_pred``.
        y_pred: Predicted class index per row.
        confidence: Probability of the predicted class per row.
        data_dir: Folder the ``path`` column is relative to.
        n: Maximum number of images; fewer are shown if the model made fewer mistakes.

    Returns:
        The row numbers shown, most confident first.
    """
    labels, paths = rows["label"].tolist(), rows["path"].tolist()
    wrong = [i for i in range(len(labels)) if CLASSES.index(labels[i]) != y_pred[i]]
    shown = sorted(wrong, key=lambda i: -confidence[i])[:n]

    cols = math.ceil(math.sqrt(n))  # 16 -> 4x4
    grid_rows = math.ceil(n / cols)
    fig, axes = plt.subplots(grid_rows, cols, figsize=(3 * cols, 3.3 * grid_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), shown):
        with Image.open(data_dir / paths[i]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"true: {labels[i]}\npred: {CLASSES[y_pred[i]]} ({confidence[i]:.2f})", fontsize=8)
    fig.suptitle(f"Most confident wrong predictions ({len(shown)} of {len(wrong)})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return shown


def main(argv: list[str] | None = None) -> None:
    """Evaluate a checkpoint on one split and save the results next to it.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True, help="best.pt written by src/train.py")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="test is only used when asked for explicitly (AGENTS.md rule 6)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    args = parser.parse_args(argv)
    from src.train import pick_device  # here, not at the top: src/train.py imports this module (#12)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    loader = get_dataloaders(cfg, include_test=args.split == "test")[args.split]
    data_dir = ROOT / cfg["data"]["data_dir"]
    rows = load_crops(data_dir / cfg["data"]["splits_subdir"] / f"{args.split}.csv", cfg["data"]["sources"])

    model, ckpt = load_model(args.ckpt)
    y_true, y_pred, confidence = predict(model, loader, pick_device(cfg["train"]["device"]))
    metrics = compute_metrics(y_true, y_pred, rows["source"].tolist())
    metrics.update(split=args.split, checkpoint=str(args.ckpt), epoch=ckpt["epoch"],
                   known_limitations=[KNOWN_LIMITATION])
    out_dir = args.ckpt.parent / f"{cfg['evaluate']['output_prefix']}{args.split}"
    save_outputs(out_dir, metrics, rows, y_pred, confidence, cfg["evaluate"]["cm_cmap"])
    shown = save_misclassified_grid(out_dir / "misclassified.png", rows, y_pred, confidence, data_dir,
                                    cfg["evaluate"]["n_misclassified"])

    print(f"{args.split}: accuracy {metrics['accuracy']:.4f}, macro-F1 {metrics['macro_f1']:.4f} (n={metrics['n']})")
    for source, acc in metrics["accuracy_per_source"].items():
        print(f"  accuracy on {source}: {acc:.4f}")
    print(f"Known limitation: {KNOWN_LIMITATION}")
    print(f"Wrote metrics.json, predictions.csv, confusion_matrix.png and misclassified.png "
          f"({len(shown)} images) to {out_dir}")

if __name__ == "__main__":
    main()
