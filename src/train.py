"""Train the baseline ResNet-18 classifier (issues #10, #12).

Usage:
    python -m src.train --config configs/default.yaml
    python -m src.train --config configs/default.yaml --epochs 1 --limit-batches 2

Only the train and val splits are used. The test split is never loaded here.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.data import IMBALANCE_OPTIONS, get_dataloaders
from src.evaluate import compute_metrics, predict
from src.labels import CLASSES
from src.model import build_model, keep_frozen_backbone_in_eval
from src.split import load_crops

ROOT = Path(__file__).resolve().parents[1]
LOG_COLUMNS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
UNRELIABLE_CLASS = "madaffald"  # its val scores are inflated, D-18; left out of one macro-F1 (D-26)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch.

    Args:
        seed: The seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    """Choose the compute device.

    Args:
        name: ``"auto"`` (CUDA GPU, else Apple GPU, else CPU), or a torch device name.

    Returns:
        The torch device.
    """
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


def majority_baseline(train_targets: list[int], val_targets: list[int]) -> float:
    """Accuracy of always predicting the most common training class.

    Args:
        train_targets: Class indices of the training set.
        val_targets: Class indices of the validation set.

    Returns:
        Fraction of validation samples that belong to the training majority class.
    """
    majority = Counter(train_targets).most_common(1)[0][0]
    return sum(t == majority for t in val_targets) / len(val_targets)


def class_weights(targets: list[int], n_classes: int) -> torch.Tensor:
    """Cross-entropy class weights ``n_total / (n_classes * n_class)`` (issue #13).

    Args:
        targets: Class index of each training image.
        n_classes: Number of classes.

    Returns:
        Float tensor of shape ``(n_classes,)``; a perfectly balanced set gives all ones.

    Raises:
        ValueError: If a class has no images, so its weight would be infinite.
    """
    counts = Counter(targets)
    missing = [c for c in range(n_classes) if counts[c] == 0]
    if missing:
        raise ValueError(f"Classes {missing} have no training images; cannot weight them")
    return torch.tensor([len(targets) / (n_classes * counts[c]) for c in range(n_classes)], dtype=torch.float)


def macro_f1_without(per_class: dict, excluded: str) -> float:
    """Mean F1 over all classes except one.

    The excluded class's images stay in the data, so mistakes into or out of it still
    count for the other classes (D-26).

    Args:
        per_class: ``per_class`` from ``compute_metrics``: class name to a dict with ``f1``.
        excluded: Name of the class to leave out of the mean.

    Returns:
        Unweighted mean of the remaining classes' F1.
    """
    scores = [m["f1"] for name, m in per_class.items() if name != excluded]
    return sum(scores) / len(scores)


def make_optimizer(model: nn.Module, tcfg: dict) -> AdamW:
    """Build AdamW with one learning rate for the final layer and one for the backbone.

    Args:
        model: Model whose final layer is called ``fc``.
        tcfg: The ``train`` section: ``lr``, ``weight_decay`` and ``backbone_lr_factor``.

    Returns:
        Optimizer whose first group is the final layer at ``lr``. A second group,
        the backbone at ``lr * backbone_lr_factor``, exists only if the backbone is trainable.
    """
    groups = [{"params": list(model.fc.parameters()), "lr": tcfg["lr"]}]
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.") and p.requires_grad]
    if backbone:
        groups.append({"params": backbone, "lr": tcfg["lr"] * tcfg["backbone_lr_factor"]})
    return AdamW(groups, weight_decay=tcfg["weight_decay"])


def apply_overrides(
    cfg: dict,
    seed: int | None = None,
    freeze_backbone: bool = False,
    backbone_lr_factor: float | None = None,
    device: str | None = None,
    imbalance: str | None = None,
) -> dict:
    """Apply command-line overrides to the config, so the saved config.yaml shows them.

    Args:
        cfg: Full config; it is changed in place.
        seed: If given, replaces ``data.seed`` (the one seed for loaders and training).
        freeze_backbone: If True, sets ``train.freeze_backbone``.
        backbone_lr_factor: If given, replaces ``train.backbone_lr_factor``.
        device: If given (e.g. ``"cpu"``), replaces ``train.device``.
        imbalance: If given (``none``, ``weighted_loss`` or ``oversample``), replaces ``train.imbalance``.

    Returns:
        The same config.
    """
    if seed is not None:
        cfg["data"]["seed"] = seed
    if freeze_backbone:
        cfg["train"]["freeze_backbone"] = True
    if backbone_lr_factor is not None:
        cfg["train"]["backbone_lr_factor"] = backbone_lr_factor
    if device is not None:
        cfg["train"]["device"] = device
    if imbalance is not None:
        cfg["train"]["imbalance"] = imbalance
    return cfg


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    limit_batches: int | None = None,
) -> tuple[float, float]:
    """Run one pass over a loader, training if an optimizer is given.

    Args:
        model: The model.
        loader: Batches of ``(images, labels)``.
        criterion: Loss function.
        device: Device to run on.
        optimizer: If given, weights are updated; otherwise evaluation only.
        limit_batches: Stop after this many batches (smoke tests).

    Returns:
        Mean loss per sample and accuracy over the batches seen.
    """
    training = optimizer is not None
    model.train(training)
    keep_frozen_backbone_in_eval(model)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for i, (images, labels) in enumerate(loader):
            if limit_batches is not None and i >= limit_batches:
                break
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += len(labels)
    return total_loss / seen, correct / seen


def train(
    cfg: dict,
    epochs: int | None = None,
    limit_batches: int | None = None,
    run_name: str | None = None,
) -> dict:
    """Fine-tune the model and write the run folder.

    The run folder ``<output_dir>/<run_name>/`` gets ``best.pt`` (lowest val
    loss), ``log.csv`` (one row per epoch), ``metrics.json`` and ``config.yaml``
    (the config used, with the seed).

    Args:
        cfg: Full config with ``data``, ``loader`` and ``train`` sections.
        epochs: Overrides ``train.epochs`` (smoke tests).
        limit_batches: Batches per epoch, for smoke tests only.
        run_name: Overrides ``train.run_name``.

    Returns:
        The contents of ``metrics.json`` as a dict.
    """
    tcfg = cfg["train"]
    seed = cfg["data"]["seed"]  # one seed for splits, loaders and training
    epochs = epochs or tcfg["epochs"]
    run_name = run_name or tcfg["run_name"]
    out_dir = ROOT / tcfg["output_dir"] / run_name  # an absolute output_dir is used as it is
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = pick_device(tcfg["device"])
    loaders = get_dataloaders(cfg)  # train and val only
    model = build_model(tcfg["model"], len(CLASSES), tcfg["pretrained"], tcfg["freeze_backbone"]).to(device)
    imbalance = tcfg["imbalance"]  # get_dataloaders has checked it; oversampling happens there
    weights = class_weights(loaders["train"].dataset.targets, len(CLASSES)) if imbalance == "weighted_loss" else None
    train_criterion = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))
    val_criterion = nn.CrossEntropyLoss()  # always unweighted, so every option picks its epoch the same way
    optimizer = make_optimizer(model, tcfg)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    baseline = majority_baseline(loaders["train"].dataset.targets, loaders["val"].dataset.targets)
    logger.info("Seed %d, device %s, majority baseline val acc %.4f", seed, device, baseline)
    logger.info("Imbalance handling: %s%s", imbalance, "" if weights is None else f", class weights {weights.tolist()}")

    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "run": {"seed": seed, "epochs": epochs, "limit_batches": limit_batches}}, f)

    best = {"val_loss": float("inf"), "val_acc": 0.0, "train_acc": 0.0, "epoch": 0}
    stale, epochs_run = 0, 0
    start = time.time()
    with open(out_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_COLUMNS)
        for epoch in range(1, epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = run_epoch(model, loaders["train"], train_criterion, device, optimizer, limit_batches)
            val_loss, val_acc = run_epoch(model, loaders["val"], val_criterion, device, None, limit_batches)
            scheduler.step()
            epochs_run = epoch
            writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}", f"{lr:.8f}"])
            f.flush()
            logger.info("epoch %d: train %.4f/%.4f val %.4f/%.4f", epoch, train_loss, train_acc, val_loss, val_acc)
            if val_loss < best["val_loss"]:
                best = {"val_loss": val_loss, "val_acc": val_acc, "train_acc": train_acc, "epoch": epoch}
                torch.save({"model_state": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": epoch}, out_dir / "best.pt")
                stale = 0
            else:
                stale += 1
                if stale >= tcfg["patience"]:
                    logger.info("Early stopping: no val loss improvement for %d epochs", stale)
                    break

    val_macro_f1, val_macro_f1_without, val_acc_per_source = None, None, None
    if limit_batches is None:  # smoke runs skip the extra full pass over val
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device)["model_state"])
        y_true, y_pred, _ = predict(model, loaders["val"], device)
        data_cfg = cfg["data"]
        val_csv = ROOT / data_cfg["data_dir"] / data_cfg["splits_subdir"] / "val.csv"
        sources = load_crops(val_csv, data_cfg["sources"])["source"].tolist()  # same order as the loader
        val_metrics = compute_metrics(y_true, y_pred, sources)
        val_macro_f1, val_acc_per_source = val_metrics["macro_f1"], val_metrics["accuracy_per_source"]
        val_macro_f1_without = macro_f1_without(val_metrics["per_class"], UNRELIABLE_CLASS)

    metrics = {
        "run_name": run_name,
        "seed": seed,
        "classes": CLASSES,
        "train_size": len(loaders["train"].dataset),
        "val_size": len(loaders["val"].dataset),
        "epochs_run": epochs_run,
        "best_epoch": best["epoch"],
        "best_val_loss": best["val_loss"],
        "best_val_acc": best["val_acc"],
        "best_train_acc": best["train_acc"],
        "train_val_gap": best["train_acc"] - best["val_acc"],
        "val_macro_f1": val_macro_f1,
        f"val_macro_f1_without_{UNRELIABLE_CLASS}": val_macro_f1_without,
        "val_accuracy_per_source": val_acc_per_source,
        "majority_baseline_val_acc": baseline,
        "beats_majority_baseline": best["val_acc"] > baseline,
        "stopped_early": epochs_run < epochs,
        "limit_batches": limit_batches,
        "seconds": round(time.time() - start, 1),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Best val acc %.4f vs majority baseline %.4f", best["val_acc"], baseline)
    return metrics


def main() -> None:
    """Parse command-line arguments and run training."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml", type=Path)
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--limit-batches", type=int, help="batches per epoch, for smoke runs")
    parser.add_argument("--run-name", help="override train.run_name (use for smoke runs)")
    parser.add_argument("--seed", type=int, help="override data.seed (loaders and training)")
    parser.add_argument("--freeze-backbone", action="store_true", help="train only the final layer")
    parser.add_argument("--backbone-lr-factor", type=float, help="backbone lr = train.lr * this factor")
    parser.add_argument("--device", help="override train.device, e.g. cpu, mps or cuda")
    parser.add_argument("--imbalance", choices=IMBALANCE_OPTIONS, help="override train.imbalance")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    apply_overrides(cfg, args.seed, args.freeze_backbone, args.backbone_lr_factor, args.device, args.imbalance)
    train(cfg, args.epochs, args.limit_batches, args.run_name)


if __name__ == "__main__":
    main()
