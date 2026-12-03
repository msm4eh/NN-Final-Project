"""Train the baseline ResNet-18 classifier (issue #10).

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

from src.data import get_dataloaders
from src.labels import CLASSES
from src.model import build_model

ROOT = Path(__file__).resolve().parents[1]
LOG_COLUMNS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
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
    model = build_model(tcfg["model"], len(CLASSES), tcfg["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    baseline = majority_baseline(loaders["train"].dataset.targets, loaders["val"].dataset.targets)
    logger.info("Seed %d, device %s, majority baseline val acc %.4f", seed, device, baseline)

    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "run": {"seed": seed, "epochs": epochs, "limit_batches": limit_batches}}, f)

    best = {"val_loss": float("inf"), "val_acc": 0.0, "epoch": 0}
    stale, epochs_run = 0, 0
    start = time.time()
    with open(out_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_COLUMNS)
        for epoch in range(1, epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, limit_batches)
            val_loss, val_acc = run_epoch(model, loaders["val"], criterion, device, None, limit_batches)
            scheduler.step()
            epochs_run = epoch
            writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}", f"{lr:.8f}"])
            f.flush()
            logger.info("epoch %d: train %.4f/%.4f val %.4f/%.4f", epoch, train_loss, train_acc, val_loss, val_acc)
            if val_loss < best["val_loss"]:
                best = {"val_loss": val_loss, "val_acc": val_acc, "epoch": epoch}
                torch.save({"model_state": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": epoch}, out_dir / "best.pt")
                stale = 0
            else:
                stale += 1
                if stale >= tcfg["patience"]:
                    logger.info("Early stopping: no val loss improvement for %d epochs", stale)
                    break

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
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train(cfg, args.epochs, args.limit_batches, args.run_name)


if __name__ == "__main__":
    main()
