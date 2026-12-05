"""Plot val-set embeddings with PCA, t-SNE and UMAP (issue #15).

Usage, from the repo root:
    python scripts/plot_embeddings.py --ckpt outputs/baseline_resnet18/best.pt
    python scripts/plot_embeddings.py --pretrained
Only the val split is used (AGENTS.md rule 6).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src` imports when run as a plain script

from src.data import get_dataloaders  # noqa: E402
from src.evaluate import predict  # noqa: E402
from src.explain.embeddings import METHODS, extract_embeddings, load_model, project  # noqa: E402
from src.labels import CLASSES  # noqa: E402
from src.split import load_crops  # noqa: E402
from src.train import pick_device  # noqa: E402


def scatter(points: np.ndarray, groups: np.ndarray, names: list[str], title: str, path: Path) -> None:
    """Save a 2D scatter plot with one colour per group.

    Args:
        points: Array ``(N, 2)``.
        groups: Group name of each point.
        names: Groups in legend order; groups without points are left out.
        title: Plot title.
        path: PNG file to write.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    colours = plt.get_cmap("tab10")
    for i, name in enumerate(names):
        mask = groups == name
        if mask.any():
            ax.scatter(*points[mask].T, s=8, alpha=0.7, color=colours(i % 10), label=f"{name} ({mask.sum()})")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=8, markerscale=2, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Extract val embeddings for one model, save them and plot their 2D projections.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--ckpt", type=Path, help="Trained checkpoint (best.pt)")
    which.add_argument("--pretrained", action="store_true", help="ImageNet-pretrained ResNet-18, no fine-tuning")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--output", type=Path, default=None,
                        help="Defaults to outputs/<run or imagenet_pretrained>/embeddings")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    emb_cfg, data_cfg = cfg["embeddings"], cfg["data"]

    seed = emb_cfg["seed"]  # AGENTS.md rule 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Seed: {seed}")

    model = load_model(args.ckpt, cfg["train"]["model"])
    run = args.ckpt.parent.name if args.ckpt else "imagenet_pretrained"
    print(f"Model: {args.ckpt or 'ImageNet-pretrained ' + cfg['train']['model']}")
    output = args.output or ROOT / cfg["train"]["output_dir"] / run / "embeddings"
    output.mkdir(parents=True, exist_ok=True)

    device = pick_device(cfg["train"]["device"])
    loader = get_dataloaders(cfg)["val"]
    features, labels = extract_embeddings(model, loader, device)
    y_true, y_pred, _ = predict(model, loader, device)
    val_csv = ROOT / data_cfg["data_dir"] / data_cfg["splits_subdir"] / "val.csv"  # as in get_dataloaders
    rows = load_crops(val_csv, data_cfg["sources"])  # sorted by path, like TrashDataset
    if list(labels) != y_true or [CLASSES[i] for i in labels] != list(rows["label"]):
        raise RuntimeError("Embeddings, predictions and val.csv rows are not in the same order")
    predictions = np.array(y_pred)
    np.savez(output / "embeddings_val.npz", features=features, labels=labels, predictions=predictions,
             image_id=rows["image_id"].to_numpy(str), source=rows["source"].to_numpy(str))
    print(f"Saved {len(features)} val embeddings to {output / 'embeddings_val.npz'}")

    class_names = np.array(CLASSES)[labels]
    sources = rows["source"].to_numpy(str)
    outcome = np.where(predictions == labels, "correct", "misclassified")
    model_name = f"{run}, val"
    for method in METHODS:
        points, title = project(features, method, emb_cfg)
        scatter(points, class_names, CLASSES, f"{title}\n{model_name}, by true class", output / f"{method}_class.png")
        scatter(points, sources, data_cfg["sources"], f"{title}\n{model_name}, by source", output / f"{method}_source.png")
        if args.ckpt:  # the ImageNet model's final layer is random, so its errors mean nothing
            scatter(points, outcome, ["correct", "misclassified"],
                    f"{title}\n{model_name}, accuracy {(outcome == 'correct').mean():.3f}", output / f"{method}_errors.png")
        print(f"{method}: plots saved to {output}")


if __name__ == "__main__":
    main()
