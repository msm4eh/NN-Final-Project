"""Save a grid of augmented training images with their class names (issue #33).

Usage, from the repo root: python scripts/show_batch.py
"""
from __future__ import annotations

import argparse
import logging
import math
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
from src.labels import idx_to_class  # noqa: E402


def save_grid(images: torch.Tensor, labels: torch.Tensor, mean: list[float], std: list[float], output: Path) -> None:
    """Undo the normalisation and save the images as a titled grid.

    Args:
        images: Normalised batch of shape (B, 3, H, W).
        labels: Class index of each image.
        mean: Channel means used to normalise.
        std: Channel standard deviations used to normalise.
        output: PNG path (its folder is created if missing).
    """
    pixels = images * torch.tensor(std).view(3, 1, 1) + torch.tensor(mean).view(3, 1, 1)
    cols = math.ceil(math.sqrt(len(images)))
    rows = math.ceil(len(images) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.7 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, label in zip(axes.flat, pixels, labels):
        ax.imshow(image.clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(idx_to_class[int(label)])
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Load one training batch and save it as an image grid.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--data-dir", type=Path, default=None, help="Overrides data.data_dir in the config")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "sample_batch.png")
    parser.add_argument("--num-images", type=int, default=16, help="At most one batch is shown")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = str(args.data_dir.resolve())

    seed = cfg["data"]["seed"]  # AGENTS.md rule 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Seed: {seed}")

    images, labels = next(iter(get_dataloaders(cfg)["train"]))
    n = args.num_images
    save_grid(images[:n], labels[:n], cfg["loader"]["mean"], cfg["loader"]["std"], args.output)
    print(f"Saved {min(n, len(images))} images to {args.output}")


if __name__ == "__main__":
    main()
