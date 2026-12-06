"""Predict and explain a folder of our own photos (issue #16, step 3).

Usage, from the repo root:
    python scripts/predict_folder.py --ckpt outputs/baseline_resnet18/best.pt --folder ~/Pictures/kitchen
Reads every .jpg/.jpeg/.png directly in --folder. The photos are only read,
never copied or changed; the CSV stores file names only, not full paths.
Writes predictions.csv and grid.png to outputs/predict_folder/.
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src` imports when run as a plain script

from src.data import build_transforms  # noqa: E402
from src.explain.gradcam import denormalise, gradcam, overlay  # noqa: E402
from src.labels import CLASSES  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import pick_device  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def list_photos(folder: Path) -> list[Path]:
    """List the photos directly inside a folder, sorted by name.

    Args:
        folder: Folder to read (not searched recursively).

    Returns:
        Paths of files with a .jpg, .jpeg or .png suffix (any case).
    """
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def top_k(probs: torch.Tensor, k: int) -> list[tuple[str, float]]:
    """Return the k most likely classes for one image.

    Args:
        probs: Softmax probabilities, shape (num_classes,).
        k: Number of classes to return.

    Returns:
        (class name, probability) pairs, most likely first.
    """
    values, indices = probs.topk(k)
    return [(CLASSES[int(i)], float(v)) for v, i in zip(values, indices)]


def main(argv: list[str] | None = None) -> None:
    """Load a checkpoint, predict every photo in a folder and save a CSV and a Grad-CAM grid.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True, help="Folder of photos (outside the repo)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "predict_folder")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    loader_cfg, gc_cfg, k = cfg["loader"], cfg["gradcam"], cfg["predict_folder"]["top_k"]

    seed = cfg["data"]["seed"]  # AGENTS.md rule 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Seed: {seed}")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    if ckpt["classes"] != CLASSES:
        raise ValueError(f"Checkpoint classes {ckpt['classes']} differ from configs/categories.yaml {CLASSES}")
    model = build_model(ckpt["config"]["train"]["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded {args.ckpt} (epoch {ckpt['epoch']})")
    device = pick_device(cfg["train"]["device"])
    model.to(device).eval()

    photos = list_photos(args.folder)
    skipped = sorted(p.name for p in args.folder.iterdir() if p.is_file() and p not in photos)
    if skipped:
        print(f"Skipped (not .jpg/.jpeg/.png): {', '.join(skipped)}")
    if not photos:
        raise ValueError(f"No .jpg/.jpeg/.png photos in {args.folder}")

    transform = build_transforms(loader_cfg, train=False)
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(photos), 2, figsize=(6, 3.2 * len(photos)), squeeze=False)
    rows = []
    for photo, (ax_img, ax_cam) in zip(photos, axes):
        with Image.open(photo) as raw:
            image = transform(ImageOps.exif_transpose(raw).convert("RGB"))
        with torch.no_grad():
            probs = model(image.unsqueeze(0).to(device)).softmax(dim=1)[0].cpu()
        ranked = top_k(probs, k)
        pred, conf = ranked[0]
        row = {"file": photo.name, "pred": pred, "confidence": conf}
        for rank, (name, prob) in enumerate(ranked[1:], start=2):
            row[f"top{rank}"], row[f"top{rank}_conf"] = name, prob
        rows.append(row)
        print(f"{photo.name}: " + ", ".join(f"{n} {p:.2f}" for n, p in ranked))

        heatmap = gradcam(model, image.to(device), target_class=CLASSES.index(pred), layer=gc_cfg["target_layer"])
        ax_img.imshow(denormalise(image, loader_cfg["mean"], loader_cfg["std"]))
        ax_img.set_title(photo.name, fontsize=8)
        ax_cam.imshow(overlay(image, heatmap, loader_cfg["mean"], loader_cfg["std"], gc_cfg["alpha"], gc_cfg["colormap"]))
        others = " · ".join(f"{r}: {n} {p:.2f}" for r, (n, p) in enumerate(ranked[1:], start=2))
        ax_cam.set_title(f"pred {pred} ({conf:.2f})\n{others}", fontsize=8)
        ax_img.axis("off")
        ax_cam.axis("off")

    pd.DataFrame(rows).to_csv(args.output / "predictions.csv", index=False)
    fig.tight_layout()
    fig.savefig(args.output / "grid.png")
    plt.close(fig)
    print(f"Saved {len(rows)} predictions to {args.output / 'predictions.csv'} and {args.output / 'grid.png'}")


if __name__ == "__main__":
    main()
