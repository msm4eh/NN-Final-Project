"""Save Grad-CAM grids per class for correct and misclassified images (issue #14).

Usage, from the repo root:
    python scripts/run_gradcam.py --ckpt outputs/baseline_resnet18/best.pt --split val --n 4
The test split is only read with --split test (AGENTS.md rule 6).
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
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src` imports when run as a plain script

from src.data import TrashDataset, build_transforms  # noqa: E402
from src.explain.gradcam import denormalise, gradcam, overlay  # noqa: E402
from src.labels import CLASSES  # noqa: E402
from src.model import build_model  # noqa: E402  (added by #10)
from src.train import pick_device  # noqa: E402


def predict(model: torch.nn.Module, dataset: TrashDataset, batch_size: int, device: torch.device):
    """Run the model on every image of a dataset.

    Args:
        model: Classifier in eval mode.
        dataset: Dataset returning (image, class index).
        batch_size: Images per forward pass.
        device: Device the model is on.

    Returns:
        Arrays of true labels, predicted labels and predicted-class confidence.
    """
    preds, confs = [], []
    with torch.no_grad():  # predictions only; Grad-CAM itself runs with gradients
        for images, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            probs = model(images.to(device)).softmax(dim=1).cpu()
            conf, pred = probs.max(dim=1)
            preds.append(pred)
            confs.append(conf)
    return np.array(dataset.targets), torch.cat(preds).numpy(), torch.cat(confs).numpy()


def pick_examples(true: np.ndarray, pred: np.ndarray, cls: int, n: int, rng: np.random.Generator) -> list[int]:
    """Sample up to n correct and up to n misclassified images of one class.

    Args:
        true: True class index per image.
        pred: Predicted class index per image.
        cls: Class to pick from.
        n: Maximum number of correct and of misclassified images.
        rng: Seeded random generator.

    Returns:
        Dataset indices, correct ones first.
    """
    picked = []
    for mask in ((true == cls) & (pred == cls), (true == cls) & (pred != cls)):
        candidates = np.flatnonzero(mask)
        chosen = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
        picked += sorted(int(i) for i in chosen)
    return picked


def main(argv: list[str] | None = None) -> None:
    """Load a checkpoint, predict on one split and save one Grad-CAM grid per class.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n", type=int, default=None, help="Overrides gradcam.n in the config")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "gradcam")
    parser.add_argument("--random-init", action="store_true", help="Skip loading weights (randomisation check)")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg, loader_cfg, gc_cfg = cfg["data"], cfg["loader"], cfg["gradcam"]
    n = args.n if args.n is not None else gc_cfg["n"]

    seed = data_cfg["seed"]  # AGENTS.md rule 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Seed: {seed}")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    if ckpt["classes"] != CLASSES:
        raise ValueError(f"Checkpoint classes {ckpt['classes']} differ from configs/categories.yaml {CLASSES}")
    model = build_model(ckpt["config"]["train"]["model"], len(CLASSES), pretrained=False)
    output = args.output
    if args.random_init:
        output = output / "random_init"
        print("Random weights: checkpoint weights NOT loaded")
    else:
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded {args.ckpt} (epoch {ckpt['epoch']})")
    device = pick_device(cfg["train"]["device"])
    model.to(device).eval()

    data_dir = ROOT / data_cfg["data_dir"]
    dataset = TrashDataset(
        data_dir / data_cfg["splits_subdir"] / f"{args.split}.csv",
        data_dir,
        data_cfg["sources"],
        build_transforms(loader_cfg, train=False),
    )
    true, pred, conf = predict(model, dataset, loader_cfg["batch_size"], device)
    print(f"{args.split} accuracy: {(true == pred).mean():.3f} on {len(true)} images")

    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    for cls, name in enumerate(CLASSES):
        indices = pick_examples(true, pred, cls, n, rng)
        if not indices:
            print(f"{name}: no images in {args.split}, skipped")
            continue
        fig, axes = plt.subplots(len(indices), 2, figsize=(5, 2.7 * len(indices)), squeeze=False)
        for row, i in zip(axes, indices):
            image = dataset[i][0]
            heatmap = gradcam(model, image.to(device), target_class=int(pred[i]), layer=gc_cfg["target_layer"])
            row[0].imshow(denormalise(image, loader_cfg["mean"], loader_cfg["std"]))
            row[1].imshow(overlay(image, heatmap, loader_cfg["mean"], loader_cfg["std"], gc_cfg["alpha"], gc_cfg["colormap"]))
            row[1].set_title(f"true {name}\npred {CLASSES[pred[i]]} ({conf[i]:.2f})", fontsize=8,
                             color="green" if pred[i] == cls else "red")
            for ax in row:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / f"{name}.png")
        plt.close(fig)
        print(f"{name}: saved {len(indices)} rows to {output / f'{name}.png'}")


if __name__ == "__main__":
    main()
