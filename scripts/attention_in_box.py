"""Share of the Grad-CAM heatmap inside the object's box, for TACO crops in val (issue #16, step 2).

Usage, from the repo root:
    python scripts/attention_in_box.py --ckpt outputs/baseline_resnet18/best.pt
Only the val split is read; there is no option for test (AGENTS.md rule 6).
How the share is defined: docs/decisions.md D-23.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src` imports when run as a plain script

from src.crops import find_image, load_coco, pad_and_clip_box  # noqa: E402
from src.data import TrashDataset, build_transforms  # noqa: E402
from src.evaluate import predict  # noqa: E402
from src.explain.gradcam import gradcam  # noqa: E402
from src.labels import CLASSES  # noqa: E402
from src.model import build_model  # noqa: E402
from src.split import load_crops  # noqa: E402
from src.train import pick_device  # noqa: E402

Box = tuple[float, float, float, float]  # (x0, y0, x1, y1) in pixels, x1/y1 exclusive
EXIF_ORIENTATION = 0x0112


def annotation_id(crop_path: str) -> int:
    """Read the COCO annotation id from a crop file name such as ``batch_10_000022_423.jpg``.

    Args: ``crop_path`` path or file name of the crop (``<photo stem>_<annotation id>.jpg``).
    Returns: The annotation id.
    """
    return int(Path(crop_path).stem.rsplit("_", 1)[1])


def upright_size(photo_path: Path) -> tuple[int, int]:
    """Size of a photo after ``ImageOps.exif_transpose``, read from the file header only.

    Args: ``photo_path`` to the original photo.
    Returns: ``(width, height)``, swapped when the EXIF orientation rotates by 90 degrees (5 to 8).
    """
    with Image.open(photo_path) as image:
        width, height = image.size
        rotated = image.getexif().get(EXIF_ORIENTATION) in (5, 6, 7, 8)
    return (height, width) if rotated else (width, height)


def object_box_in_input(
    bbox: list[float], padding: float, img_w: int, img_h: int, size: int
) -> tuple[Box, tuple[int, int]]:
    """Map a COCO box to the network input: crop window, then pad-to-square, then resize.

    Mirrors ``crop_coco`` (``src/crops.py``) and the val transforms (``src/data.py``). The box
    is clipped to the crop window, because boxes can extend past the photo edge (D-20).

    Args:
        bbox: COCO box ``[x, y, w, h]`` in upright photo pixels.
        padding: The ``crop_padding`` used when the crops were made.
        img_w, img_h: Upright photo size.
        size: Side of the square network input (``loader.image_size``).

    Returns:
        ``(box, crop_size)``: the object box in input pixels, and the ``(width, height)`` the
        crop file must have, for a sanity check.
    """
    left, top, right, bottom = pad_and_clip_box(bbox, padding, img_w, img_h)
    crop_w, crop_h = right - left, bottom - top
    x, y, w, h = bbox
    x0, y0 = max(x - left, 0), max(y - top, 0)
    x1, y1 = min(x + w - left, crop_w), min(y + h - top, crop_h)
    side = max(crop_w, crop_h)
    off_x, off_y = (side - crop_w) // 2, (side - crop_h) // 2
    scale = size / side
    box = ((x0 + off_x) * scale, (y0 + off_y) * scale, (x1 + off_x) * scale, (y1 + off_y) * scale)
    return box, (crop_w, crop_h)


def box_mask(box: Box, height: int, width: int) -> torch.Tensor:
    """Boolean mask of the pixels whose centre lies inside a box.

    Args: ``box`` as ``(x0, y0, x1, y1)``; ``height``, ``width`` of the mask.
    Returns: Tensor of shape (height, width), True inside the box.
    """
    x0, y0, x1, y1 = box
    xs = torch.arange(width) + 0.5
    ys = torch.arange(height) + 0.5
    return ((ys >= y0) & (ys < y1))[:, None] & ((xs >= x0) & (xs < x1))[None, :]


def share_in_box(heatmap: torch.Tensor, box: Box) -> float:
    """Share of the heatmap's total mass on pixels whose centre lies inside the box.

    Args: ``heatmap`` of shape (H, W), non-negative; ``box`` as ``(x0, y0, x1, y1)``.
    Returns: A value from 0 to 1, or NaN if the heatmap is all zeros.
    """
    heatmap = heatmap.detach().cpu()
    total = float(heatmap.sum())
    if total <= 0:
        return math.nan
    return float(heatmap[box_mask(box, *heatmap.shape)].sum()) / total


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Median share in box and median box area per class, for correct vs. wrong predictions.

    Args: ``df`` with columns ``label``, ``correct``, ``share_in_box``, ``box_area_share``.
    Returns: One row per (label, result) with ``n``, ``median_share`` and ``median_box_area``.
    """
    result = df["correct"].map({True: "correct", False: "wrong"}).rename("result")
    return df.groupby(["label", result]).agg(
        n=("share_in_box", "size"),
        median_share=("share_in_box", "median"),
        median_box_area=("box_area_share", "median"),
    )


def main(argv: list[str] | None = None) -> None:
    """Predict on val, compute Grad-CAM per TACO crop, and save and summarise the share in box.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "attention_in_box")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg, loader_cfg = cfg["data"], cfg["loader"]
    seed = data_cfg["seed"]  # AGENTS.md rule 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Seed: {seed}")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    if ckpt["classes"] != CLASSES:
        raise ValueError(f"Checkpoint classes {ckpt['classes']} differ from configs/categories.yaml {CLASSES}")
    model = build_model(ckpt["config"]["train"]["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    device = pick_device(cfg["train"]["device"])
    model.to(device).eval()
    print(f"Loaded {args.ckpt} (epoch {ckpt['epoch']}), device {device}")

    data_dir = ROOT / data_cfg["data_dir"]
    csv_path = data_dir / data_cfg["splits_subdir"] / "val.csv"
    rows = load_crops(csv_path, data_cfg["sources"])  # same rows and order as TrashDataset
    dataset = TrashDataset(csv_path, data_dir, data_cfg["sources"], build_transforms(loader_cfg, train=False))
    loader = DataLoader(dataset, batch_size=loader_cfg["batch_size"], shuffle=False)
    _, y_pred, confidence = predict(model, loader, device)

    size, cocos, records, skipped = loader_cfg["image_size"], {}, [], 0
    for i, row in rows.iterrows():
        if not row["source"].startswith("taco_"):
            continue
        if row["source"] not in cocos:
            coco = load_coco(data_dir / data_cfg[row["source"]])
            cocos[row["source"]] = ({a["id"]: a for a in coco["annotations"]},
                                    {img["id"]: img["file_name"] for img in coco["images"]})
        anns, files = cocos[row["source"]]
        ann_id = annotation_id(row["path"])
        ann = anns.get(ann_id)
        photo = find_image(data_dir / data_cfg["taco_dir"], files[ann["image_id"]]) if ann else None
        if ann is None or photo is None or files[ann["image_id"]] != row["image_id"]:
            print(f"Skipped {row['path']}: annotation {ann_id} or its photo not found")
            skipped += 1
            continue
        box, crop_size = object_box_in_input(ann["bbox"], data_cfg["crop_padding"], *upright_size(photo), size)
        with Image.open(data_dir / row["path"]) as crop:
            actual_size = crop.size
        if actual_size != crop_size:
            print(f"Skipped {row['path']}: crop is {actual_size}, recomputed window is {crop_size}")
            skipped += 1
            continue
        heatmap = gradcam(model, dataset[i][0].to(device), target_class=y_pred[i],
                          layer=cfg["gradcam"]["target_layer"])
        records.append({
            "path": row["path"], "label": row["label"], "pred": CLASSES[y_pred[i]],
            "confidence": confidence[i], "correct": CLASSES[y_pred[i]] == row["label"], "ann_id": ann_id,
            "box_x0": box[0], "box_y0": box[1], "box_x1": box[2], "box_y1": box[3],
            "share_in_box": share_in_box(heatmap, box),
            "box_area_share": float(box_mask(box, size, size).float().mean()),
        })

    df = pd.DataFrame(records)
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / "val.csv", index=False)
    print(f"Saved {len(df)} TACO crops to {args.output / 'val.csv'} ({skipped} skipped)")
    if not df.empty:
        print("Median share of Grad-CAM inside the object box (median_box_area = uniform baseline):")
        print(summarise(df).round(3).to_string())


if __name__ == "__main__":
    main()
