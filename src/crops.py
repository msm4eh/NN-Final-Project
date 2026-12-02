"""Cut annotated TACO objects into one-object crops and list TU Wien photos (issue #23).

All ``path`` values in the returned rows are relative to the data dir.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from src.labels import map_source_label
from src.split import COLUMNS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_coco(path: Path) -> dict:
    """Read a COCO annotation file.

    Args: ``path`` to the JSON file.
    Returns: The parsed dict with ``images``, ``annotations`` and ``categories``.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pad_and_clip_box(
    bbox: list[float], padding: float, img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    """Pad a COCO box by ``padding`` of its size on each side and clip it to the image.

    Args:
        bbox: COCO box ``[x, y, w, h]`` in pixels.
        padding: Fraction of the box width (left/right) and height (top/bottom) to add.
        img_w, img_h: Size of the upright photo.

    Returns:
        ``(left, top, right, bottom)`` for ``Image.crop``; empty if the box lies outside.
    """
    x, y, w, h = bbox
    left = max(0, math.floor(x - padding * w))
    top = max(0, math.floor(y - padding * h))
    right = min(img_w, math.ceil(x + w + padding * w))
    bottom = min(img_h, math.ceil(y + h + padding * h))
    return left, top, max(left, right), max(top, bottom)


def inside_fraction(bbox: list[float], img_w: int, img_h: int) -> float:
    """Fraction of a COCO box's area that lies inside the image.

    Args: ``bbox`` as ``[x, y, w, h]``; ``img_w``, ``img_h`` the upright photo size.
    Returns: A value from 0 to 1 (0 for a box with no area).
    """
    x, y, w, h = bbox
    iw = max(0.0, min(x + w, img_w) - max(x, 0))
    ih = max(0.0, min(y + h, img_h) - max(y, 0))
    return iw * ih / (w * h) if w * h > 0 else 0.0


def find_image(taco_dir: Path, file_name: str) -> Path | None:
    """Locate a photo, also trying the other case of its extension (``.jpg``/``.JPG``).

    Args: ``taco_dir`` that ``file_name`` (from the COCO JSON) is relative to.
    Returns: The existing path, or None if the photo is missing.
    """
    path = taco_dir / file_name
    if path.is_file():
        return path
    alt = path.with_suffix(path.suffix.swapcase())
    return alt if alt.is_file() else None


def crop_coco(
    coco: dict, taco_dir: Path, data_dir: Path, crops_dir: Path, source: str,
    *, min_side: int, padding: float, min_inside: float,
) -> tuple[list[dict], Counter, int]:
    """Save one upright, padded crop per kept object of a COCO file.

    Args:
        coco: Parsed COCO dict (see ``load_coco``).
        taco_dir: Folder that the images' ``file_name`` is relative to.
        data_dir: Folder that output paths are relative to.
        crops_dir: Crops folder relative to ``data_dir``; crops go to ``crops_dir/source/``.
        source: ``taco_official`` or ``taco_unofficial``.
        min_side: Skip boxes whose width or height (before padding) is below this.
        padding: Passed to ``pad_and_clip_box``.
        min_inside: Boxes with less than this fraction inside the photo are counted as ``outside``.

    Returns:
        ``(rows, counts, missing_photos)``. ``rows`` are crops.csv rows; ``counts`` is keyed by
        ``(class, status)`` with status ``kept``, ``too_small``, ``missing``, ``outside`` or
        ``dropped`` (class ``(dropped)``).
    """
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)
    rows, counts, missing = [], Counter(), 0
    for img in sorted(coco["images"], key=lambda i: i["id"]):
        todo = []
        for ann in by_image.get(img["id"], []):
            label = map_source_label("taco", names[ann["category_id"]])
            if label is None:
                counts[("(dropped)", "dropped")] += 1
            elif min(ann["bbox"][2:]) < min_side:
                counts[(label, "too_small")] += 1
            else:
                todo.append((ann, label))
        path = find_image(taco_dir, img["file_name"])
        if path is None:
            missing += 1
            counts.update((label, "missing") for _, label in todo)
            continue
        if not todo:
            continue
        with Image.open(path) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
        stem = img["file_name"].rsplit(".", 1)[0].replace("/", "_")
        for ann, label in todo:
            if inside_fraction(ann["bbox"], photo.width, photo.height) < min_inside:
                counts[(label, "outside")] += 1
            box = pad_and_clip_box(ann["bbox"], padding, photo.width, photo.height)
            if box[2] == box[0] or box[3] == box[1]:
                continue  # nothing of the box is inside the photo
            rel = crops_dir / source / f"{stem}_{ann['id']}.jpg"
            (data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            photo.crop(box).save(data_dir / rel)
            rows.append({"path": rel.as_posix(), "label": label,
                         "image_id": img["file_name"], "source": source})
            counts[(label, "kept")] += 1
    return rows, counts, missing


def list_tuwien(tuwien_dir: Path, data_dir: Path) -> list[dict]:
    """List the TU Wien organic photos as crops.csv rows, without copying them.

    Args: ``tuwien_dir`` with the photos; ``data_dir`` that paths are relative to.
    Returns: One row per photo with image_id ``tuwien/organic/<file>`` and source ``tuwien``.
    """
    label = map_source_label("tuwien_organic", "organic")
    return [
        {"path": p.relative_to(data_dir).as_posix(), "label": label,
         "image_id": f"tuwien/organic/{p.name}", "source": "tuwien"}
        for p in sorted(tuwien_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES
    ]


def shared_image_ids(official: dict, unofficial: dict) -> set[str]:
    """Photos (``file_name``) that appear in both COCO files.

    Args: Two parsed COCO dicts.
    Returns: The set of shared ``file_name`` values.
    """
    return {i["file_name"] for i in official["images"]} & {i["file_name"] for i in unofficial["images"]}


def write_crops_csv(rows: list[dict], csv_path: Path) -> None:
    """Write crops.csv sorted by path, so reruns give an identical file.

    Args: ``rows`` with keys ``path,label,image_id,source``; ``csv_path`` to write.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["path"]))
