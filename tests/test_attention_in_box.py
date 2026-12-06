"""Tests for scripts/attention_in_box.py (issue #16, step 2). Fake photos and random weights only."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from scripts.attention_in_box import annotation_id, main, object_box_in_input, share_in_box, upright_size
from src.crops import pad_and_clip_box
from src.data import build_transforms
from src.explain.gradcam import denormalise
from src.labels import CLASSES
from src.model import build_model
from src.split import COLUMNS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
LOADER = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["loader"]
PADDING = 0.10


def _photo_with_box(img_w, img_h, bbox):
    """Black photo with the (photo-clipped) COCO box painted white."""
    pixels = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    x, y, w, h = bbox
    pixels[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 255
    return Image.fromarray(pixels)


def _pixel_centre_mask(box, size):
    """Boolean (size, size) mask of pixel centres inside ``box`` = (x0, y0, x1, y1)."""
    centres = np.arange(size) + 0.5
    x0, y0, x1, y1 = box
    return ((centres >= y0) & (centres < y1))[:, None] & ((centres >= x0) & (centres < x1))[None, :]


def test_annotation_id():
    assert annotation_id("crops/taco_official/batch_10_000022_423.jpg") == 423
    assert annotation_id("batch_1_my_photo_7.jpg") == 7


@pytest.mark.parametrize("bbox", [
    [100, 50, 80, 60],    # middle of the photo
    [-10, -5, 60, 40],    # past the left and top edges: uneven padding, box clipped
    [100, 20, 30, 150],   # tall crop: pad-to-square adds columns
    [20, 80, 250, 30],    # wide crop: pad-to-square adds rows
])
def test_object_box_matches_real_crop_and_transforms(bbox):
    img_w, img_h, size = 300, 200, LOADER["image_size"]
    photo = _photo_with_box(img_w, img_h, bbox)
    crop = photo.crop(pad_and_clip_box(bbox, PADDING, img_w, img_h))  # as crop_coco does
    box, crop_size = object_box_in_input(bbox, PADDING, img_w, img_h, size)
    assert crop_size == crop.size

    pixels = denormalise(build_transforms(LOADER, train=False)(crop), LOADER["mean"], LOADER["std"])
    white = (pixels > 0.9).all(axis=2)
    margin = 3  # resize blurs the edges
    inner = (box[0] + margin, box[1] + margin, box[2] - margin, box[3] - margin)
    outer = (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)
    assert white[_pixel_centre_mask(inner, size)].all()
    assert not white[~_pixel_centre_mask(outer, size)].any()
    assert all(0 <= v <= size for v in box)


def test_upright_size_swaps_for_rotated_exif(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    Image.new("RGB", (40, 20)).save(tmp_path / "rotated.jpg", exif=exif)
    Image.new("RGB", (40, 20)).save(tmp_path / "plain.jpg")
    assert upright_size(tmp_path / "rotated.jpg") == (20, 40)
    assert upright_size(tmp_path / "plain.jpg") == (40, 20)


def test_share_in_box():
    heatmap = torch.zeros(10, 10)
    heatmap[2:4, 3:6] = 1.0
    assert share_in_box(heatmap, (3, 2, 6, 4)) == 1.0
    assert share_in_box(heatmap, (6, 0, 10, 10)) == 0.0
    assert share_in_box(heatmap, (3, 2, 4.5, 4)) == pytest.approx(1 / 3)  # pixel centres 3.5 and 4.5
    assert math.isnan(share_in_box(torch.zeros(10, 10), (0, 0, 10, 10)))


@pytest.fixture
def fake_run(tmp_path):
    """Fake data dir (TACO photo, annotations, crops, val CSV), config and random-weight checkpoint."""
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["data"]["data_dir"] = str(tmp_path)
    cfg["loader"].update(batch_size=2, num_workers=0)
    cfg["train"]["device"] = "cpu"
    taco_dir = tmp_path / cfg["data"]["taco_dir"]
    (taco_dir / "batch_1").mkdir(parents=True)
    bboxes = {7: [40, 30, 100, 60], 8: [-5, 120, 60, 70]}
    _photo_with_box(300, 200, bboxes[7]).save(taco_dir / "batch_1/000001.jpg")
    coco = {"images": [{"id": 1, "file_name": "batch_1/000001.jpg", "width": 300, "height": 200}],
            "annotations": [{"id": k, "image_id": 1, "bbox": b, "category_id": 0} for k, b in bboxes.items()],
            "categories": [{"id": 0, "name": "Drink can"}]}
    (tmp_path / cfg["data"]["taco_official"]).write_text(json.dumps(coco), encoding="utf-8")

    crops = tmp_path / "crops/taco_official"
    crops.mkdir(parents=True)
    rows = []
    with Image.open(taco_dir / "batch_1/000001.jpg") as photo:
        for ann_id, label in ((7, "metal"), (8, "plast"), (99, "glas")):  # 99: not in annotations.json
            box = pad_and_clip_box(bboxes.get(ann_id, [0, 0, 50, 50]), PADDING, 300, 200)
            path = f"crops/taco_official/batch_1_000001_{ann_id}.jpg"
            photo.crop(box).save(tmp_path / path)
            rows.append((path, label, "batch_1/000001.jpg", "taco_official"))
    Image.new("RGB", (64, 48), (90, 60, 20)).save(tmp_path / "crops/bin.jpg")
    rows.append(("crops/bin.jpg", "madaffald", "tuwien/organic/bin.jpg", "tuwien"))
    (tmp_path / "splits").mkdir()
    pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp_path / "splits/val.csv", index=False)

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.manual_seed(0)
    model = build_model("resnet18", len(CLASSES), pretrained=False)
    ckpt = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": 0}, ckpt)
    return ["--ckpt", str(ckpt), "--config", str(config), "--output", str(tmp_path / "out")], tmp_path


def test_main_writes_csv_for_taco_crops_only(fake_run, capsys):
    args, tmp_path = fake_run
    main(args)
    df = pd.read_csv(tmp_path / "out/val.csv")
    assert list(df["ann_id"]) == [7, 8]  # TU Wien row and unknown annotation 99 left out
    assert {"path", "label", "pred", "confidence", "correct", "share_in_box", "box_area_share"} <= set(df.columns)
    assert df["share_in_box"].between(0, 1).all()
    assert df["box_area_share"].between(0, 1).all()
    out = capsys.readouterr().out
    assert "Seed: 42" in out and "1 skipped" in out and "Median share" in out
