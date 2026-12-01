"""Tests for TACO cropping (issue #23). Uses a fake COCO file and fake images, no real data."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

from scripts.make_crops import main
from src.crops import crop_coco, list_tuwien, pad_and_clip_box
from src.split import COLUMNS

SETTINGS = {"min_side": 32, "padding": 0.10, "min_inside": 0.5}
PLASTIC = "Clear plastic bottle"  # maps to a class in categories.yaml


def _coco(anns, file_name="batch_1/000001.jpg", w=200, h=100):
    cats = [{"id": 0, "name": PLASTIC}, {"id": 1, "name": "Unlabeled litter"}]
    return {"images": [{"id": 0, "file_name": file_name, "width": w, "height": h}],
            "annotations": [{"id": i, "image_id": 0, "category_id": c, "bbox": b} for i, (c, b) in enumerate(anns)],
            "categories": cats}


def _photo(path, w=200, h=100, orientation=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (w, h), "black")
    img.paste((255, 0, 0), (0, 0, w // 2, h))  # left half red in stored pixels
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    img.save(path, exif=exif)


def test_pad_and_clip_box_at_edge():
    assert pad_and_clip_box([50, 20, 100, 40], 0.10, 200, 100) == (40, 16, 160, 64)
    assert pad_and_clip_box([0, 0, 100, 50], 0.10, 200, 100) == (0, 0, 110, 55)
    assert pad_and_clip_box([150, 60, 50, 40], 0.10, 200, 100) == (145, 56, 200, 100)


def test_too_small_dropped_and_kept(tmp_path):
    _photo(tmp_path / "taco/batch_1/000001.jpg")
    coco = _coco([(0, [10, 10, 100, 50]), (0, [10, 10, 31, 80]), (1, [10, 10, 100, 50])])
    rows, counts, missing = crop_coco(coco, tmp_path / "taco", tmp_path, Path("crops"),
                                      "taco_official", **SETTINGS)
    label = rows[0]["label"]
    assert counts == {(label, "kept"): 1, (label, "too_small"): 1, ("(dropped)", "dropped"): 1}
    assert missing == 0
    assert rows[0]["image_id"] == "batch_1/000001.jpg"
    assert rows[0]["path"] == "crops/taco_official/batch_1_000001_0.jpg"


def test_missing_photo_is_counted(tmp_path):
    rows, counts, missing = crop_coco(_coco([(0, [10, 10, 100, 50])]), tmp_path, tmp_path,
                                      Path("crops"), "taco_official", **SETTINGS)
    assert rows == [] and missing == 1 and sum(c for (_, s), c in counts.items() if s == "missing") == 1


def test_exif_rotation(tmp_path):
    # Stored 200x100 with orientation 6 (rotate 90° clockwise): upright it is 100x200, red on top.
    _photo(tmp_path / "batch_1/000001.jpg", orientation=6)
    coco = _coco([(0, [0, 0, 100, 100]), (0, [60, 0, 140, 100])], w=100, h=200)
    rows, counts, _ = crop_coco(coco, tmp_path, tmp_path, Path("crops"), "taco_official", **SETTINGS)
    with Image.open(tmp_path / rows[0]["path"]) as crop:
        assert crop.size == (100, 110)  # clipped to the upright width of 100 px
        r, g, _ = crop.getpixel((50, 40))
        assert r > 200 and g < 50  # top of the upright photo is red
    # The second box fits the stored 200 px width but only 29% of it is inside the upright photo.
    assert counts[("plast", "outside")] == 1


def _setup_data(tmp_path, with_unofficial):
    _photo(tmp_path / "raw/taco/data/batch_1/000001.jpg")
    coco = _coco([(0, [10, 10, 100, 50])])
    (tmp_path / "raw/taco/data/annotations.json").write_text(json.dumps(coco))
    if with_unofficial:
        (tmp_path / "raw/taco/data/annotations_unofficial.json").write_text(json.dumps(coco))
    _photo(tmp_path / "raw/tuwien/images/organic/a.png")
    cfg = {"data": {"data_dir": str(tmp_path), "crops_csv": "crops/crops.csv",
                    "taco_dir": "raw/taco/data", "taco_official": "raw/taco/data/annotations.json",
                    "taco_unofficial": "raw/taco/data/annotations_unofficial.json",
                    "tuwien_dir": "raw/tuwien/images/organic",
                    "min_crop_side": 32, "crop_padding": 0.10, "min_box_inside": 0.5}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path / "cfg.yaml"


def test_missing_unofficial_warns_and_writes_csv(tmp_path, capsys):
    main(["--config", str(_setup_data(tmp_path, False)), "--data-dir", str(tmp_path)])
    assert "WARNING" in capsys.readouterr().out
    df = pd.read_csv(tmp_path / "crops/crops.csv")
    assert list(df.columns) == COLUMNS
    assert set(df["source"]) == {"taco_official", "tuwien"}
    tuwien = df[df["source"] == "tuwien"].iloc[0]
    assert tuwien["image_id"] == "tuwien/organic/a.png" and tuwien["label"] == "madaffald"
    assert tuwien["path"] == "raw/tuwien/images/organic/a.png"
    assert df["path"].is_monotonic_increasing


def test_list_tuwien_finds_png_and_jpg(tmp_path):
    organic = tmp_path / "raw/tuwien_organic/images/organic"
    for name in ["a.png", "b.jpg", "c.JPG", "d.jpeg"]:
        _photo(organic / name)
    (organic / "notes.txt").write_text("not a photo")
    rows = list_tuwien(organic, tmp_path)
    assert [r["image_id"] for r in rows] == [f"tuwien/organic/{n}" for n in ["a.png", "b.jpg", "c.JPG", "d.jpeg"]]
    assert rows[1]["path"] == "raw/tuwien_organic/images/organic/b.jpg"


@pytest.mark.parametrize("missing", ["raw/taco/data/annotations.json", "raw/tuwien/images/organic"])
def test_missing_required_input_stops(tmp_path, missing):
    cfg = _setup_data(tmp_path, False)
    target = tmp_path / missing
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    with pytest.raises(SystemExit, match="Download the data") as err:
        main(["--config", str(cfg), "--data-dir", str(tmp_path)])
    assert missing in str(err.value)


def test_unofficial_overlap_reported(tmp_path, capsys):
    main(["--config", str(_setup_data(tmp_path, True)), "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "image_ids in both TACO files: 1" in out
    df = pd.read_csv(tmp_path / "crops/crops.csv")
    assert set(df["source"]) == {"taco_official", "taco_unofficial", "tuwien"}
