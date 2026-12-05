"""Tests for scripts/predict_folder.py (issue #16, step 3).

Random weights and fake photos only: no download, no real data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from scripts.predict_folder import main
from src.labels import CLASSES
from src.model import build_model

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PHOTOS = {"a_landscape.jpg": (80, 50), "b_portrait.JPEG": (40, 90), "c_square.png": (64, 64)}


@pytest.fixture
def setup(tmp_path):
    """Fake photo folder, a random-weights checkpoint and a CPU config."""
    folder = tmp_path / "photos"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name, (width, height) in PHOTOS.items():
        Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8)).save(folder / name)
    (folder / "notes.txt").write_text("not a photo", encoding="utf-8")

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["train"]["device"] = "cpu"  # same result on every machine
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.manual_seed(0)
    model = build_model("resnet18", len(CLASSES), pretrained=False)  # random weights, no download
    ckpt = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": 0}, ckpt)
    output = tmp_path / "out"
    args = ["--ckpt", str(ckpt), "--folder", str(folder), "--config", str(config), "--output", str(output)]
    return args, folder, output


def test_writes_csv_and_grid(setup):
    args, folder, output = setup
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    main(args)

    df = pd.read_csv(output / "predictions.csv")
    assert list(df.columns) == ["file", "pred", "confidence", "top2", "top2_conf", "top3", "top3_conf"]
    assert sorted(df["file"]) == sorted(PHOTOS)
    for column in ("pred", "top2", "top3"):
        assert df[column].isin(CLASSES).all()
    assert (df[["pred", "top2", "top3"]].nunique(axis=1) == 3).all()
    confs = df[["confidence", "top2_conf", "top3_conf"]].to_numpy()
    assert ((confs >= 0) & (confs <= 1)).all()
    assert (np.diff(confs, axis=1) <= 0).all()
    with Image.open(output / "grid.png") as grid:
        assert grid.format == "PNG"
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before  # photos untouched


def test_empty_folder_raises(setup, tmp_path):
    args, _, _ = setup
    empty = tmp_path / "empty"
    empty.mkdir()
    args[args.index("--folder") + 1] = str(empty)
    with pytest.raises(ValueError, match="No .jpg"):
        main(args)
