"""Tests for the dataset and loaders (issue #9). Uses fake images, no real data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from src.data import PadToSquare, TrashDataset, get_dataloaders
from src.labels import CLASSES, class_to_idx
from src.split import COLUMNS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SIZES = [(60, 20), (20, 60), (40, 40), (33, 90)]


def _noise_image(size):
    """Random RGB image of the given (width, height)."""
    width, height = size
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


@pytest.fixture
def cfg(tmp_path):
    """Config pointing at a fake data dir with two images per class and split."""
    (tmp_path / "crops").mkdir()
    (tmp_path / "splits").mkdir()
    for split in ("train", "val", "test"):
        rows = []
        for i, label in enumerate(CLASSES * 2):
            path = f"crops/{split}_{i:02d}.png"
            _noise_image(SIZES[i % len(SIZES)]).save(tmp_path / path)
            rows.append((path, label, f"taco_official:{split}_{i}", "taco_official"))
        pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp_path / f"splits/{split}.csv", index=False)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["data"]["data_dir"] = str(tmp_path)
    config["loader"].update(batch_size=4, num_workers=0)
    return config


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_batch_shape_and_labels(cfg, split):
    images, labels = next(iter(get_dataloaders(cfg, include_test=True)[split]))
    assert images.shape == (4, 3, 224, 224)
    assert labels.dtype == torch.int64
    assert ((labels >= 0) & (labels < len(CLASSES))).all()


def test_labels_match_class_to_idx(cfg):
    labels = torch.cat([y for _, y in get_dataloaders(cfg)["val"]]).tolist()
    assert labels == [class_to_idx[label] for label in CLASSES * 2]


def test_unknown_label_raises(tmp_path):
    row = [["x.png", "banana", "p1", "taco_official"]]
    pd.DataFrame(row, columns=COLUMNS).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="banana"):
        TrashDataset(tmp_path / "bad.csv", tmp_path, ["taco_official"], lambda image: image)


@pytest.mark.parametrize("split", ["val", "test"])
def test_eval_output_is_deterministic(cfg, split):
    dataset = get_dataloaders(cfg, include_test=True)[split].dataset
    assert torch.equal(dataset[0][0], dataset[0][0])


def test_train_is_augmented(cfg):
    dataset = get_dataloaders(cfg)["train"].dataset
    assert not torch.equal(dataset[0][0], dataset[0][0])


def test_test_split_only_on_request(cfg):
    test_csv = Path(cfg["data"]["data_dir"]) / "splits" / "test.csv"
    assert set(get_dataloaders(cfg, include_test=True)) == {"train", "val", "test"}
    test_csv.unlink()  # must not even be opened by default
    assert set(get_dataloaders(cfg)) == {"train", "val"}


def test_only_train_shuffles_and_same_seed_same_order(cfg):
    def order(name):
        return list(get_dataloaders(cfg)[name].sampler)

    in_order = list(range(2 * len(CLASSES)))
    assert order("train") == order("train") != in_order
    assert order("val") == in_order


@pytest.mark.parametrize("size", SIZES)
def test_padding_is_square_and_does_not_stretch(size):
    image, fill = Image.new("RGB", size, (255, 0, 0)), (1, 2, 3)
    padded = PadToSquare(fill)(image)
    assert padded.size == (max(size), max(size))
    red = (np.asarray(padded) == (255, 0, 0)).all(axis=2)
    assert (red.any(axis=0).sum(), red.any(axis=1).sum()) == size  # object keeps its width and height
    assert (np.asarray(padded)[~red] == fill).all()
