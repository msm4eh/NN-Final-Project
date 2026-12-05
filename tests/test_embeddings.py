"""Tests for src/explain/embeddings.py and scripts/plot_embeddings.py (issue #15).

Random weights and fake images only: no download, no real data.
"""
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts.plot_embeddings import main
from src.data import get_dataloaders
from src.explain.embeddings import extract_embeddings, load_model, project
from src.labels import CLASSES
from src.model import build_model
from tests.test_data import cfg  # noqa: F401  (fixture: fake images and split CSVs in tmp_path)

SMALL = {"seed": 0, "perplexity": 3, "n_neighbors": 5, "min_dist": 0.1}  # the fake val split has 14 images


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model("resnet18", len(CLASSES), pretrained=False)


def test_features_shape_and_order(cfg, model):  # noqa: F811
    loader = get_dataloaders(cfg)["val"]
    features, labels = extract_embeddings(model, loader)
    assert features.shape == (len(loader.dataset), 512)
    assert labels.tolist() == loader.dataset.targets


def test_model_fc_unchanged(cfg, model):  # noqa: F811
    fc_before = model.fc.weight.clone()
    extract_embeddings(model, get_dataloaders(cfg)["val"])
    assert isinstance(model.fc, torch.nn.Linear)
    assert torch.equal(model.fc.weight, fc_before)


def test_shuffled_loader_raises(cfg, model):  # noqa: F811
    with pytest.raises(ValueError, match="shuffle"):
        extract_embeddings(model, get_dataloaders(cfg)["train"])


def test_load_model_rejects_other_classes(tmp_path, model):
    ckpt = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "config": {"train": {"model": "resnet18"}},
                "classes": CLASSES[::-1]}, ckpt)
    with pytest.raises(ValueError, match="classes"):
        load_model(ckpt)


def test_load_model_without_checkpoint():
    assert isinstance(load_model(None, pretrained=False).fc, torch.nn.Linear)


@pytest.mark.parametrize("method", ["pca", "tsne", "umap"])
def test_project_is_2d_and_seeded(method):
    features = np.random.default_rng(0).normal(size=(20, 512)).astype(np.float32)
    points, title = project(features, method, SMALL)
    assert points.shape == (20, 2)
    np.testing.assert_allclose(project(features, method, SMALL)[0], points, rtol=1e-4, atol=1e-4)
    assert title


def test_pca_title_shows_explained_variance():
    features = np.random.default_rng(0).normal(size=(20, 8))
    assert "PC1" in project(features, "pca", SMALL)[1] and "%" in project(features, "pca", SMALL)[1]


def test_main_writes_npz_and_plots(cfg, model, tmp_path):  # noqa: F811
    cfg["train"]["device"] = "cpu"
    cfg["embeddings"] = SMALL
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    ckpt = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": 0}, ckpt)
    output = tmp_path / "embeddings"

    main(["--ckpt", str(ckpt), "--config", str(config), "--output", str(output)])

    saved = np.load(output / "embeddings_val.npz")
    val = pd.read_csv(tmp_path / "splits" / "val.csv", dtype=str).sort_values("path", ignore_index=True)
    assert saved["features"].shape == (len(val), 512)
    assert saved["image_id"].tolist() == val["image_id"].tolist()
    assert saved["source"].tolist() == val["source"].tolist()
    assert [CLASSES[i] for i in saved["labels"]] == val["label"].tolist()
    assert saved["predictions"].shape == (len(val),)
    expected = {f"{m}_{kind}.png" for m in ("pca", "tsne", "umap") for kind in ("class", "source", "errors")}
    assert {p.name for p in output.glob("*.png")} == expected
