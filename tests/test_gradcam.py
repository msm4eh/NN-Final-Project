"""Tests for src/explain/gradcam.py and scripts/run_gradcam.py (issue #14).

Random weights and fake images only: no download, no real data.
"""
import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torchvision.models import resnet18

from scripts.run_gradcam import main
from src.explain.gradcam import gradcam, overlay
from src.labels import CLASSES
from src.model import build_model
from tests.test_data import cfg  # noqa: F401  (fixture: fake images and split CSVs in tmp_path)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@pytest.fixture
def model():
    torch.manual_seed(0)
    return resnet18(weights=None, num_classes=len(CLASSES))


@pytest.fixture
def image():
    torch.manual_seed(1)
    return torch.randn(3, 224, 224)


@pytest.mark.parametrize("target_class", [None, 2])
def test_heatmap_shape_and_range(model, image, target_class):
    heatmap = gradcam(model, image, target_class=target_class)
    assert heatmap.shape == (224, 224)
    assert torch.isfinite(heatmap).all()
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert heatmap.max() > 0
    assert not model.training


def test_hooks_removed(model, image):
    gradcam(model, image)
    assert not model.layer4._forward_hooks
    with pytest.raises(ValueError):
        gradcam(model, image, target_class=len(CLASSES))
    assert not model.layer4._forward_hooks


def test_works_under_no_grad_and_leaves_param_grads(model, image):
    with torch.no_grad():
        heatmap = gradcam(model, image)
    assert heatmap.max() > 0
    assert all(p.grad is None for p in model.parameters())


def test_reinitialising_layer4_changes_heatmap(model, image):
    """Randomisation check (Adebayo et al. 2018): the heatmap must depend on layer4's weights."""
    before = gradcam(model, image, target_class=0)
    torch.manual_seed(123)
    for module in model.layer4.modules():
        if isinstance(module, torch.nn.Conv2d):
            module.reset_parameters()
    after = gradcam(model, image, target_class=0)
    assert not torch.allclose(before, after, atol=1e-3)


def test_overlay_shape_range_and_denormalisation():
    mean_image = torch.zeros(3, 8, 8)  # normalised mean colour
    heatmap = torch.rand(8, 8)
    blended = overlay(mean_image, heatmap, MEAN, STD, alpha=0.4)
    assert blended.shape == (8, 8, 3)
    assert blended.min() >= 0 and blended.max() <= 1
    plain = overlay(mean_image, heatmap, MEAN, STD, alpha=0.0)
    np.testing.assert_allclose(plain, np.broadcast_to(MEAN, (8, 8, 3)), atol=1e-6)


@pytest.mark.parametrize("random_init", [False, True])
def test_main_saves_png_per_class(cfg, tmp_path, random_init):  # noqa: F811
    cfg["train"]["device"] = "cpu"  # same result on every machine
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.manual_seed(0)
    ckpt = tmp_path / "best.pt"
    model = build_model("resnet18", len(CLASSES), pretrained=False)  # random weights, no download
    torch.save({"model_state": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": 0}, ckpt)
    output = tmp_path / "gradcam"
    args = ["--ckpt", str(ckpt), "--config", str(config), "--output", str(output), "--n", "1"]

    main(args + (["--random-init"] if random_init else []))

    grids = output / "random_init" if random_init else output
    assert sorted(p.name for p in grids.glob("*.png")) == sorted(f"{c}.png" for c in CLASSES)
    for path in grids.glob("*.png"):
        with Image.open(path) as image:
            assert image.format == "PNG"
