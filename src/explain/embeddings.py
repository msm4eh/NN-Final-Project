"""Penultimate-layer embeddings and their 2D projections (issue #15).

Features are standardised before projecting (D-23).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, SequentialSampler

from src.labels import CLASSES
from src.model import build_model

METHODS = ("pca", "tsne", "umap")


def load_model(ckpt_path: Path | None, model_name: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """Load a trained checkpoint, or the ImageNet-pretrained model when there is none.

    Checkpoint loading follows ``scripts/run_gradcam.py``.

    Args:
        ckpt_path: ``best.pt`` from a training run, or ``None`` for the ImageNet model.
        model_name: Architecture used when ``ckpt_path`` is ``None``.
        pretrained: Load ImageNet weights when ``ckpt_path`` is ``None`` (tests pass ``False``).

    Returns:
        The model in eval mode, on the CPU.

    Raises:
        ValueError: If the checkpoint's classes differ from ``configs/categories.yaml``.
    """
    if ckpt_path is None:
        return build_model(model_name, len(CLASSES), pretrained=pretrained).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if ckpt["classes"] != CLASSES:
        raise ValueError(f"Checkpoint classes {ckpt['classes']} differ from configs/categories.yaml {CLASSES}")
    model = build_model(ckpt["config"]["train"]["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


@torch.no_grad()
def extract_embeddings(model: nn.Module, loader: DataLoader, device: str | torch.device = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Compute the globally pooled features before the final layer for every image.

    The final layer is replaced by ``nn.Identity()`` on a copy, so ``model`` is unchanged.

    Args:
        model: ResNet classifier with an ``fc`` final layer.
        loader: Loader that does not shuffle, so row ``i`` is row ``i`` of the split CSV.
        device: Where to run the model.

    Returns:
        ``(features, labels)``: float array ``(N, 512)`` and int array ``(N,)`` in loader order.

    Raises:
        ValueError: If the loader shuffles.
    """
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("extract_embeddings needs a loader that does not shuffle, so rows keep the CSV order")
    backbone = copy.deepcopy(model)
    backbone.fc = nn.Identity()
    backbone.eval().to(device)
    features, labels = [], []
    for images, targets in loader:
        features.append(backbone(images.to(device)).cpu())
        labels.append(targets)
    return torch.cat(features).numpy(), torch.cat(labels).numpy()


def project(features: np.ndarray, method: str, cfg: dict) -> tuple[np.ndarray, str]:
    """Standardise features and project them to 2D.

    Args:
        features: Array ``(N, D)``.
        method: ``"pca"``, ``"tsne"`` or ``"umap"``.
        cfg: The ``embeddings`` config section (``seed``, ``perplexity``, ``n_neighbors``, ``min_dist``).

    Returns:
        ``(points, title)``: array ``(N, 2)`` and a plot title with the method's settings
        (explained variance of PC1 and PC2 for PCA).

    Raises:
        ValueError: If ``method`` is unknown.
    """
    scaled = StandardScaler().fit_transform(features)
    if method == "pca":
        pca = PCA(n_components=2, random_state=cfg["seed"])
        points = pca.fit_transform(scaled)
        pc1, pc2 = pca.explained_variance_ratio_
        return points, f"PCA (PC1 {pc1:.1%}, PC2 {pc2:.1%} of variance)"
    if method == "tsne":
        tsne = TSNE(n_components=2, perplexity=cfg["perplexity"], random_state=cfg["seed"])
        return tsne.fit_transform(scaled), f"t-SNE (perplexity {cfg['perplexity']})"
    if method == "umap":
        import umap  # slow import (numba), only when needed

        reducer = umap.UMAP(n_neighbors=cfg["n_neighbors"], min_dist=cfg["min_dist"], random_state=cfg["seed"])
        return reducer.fit_transform(scaled), f"UMAP (n_neighbors {cfg['n_neighbors']}, min_dist {cfg['min_dist']})"
    raise ValueError(f"Unknown method {method!r}; use one of {METHODS}")
