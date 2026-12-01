"""Model construction for the baseline classifier (issue #10)."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Build a torchvision classifier with a new final layer.

    Args:
        name: Architecture name. Only ``"resnet18"`` is supported.
        num_classes: Number of output classes of the new final layer.
        pretrained: Start from ImageNet weights (downloaded on first use).

    Returns:
        The model, with its final fully connected layer replaced by a
        randomly initialised ``Linear(in_features, num_classes)``.

    Raises:
        ValueError: If ``name`` is not a supported architecture.
    """
    if name != "resnet18":
        raise ValueError(f"Unsupported model {name!r}; only 'resnet18' is available")
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
