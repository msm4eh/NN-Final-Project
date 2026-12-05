"""Model construction for the baseline classifier (issues #10, #12)."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(name: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """Build a torchvision classifier with a new final layer.

    Args:
        name: Architecture name. Only ``"resnet18"`` is supported.
        num_classes: Number of output classes of the new final layer.
        pretrained: Start from ImageNet weights (downloaded on first use).
        freeze_backbone: Freeze every layer except the new final layer.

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
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new layer, always trainable
    return model


def keep_frozen_backbone_in_eval(model: nn.Module) -> None:
    """Put a frozen backbone in eval mode so its BatchNorm statistics stay fixed.

    Does nothing if any backbone parameter is trainable. Call it after
    ``model.train()``, because ``train()`` switches every layer back to train mode.

    Args:
        model: Model from ``build_model``; its final layer is called ``fc``.
    """
    if any(p.requires_grad for n, p in model.named_parameters() if not n.startswith("fc.")):
        return
    for name, child in model.named_children():
        if name != "fc":
            child.eval()
