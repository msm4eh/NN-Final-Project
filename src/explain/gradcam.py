"""Grad-CAM heatmaps and overlays (issue #14). Hand-written with PyTorch hooks (D-17)."""
from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def gradcam(
    model: nn.Module, image_tensor: torch.Tensor, target_class: int | None = None, layer: str = "layer4"
) -> torch.Tensor:
    """Compute a Grad-CAM heatmap for one image (Selvaraju et al. 2017).

    Puts the model in eval mode (and leaves it there). Gradients are always
    enabled inside, so it also works when called under ``torch.no_grad()``.
    The forward hook is removed afterwards, and parameter ``.grad`` is not
    touched because gradients come from ``torch.autograd.grad``.

    Args:
        model: Classifier that returns logits of shape (1, num_classes).
        image_tensor: Normalised image, shape (3, H, W) or (1, 3, H, W).
        target_class: Class to explain; None uses the predicted class.
        layer: Name of the convolutional submodule, e.g. ``"layer4"``.

    Returns:
        Heatmap of shape (H, W) in [0, 1]; all zeros if no region has a
        positive contribution.
    """
    image = image_tensor.unsqueeze(0) if image_tensor.dim() == 3 else image_tensor
    if image.shape[0] != 1:
        raise ValueError(f"Expected one image, got a batch of {image.shape[0]}")
    model.eval()
    saved: dict[str, torch.Tensor] = {}
    handle = model.get_submodule(layer).register_forward_hook(
        lambda _module, _inputs, output: saved.update(activations=output)
    )
    try:
        with torch.enable_grad():
            # requires_grad on the input so the layer output is in the graph even if weights are frozen.
            logits = model(image.detach().clone().requires_grad_(True))
            if target_class is None:
                target_class = int(logits.argmax(dim=1))
            if not 0 <= target_class < logits.shape[1]:
                raise ValueError(f"target_class {target_class} out of range for {logits.shape[1]} classes")
            activations = saved["activations"]
            (grads,) = torch.autograd.grad(logits[0, target_class], activations)
    finally:
        handle.remove()

    weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1): average gradient per channel
    cam = F.relu((weights * activations).sum(dim=1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    peak = cam.max()
    return cam / peak if peak > 0 else torch.zeros_like(cam)


def overlay(
    image_tensor: torch.Tensor,
    heatmap: torch.Tensor,
    mean: list[float],
    std: list[float],
    alpha: float,
    colormap: str = "jet",
) -> np.ndarray:
    """Undo the ImageNet normalisation and blend a coloured heatmap onto the image.

    Args:
        image_tensor: Normalised image, shape (3, H, W).
        heatmap: Heatmap of shape (H, W) in [0, 1].
        mean: Channel means used to normalise.
        std: Channel standard deviations used to normalise.
        alpha: Heatmap weight, 0 (image only) to 1 (heatmap only).
        colormap: Name of a matplotlib colormap.

    Returns:
        RGB array of shape (H, W, 3) in [0, 1].
    """
    image = denormalise(image_tensor, mean, std)
    colours = matplotlib.colormaps[colormap](heatmap.cpu().numpy())[..., :3]
    return (1 - alpha) * image + alpha * colours


def denormalise(image_tensor: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    """Turn a normalised image tensor back into a displayable RGB array.

    Args:
        image_tensor: Normalised image, shape (3, H, W).
        mean: Channel means used to normalise.
        std: Channel standard deviations used to normalise.

    Returns:
        RGB array of shape (H, W, 3), clipped to [0, 1].
    """
    pixels = image_tensor.detach().cpu() * torch.tensor(std).view(3, 1, 1) + torch.tensor(mean).view(3, 1, 1)
    return pixels.clamp(0, 1).permute(1, 2, 0).numpy()
