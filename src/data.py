"""PyTorch dataset, transforms and loaders for the split CSVs (issue #9).

Reads the CSVs written by issue #8. Preprocessing choices: docs/decisions.md D-15.
"""
from __future__ import annotations

import logging
import random
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.labels import class_to_idx
from src.split import load_crops

ROOT = Path(__file__).resolve().parents[1]
IMBALANCE_OPTIONS = ("none", "weighted_loss", "oversample")  # values of train.imbalance (#13, D-27)
logger = logging.getLogger(__name__)


class PadToSquare:
    """Centre an image on a square canvas, so resizing does not stretch it."""

    def __init__(self, fill: tuple[int, int, int]) -> None:
        """Store the padding colour.

        Args:
            fill: RGB padding colour, 0-255.
        """
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        """Pad one image.

        Args:
            image: RGB image of any size.

        Returns:
            Square image whose side is the longer side of the input.
        """
        side = max(image.size)
        canvas = Image.new("RGB", (side, side), self.fill)
        canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return canvas


def build_transforms(loader_cfg: dict, train: bool) -> transforms.Compose:
    """Build the preprocessing pipeline, with augmentation only for training.

    Args:
        loader_cfg: The ``loader`` section of the config.
        train: True for the augmented training pipeline, False for the
            deterministic val/test pipeline.

    Returns:
        Transform from an RGB PIL image to a normalised float tensor.
    """
    size, mean, std = loader_cfg["image_size"], loader_cfg["mean"], loader_cfg["std"]
    fill = tuple(round(255 * m) for m in mean)
    steps: list[Callable] = [PadToSquare(fill)]
    if train:
        aug = loader_cfg["augment"]
        steps += [
            transforms.RandomResizedCrop(size, scale=tuple(aug["crop_scale"]), ratio=tuple(aug["crop_ratio"])),
            transforms.RandomHorizontalFlip(aug["hflip_prob"]),
            transforms.RandomRotation(aug["rotation_degrees"], interpolation=InterpolationMode.BILINEAR, fill=fill),
            transforms.ColorJitter(aug["brightness"], aug["contrast"], aug["saturation"], aug["hue"]),
        ]
    else:
        steps.append(transforms.Resize((size, size)))
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


class TrashDataset(Dataset):
    """Labelled images listed in one split CSV."""

    def __init__(self, csv_path: Path, data_dir: Path, sources: list[str], transform: Callable) -> None:
        """Read and validate the split CSV.

        Args:
            csv_path: CSV with columns ``path,label,image_id,source``.
            data_dir: Folder that ``path`` is relative to.
            sources: Allowed ``source`` values.
            transform: Applied to each RGB PIL image.

        Raises:
            ValueError: If columns are missing, or a label or source is unknown.
        """
        df = load_crops(csv_path, sources)
        self.paths = [Path(data_dir) / p for p in df["path"]]
        self.targets = [class_to_idx[label] for label in df["label"]]
        self.transform = transform

    def __len__(self) -> int:
        """Count the images.

        Returns:
            Number of rows in the CSV.
        """
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load one image.

        Args:
            index: Row number.

        Returns:
            The transformed image and its class index.
        """
        with Image.open(self.paths[index]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        return self.transform(image), self.targets[index]


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy in a loader worker from its PyTorch seed.

    Args:
        worker_id: Worker number, passed by DataLoader (unused).
    """
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_oversampler(targets: list[int], seed: int) -> WeightedRandomSampler:
    """Build a sampler that draws every class about equally often (issue #13).

    Each image gets weight ``1 / n_class``, the inverse of its class's image count.
    Images are drawn with replacement, and one epoch is ``len(targets)`` draws.

    Args:
        targets: Class index of each training image.
        seed: Seed of the sampler's own random generator.

    Returns:
        The seeded WeightedRandomSampler.
    """
    counts = Counter(targets)
    weights = torch.tensor([1.0 / counts[t] for t in targets], dtype=torch.double)
    return WeightedRandomSampler(
        weights, num_samples=len(targets), replacement=True, generator=torch.Generator().manual_seed(seed)
    )


def get_dataloaders(cfg: dict, include_test: bool = False) -> dict[str, DataLoader]:
    """Build the train and val loaders, and the test loader only on request.

    Shuffling uses ``data.seed``. With ``train.imbalance: oversample`` the train
    loader draws with ``make_oversampler`` (seeded with ``data.seed``) instead of
    shuffling; val and test are never affected. With ``num_workers`` 0,
    augmentation uses the global PyTorch seed, which the calling script must set.

    Args:
        cfg: Full config with ``data``, ``loader`` and ``train`` sections.
        include_test: Also build the test loader (AGENTS.md rule 6).

    Returns:
        Mapping from split name to its DataLoader.

    Raises:
        ValueError: If ``train.imbalance`` is not one of ``IMBALANCE_OPTIONS``.
    """
    data_cfg, loader_cfg = cfg["data"], cfg["loader"]
    imbalance = cfg["train"]["imbalance"]
    if imbalance not in IMBALANCE_OPTIONS:
        raise ValueError(f"train.imbalance must be one of {IMBALANCE_OPTIONS}, got {imbalance!r}")
    oversample = imbalance == "oversample"
    data_dir = ROOT / data_cfg["data_dir"]  # an absolute data_dir is used as it is
    seed = data_cfg["seed"]
    logger.info("Train loader %s seed: %d", "oversampler" if oversample else "shuffle", seed)

    loaders = {}
    for name in ("train", "val") + (("test",) if include_test else ()):
        train = name == "train"
        dataset = TrashDataset(
            data_dir / data_cfg["splits_subdir"] / f"{name}.csv",
            data_dir,
            data_cfg["sources"],
            build_transforms(loader_cfg, train),
        )
        sampler = make_oversampler(dataset.targets, seed) if train and oversample else None
        loaders[name] = DataLoader(
            dataset,
            batch_size=loader_cfg["batch_size"],
            shuffle=train and sampler is None,
            sampler=sampler,
            num_workers=loader_cfg["num_workers"],
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders
