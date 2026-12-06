"""Compare the ImageNet and fine-tuned val embeddings with numbers (issue #17).

Usage, from the repo root:
    python scripts/analyse_embeddings.py --run baseline_resnet18
Reads only the embeddings_val.npz files saved by scripts/plot_embeddings.py: no model, no images,
no test split (AGENTS.md rule 6). Writes outputs/<run>/embedding_analysis/.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src` imports when run as a plain script

from src.explain.embedding_metrics import closest_pairs, probe_score, silhouette, top_confusions  # noqa: E402
from src.labels import CLASSES  # noqa: E402

PRETRAINED = "imagenet_pretrained"
KEYS = ("features", "labels", "predictions", "image_id", "source")


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    """Load one ``embeddings_val.npz`` file.

    Args:
        path: File written by ``scripts/plot_embeddings.py``.

    Returns:
        Dict with the arrays ``features``, ``labels``, ``predictions``, ``image_id`` and ``source``.

    Raises:
        FileNotFoundError: If the file is missing, with the command that makes it.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/plot_embeddings.py first (see issue #15)")
    with np.load(path) as data:
        return {key: data[key] for key in KEYS}


def subset(data: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Keep the rows of every array where ``mask`` is true.

    Args:
        data: Arrays with one row per image, as from ``load_embeddings``.
        mask: Boolean array, one value per row.

    Returns:
        A new dict with the selected rows.
    """
    return {key: value[mask] for key, value in data.items()}


def without_tuwien(data: dict[str, np.ndarray], drop_class: str | None = None) -> dict[str, np.ndarray]:
    """Drop the TU Wien rows and, optionally, one whole class (D-25).

    Args:
        data: Arrays with one row per image.
        drop_class: Class key to drop as well, or ``None``.

    Returns:
        The remaining rows.
    """
    mask = data["source"] != "tuwien"
    if drop_class is not None:
        mask &= data["labels"] != CLASSES.index(drop_class)
    return subset(data, mask)


def analyse_model(data: dict[str, np.ndarray], cfg: dict, seed: int) -> tuple[dict, dict, dict]:
    """Silhouette and probe macro-F1 for one model, with and without TU Wien rows.

    Args:
        data: Arrays with one row per image.
        cfg: The ``embedding_analysis`` config section.
        seed: Seed for the probe.

    Returns:
        ``(summary, per_class_all, per_class_no_tuwien)``: one summary row, and per-class
        silhouette dicts (class id -> score).
    """
    no_tw = without_tuwien(data)
    no_tw_probe = without_tuwien(data, drop_class="madaffald")
    sil_all, per_class_all = silhouette(data["features"], data["labels"])
    sil_no_tw, per_class_no_tw = silhouette(no_tw["features"], no_tw["labels"])
    f1_all, f1_all_std = probe_score(data["features"], data["labels"], data["image_id"], cfg, seed)
    f1_no_tw, f1_no_tw_std = probe_score(no_tw_probe["features"], no_tw_probe["labels"], no_tw_probe["image_id"], cfg, seed)
    summary = {
        "n_rows": len(data["labels"]),
        "silhouette_all": sil_all,
        "silhouette_no_tuwien": sil_no_tw,
        "n_rows_no_tuwien": len(no_tw["labels"]),
        "probe_macro_f1_all": f1_all,
        "probe_macro_f1_all_std": f1_all_std,
        "probe_macro_f1_no_tuwien": f1_no_tw,
        "probe_macro_f1_no_tuwien_std": f1_no_tw_std,
        "n_rows_probe_no_tuwien": len(no_tw_probe["labels"]),
    }
    return summary, per_class_all, per_class_no_tw


def pair_rows(model: str, kind: str, pairs: list[tuple]) -> list[dict]:
    """Turn ``closest_pairs`` or ``top_confusions`` output into CSV rows.

    Args:
        model: Model name for the ``model`` column.
        kind: ``"closest_centroids"`` or ``"top_confusions"``.
        pairs: Tuples starting with ``(class_a, class_b, value)``; confusions add both counts.

    Returns:
        One dict per pair, ranked from 1.
    """
    rows = []
    for rank, pair in enumerate(pairs, start=1):
        row = {"model": model, "kind": kind, "rank": rank, "class_a": CLASSES[pair[0]], "class_b": CLASSES[pair[1]],
               "value": pair[2], "count_a_as_b": None, "count_b_as_a": None}
        if len(pair) == 5:
            row["count_a_as_b"], row["count_b_as_a"] = pair[3], pair[4]
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    """Compare the ImageNet embeddings with one run's, print a summary and save the CSVs.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Run folder under outputs/, e.g. baseline_resnet18")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    args = parser.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    an_cfg = cfg["embedding_analysis"]

    seed = cfg["embeddings"]["seed"]  # AGENTS.md rule 4; no PyTorch here, the probe seeds sklearn directly
    random.seed(seed)
    np.random.seed(seed)
    print(f"Seed: {seed}")
    print(f"Settings: {an_cfg}")

    outputs = ROOT / cfg["train"]["output_dir"]
    models = {PRETRAINED: load_embeddings(outputs / PRETRAINED / "embeddings" / "embeddings_val.npz"),
              args.run: load_embeddings(outputs / args.run / "embeddings" / "embeddings_val.npz")}
    ref, run = models[PRETRAINED], models[args.run]
    if not (np.array_equal(ref["labels"], run["labels"]) and np.array_equal(ref["image_id"], run["image_id"])):
        raise ValueError("The two .npz files do not hold the same val rows in the same order")

    summary, per_class, pairs, closest = [], {"class": CLASSES}, [], {}
    for name, data in models.items():
        row, sil_all, sil_no_tw = analyse_model(data, an_cfg, seed)
        summary.append({"model": name, **row})
        per_class[f"{name}_all"] = [sil_all.get(i, np.nan) for i in range(len(CLASSES))]
        per_class[f"{name}_no_tuwien"] = [sil_no_tw.get(i, np.nan) for i in range(len(CLASSES))]
        closest[name] = closest_pairs(data["features"], data["labels"], an_cfg["top_k"])
        pairs += pair_rows(name, "closest_centroids", closest[name])
    confusions = top_confusions(run["labels"], run["predictions"], an_cfg["top_k"])  # the ImageNet head is random
    pairs += pair_rows(args.run, "top_confusions", confusions)
    per_class["n_rows"] = [int((ref["labels"] == i).sum()) for i in range(len(CLASSES))]

    output = outputs / args.run / "embedding_analysis"
    output.mkdir(parents=True, exist_ok=True)
    summary_df, pairs_df = pd.DataFrame(summary), pd.DataFrame(pairs)
    summary_df.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(per_class).to_csv(output / "per_class_silhouette.csv", index=False)
    pairs_df.to_csv(output / "pairs.csv", index=False)

    shared = {frozenset(p[:2]) for p in closest[args.run]} & {frozenset(p[:2]) for p in confusions}
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print(summary_df.set_index("model").T)
        print(pd.DataFrame(per_class).set_index("class"))
        print(pairs_df)
    print(f"Closest centroid pairs that are also top confusions ({args.run}): {len(shared)} of {an_cfg['top_k']}: "
          f"{sorted('/'.join(sorted(CLASSES[i] for i in p)) for p in shared)}")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
