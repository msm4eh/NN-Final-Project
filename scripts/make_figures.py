"""Collect the report figures in figures/.

Usage, from the repo root, after running src.evaluate, scripts/run_gradcam.py and
scripts/plot_embeddings.py for the run (see figures/README.md):
    python scripts/make_figures.py --run final
Draws per_class_val.png and lr_settings.png, and copies the run's confusion matrix, misclassified
grid, Grad-CAM and embedding plots. Inputs that don't exist yet are skipped with a message.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.labels import CLASSES  # noqa: E402

COPIES = {  # name in figures/: path inside outputs/<run>/
    "confusion_matrix_val.png": "eval_val/confusion_matrix.png",
    "misclassified_val.png": "eval_val/misclassified.png",
    "gradcam_glas_val.png": "gradcam/glas.png",
    "gradcam_metal_val.png": "gradcam/metal.png",
    "umap_class_val.png": "embeddings/umap_class.png",
    "tsne_class_val.png": "embeddings/tsne_class.png",
}


def plot_per_class(metrics: dict, out_path: Path) -> None:
    """Bar chart of precision and recall for every class.

    Args:
        metrics: Contents of ``metrics.json`` written by ``src/evaluate.py``.
        out_path: PNG file to write.
    """
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(8, 4))
    for shift, key in [(-0.2, "precision"), (0.2, "recall")]:
        ax.bar(x + shift, [metrics["per_class"][c][key] for c in CLASSES], width=0.4, label=key)
    ax.set(xticks=x, xticklabels=CLASSES, ylim=(0, 1), ylabel="Score",
           title=f"Per-class precision and recall (val, macro-F1 {metrics['macro_f1']:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_lr_settings(csv_path: Path, out_path: Path) -> None:
    """Bar chart of the #12 learning-rate settings: mean macro-F1 with std over seeds.

    Args:
        csv_path: CSV with columns ``setting``, ``macro_f1``, ``macro_f1_std``.
        out_path: PNG file to write.
    """
    results = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(results["setting"], results["macro_f1"], yerr=results["macro_f1_std"], capsize=6)
    ax.set(ylim=(0, 1), ylabel="Macro-F1 (val)", title="Learning-rate settings (#12), mean ± std over 3 seeds")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> list[str]:
    """Write every figure whose inputs exist into the figures folder.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Names of the files written.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Run folder under outputs/, e.g. final")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args(argv)

    run_dir, figures = args.outputs / args.run, args.figures
    figures.mkdir(parents=True, exist_ok=True)
    written = []
    metrics = run_dir / "eval_val" / "metrics.json"
    if metrics.is_file():
        plot_per_class(json.loads(metrics.read_text(encoding="utf-8")), figures / "per_class_val.png")
        written.append("per_class_val.png")
    if (figures / "lr_settings.csv").is_file():
        plot_lr_settings(figures / "lr_settings.csv", figures / "lr_settings.png")
        written.append("lr_settings.png")
    for name, source in COPIES.items():
        if (run_dir / source).is_file():
            shutil.copyfile(run_dir / source, figures / name)
            written.append(name)
        else:
            print(f"Skipped {name}: {run_dir / source} not found")
    print(f"Wrote {len(written)} figures to {figures}: {', '.join(written)}")
    return written


if __name__ == "__main__":
    main()
