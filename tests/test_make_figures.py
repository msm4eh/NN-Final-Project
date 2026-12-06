"""Tests for scripts/make_figures.py. Fake metrics and images only: no real data."""
import json
import shutil

from PIL import Image

from scripts.make_figures import ROOT, main
from src.labels import CLASSES


def _fake_run(tmp_path):
    """Fake outputs/<run>/ with metrics.json and one copied image; figures folder with the #12 CSV."""
    run = tmp_path / "outputs" / "fake_run"
    (run / "eval_val").mkdir(parents=True)
    per_class = {c: {"precision": 0.5, "recall": 0.6, "f1": 0.55, "support": 3} for c in CLASSES}
    (run / "eval_val" / "metrics.json").write_text(json.dumps({"macro_f1": 0.55, "per_class": per_class}))
    Image.new("RGB", (20, 20)).save(run / "eval_val" / "confusion_matrix.png")
    figures = tmp_path / "figures"
    figures.mkdir()
    shutil.copyfile(ROOT / "figures" / "lr_settings.csv", figures / "lr_settings.csv")
    return ["--run", "fake_run", "--outputs", str(tmp_path / "outputs"), "--figures", str(figures)], figures


def test_writes_plots_and_copies_existing_files(tmp_path):
    argv, figures = _fake_run(tmp_path)
    written = main(argv)
    assert set(written) == {"per_class_val.png", "lr_settings.png", "confusion_matrix_val.png"}
    for name in written:
        assert (figures / name).stat().st_size > 0


def test_missing_inputs_are_skipped(tmp_path, capsys):
    argv, figures = _fake_run(tmp_path)
    (figures / "lr_settings.csv").unlink()
    written = main(argv)
    assert "lr_settings.png" not in written and not (figures / "gradcam_glas_val.png").exists()
    assert "Skipped gradcam_glas_val.png" in capsys.readouterr().out
