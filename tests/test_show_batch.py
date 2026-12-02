"""Test for scripts/show_batch.py (issue #33). Uses fake images, no real data."""
import yaml
from PIL import Image

from scripts.show_batch import main
from tests.test_data import cfg  # noqa: F401  (fixture: fake images and split CSVs in tmp_path)


def test_main_saves_png(cfg, tmp_path):  # noqa: F811
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    output = tmp_path / "out" / "sample_batch.png"

    main(["--config", str(config), "--output", str(output)])

    assert output.is_file()
    with Image.open(output) as image:
        assert image.format == "PNG"
