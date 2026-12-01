"""Crop TACO objects and list TU Wien photos into data/crops/crops.csv (issue #23).

Usage, from the repo root: python scripts/make_crops.py
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src` imports when run as a plain script

from src.crops import crop_coco, list_tuwien, load_coco, shared_image_ids, write_crops_csv  # noqa: E402

STATUSES = ["kept", "dropped", "too_small", "missing", "outside"]
# Boxes counted as "outside" are still cropped (unless no part is inside) and only flagged,
# as a check that EXIF rotation is right, so they are also counted in "kept".
COLUMN_NAMES = {"outside": "outside (also in kept)"}


def check_inputs(paths: list[Path]) -> None:
    """Stop with a clear error if a required input path does not exist.

    Args:
        paths: Required files or folders.

    Raises:
        SystemExit: Naming the first missing path and pointing to README → "Download the data".
    """
    for path in paths:
        if not path.exists():
            sys.exit(f'ERROR: {path} not found. See README → "Download the data" for where the raw data must be.')


def main(argv: list[str] | None = None) -> None:
    """Crop both TACO files (unofficial is optional, D-19), add TU Wien, write CSV, print counts.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--data-dir", type=Path, default=None, help="Overrides data.data_dir in the config")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]
    data_dir = args.data_dir if args.data_dir is not None else ROOT / cfg["data_dir"]
    csv_path = data_dir / cfg["crops_csv"]
    crops_dir = Path(cfg["crops_csv"]).parent
    settings = {"min_side": cfg["min_crop_side"], "padding": cfg["crop_padding"],
                "min_inside": cfg["min_box_inside"]}

    check_inputs([data_dir / cfg["taco_official"], data_dir / cfg["tuwien_dir"]])
    cocos = {"taco_official": load_coco(data_dir / cfg["taco_official"])}
    unofficial_path = data_dir / cfg["taco_unofficial"]
    if unofficial_path.is_file():
        cocos["taco_unofficial"] = load_coco(unofficial_path)
    else:
        print(f"WARNING: {unofficial_path} not found; continuing with official TACO only (D-19)")

    rows, tables, missing = [], {}, Counter()
    for source, coco in cocos.items():
        r, counts, missing[source] = crop_coco(coco, data_dir / cfg["taco_dir"], data_dir, crops_dir, source, **settings)
        rows += r
        table = pd.Series(counts, dtype=int).unstack(fill_value=0) if counts else pd.DataFrame()
        tables[source] = table.reindex(columns=STATUSES, fill_value=0)
    rows += list_tuwien(data_dir / cfg["tuwien_dir"], data_dir)
    write_crops_csv(rows, csv_path)

    for source, table in tables.items():
        table.loc["total"] = table.sum()
        print(f"\n{source} (outside = kept boxes with < {settings['min_inside']:.0%} inside the upright photo)")
        print(table.rename(columns=COLUMN_NAMES).to_string())
    shared = len(shared_image_ids(*cocos.values())) if len(cocos) == 2 else 0
    print(f"\ntuwien: {sum(r['source'] == 'tuwien' for r in rows)} photos listed as madaffald")
    print(f"Missing photos: {dict(missing)}")
    print(f"image_ids in both TACO files: {shared}")
    print(f"Wrote {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
