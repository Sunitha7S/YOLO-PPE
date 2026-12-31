"""Validate a flat YOLO dataset and write train/val/test splits.

    python -m training.prepare_dataset --images data/raw/images \
        --labels data/raw/labels --out data/ppe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import CLASS_NAMES
from .dataset import split_dataset, validate_dataset, write_data_yaml


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    report = validate_dataset(Path(args.images), Path(args.labels), len(CLASS_NAMES))
    print(json.dumps(report, indent=2))
    if report["problems"]:
        print("Fix the problems above before splitting.", file=sys.stderr)
        return 1
    counts = split_dataset(Path(args.images), Path(args.labels),
                           Path(args.out), seed=args.seed)
    write_data_yaml(Path(args.out) / "ppe.yaml", Path(args.out), CLASS_NAMES)
    print("split:", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
