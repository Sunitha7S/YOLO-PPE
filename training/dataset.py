"""Check a YOLO-format dataset and split it into train/val/test.

Expected layout before splitting (flat):
    dataset/images/*.jpg
    dataset/labels/*.txt      one file per image, same stem
Each label line: class_id x_center y_center width height, all
coordinates normalised to 0..1.
"""
from __future__ import annotations

import random
import shutil
from collections import Counter
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_label_line(line: str, num_classes: int) -> tuple[int, float, float, float, float]:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 fields, got {len(parts)}: {line!r}")
    class_id = int(parts[0])
    if not 0 <= class_id < num_classes:
        raise ValueError(f"class id {class_id} outside 0..{num_classes - 1}")
    coords = tuple(float(p) for p in parts[1:])
    for value in coords:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"coordinate {value} outside 0..1")
    if coords[2] <= 0 or coords[3] <= 0:
        raise ValueError("box width and height must be positive")
    return (class_id, *coords)


def validate_dataset(images_dir: Path, labels_dir: Path, num_classes: int) -> dict:
    """Return counts and problems. Empty label files are allowed:
    they are background images with nothing to detect."""
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    problems: list[str] = []
    class_counts: Counter = Counter()
    background = 0
    for image in images:
        label = labels_dir / f"{image.stem}.txt"
        if not label.exists():
            problems.append(f"{image.name}: missing label file")
            continue
        lines = [ln for ln in label.read_text().splitlines() if ln.strip()]
        if not lines:
            background += 1
        for number, line in enumerate(lines, start=1):
            try:
                class_id, *_ = parse_label_line(line, num_classes)
                class_counts[class_id] += 1
            except ValueError as exc:
                problems.append(f"{label.name}:{number}: {exc}")
    labelled = {p.stem for p in labels_dir.glob("*.txt")}
    orphans = labelled - {p.stem for p in images}
    for stem in sorted(orphans):
        problems.append(f"{stem}.txt: label without an image")
    return {
        "images": len(images),
        "background_images": background,
        "boxes_per_class": dict(sorted(class_counts.items())),
        "problems": problems,
    }


def split_dataset(images_dir: Path, labels_dir: Path, out_dir: Path,
                  ratios=(0.8, 0.1, 0.1), seed: int = 42) -> dict:
    """Copy images/labels into out_dir/{train,val,test}/{images,labels}.
    The split is shuffled with a fixed seed so it can be repeated."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must add up to 1")
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    random.Random(seed).shuffle(images)
    n = len(images)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    groups = {"train": images[:n_train], "val": images[n_train:n_train + n_val],
              "test": images[n_train + n_val:]}
    for name, group in groups.items():
        (out_dir / name / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / name / "labels").mkdir(parents=True, exist_ok=True)
        for image in group:
            shutil.copy2(image, out_dir / name / "images" / image.name)
            label = labels_dir / f"{image.stem}.txt"
            if label.exists():
                shutil.copy2(label, out_dir / name / "labels" / label.name)
    return {name: len(group) for name, group in groups.items()}


def write_data_yaml(out_path: Path, dataset_root: Path, class_names: list) -> None:
    lines = [f"path: {dataset_root.resolve()}", "train: train/images",
             "val: val/images", "test: test/images", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(class_names)]
    out_path.write_text("\n".join(lines) + "\n")
