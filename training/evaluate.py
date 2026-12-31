"""Evaluate trained weights on the test split and write a JSON report.

    python -m training.evaluate --weights runs/ppe/ppe-v1/weights/best.pt \
        --images data/ppe/test/images --labels data/ppe/test/labels

Uses the metrics in training/metrics.py on raw predictions instead of
trusting a single headline number, so per-class precision and recall
are visible. The report records the weights path and thresholds used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import CLASS_NAMES, EvalConfig
from .metrics import evaluate


def _read_labels(label_path: Path):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls, xc, yc, w, h = line.split()
        xc, yc, w, h = map(float, (xc, yc, w, h))
        boxes.append((int(cls), xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    return boxes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True, help="test images folder")
    parser.add_argument("--labels", required=True, help="test labels folder")
    parser.add_argument("--out", default="runs/evaluation.json")
    args = parser.parse_args(argv)

    from ultralytics import YOLO
    model = YOLO(args.weights)
    config = EvalConfig()
    images = sorted(Path(args.images).glob("*.*"))
    predictions, ground_truth = [], []
    for image in images:
        result = model.predict(str(image), conf=0.01, verbose=False)[0]
        height, width = result.orig_shape
        preds = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            preds.append((int(box.cls[0]), float(box.conf[0]),
                          x1 / width, y1 / height, x2 / width, y2 / height))
        predictions.append(preds)
        ground_truth.append(_read_labels(Path(args.labels) / f"{image.stem}.txt"))
    report = evaluate(predictions, ground_truth, len(CLASS_NAMES),
                      config.iou_threshold, config.confidence)
    report["weights"] = args.weights
    report["images"] = len(images)
    report["class_names"] = CLASS_NAMES
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
