"""Small inference wrapper used by scripts and tests.

The model is loaded lazily so importing this module stays cheap and
the test suite does not need torch installed. A detection is returned
as a plain dict, which keeps the web layer independent of whatever
the model library returns.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import CLASS_NAMES, VIOLATION_CLASSES


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 in pixels

    @property
    def is_violation(self) -> bool:
        return self.class_name in VIOLATION_CLASSES

    def as_dict(self) -> dict:
        return {"class_id": self.class_id, "class": self.class_name,
                "confidence": round(self.confidence, 4),
                "box": [round(v, 1) for v in self.box],
                "violation": self.is_violation}


def filter_detections(detections, confidence: float = 0.3,
                      classes: set | None = None) -> list:
    kept = [d for d in detections if d.confidence >= confidence]
    if classes is not None:
        kept = [d for d in kept if d.class_name in classes]
    return sorted(kept, key=lambda d: -d.confidence)


class Detector:
    def __init__(self, weights: str | Path, confidence: float = 0.3):
        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(f"weights not found: {self.weights}")
        self.confidence = confidence
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO  # imported here on purpose
            self._model = YOLO(str(self.weights))
        return self._model

    def predict(self, frame, classes: set | None = None) -> list[Detection]:
        model = self._load()
        result = model.predict(frame, conf=self.confidence, verbose=False)[0]
        names = result.names or {i: n for i, n in enumerate(CLASS_NAMES)}
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            detections.append(Detection(
                class_id=class_id,
                class_name=names.get(class_id, str(class_id)),
                confidence=float(box.conf[0]),
                box=tuple(float(v) for v in box.xyxy[0]),
            ))
        return filter_detections(detections, self.confidence, classes)
