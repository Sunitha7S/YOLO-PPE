"""Settings for dataset preparation, training and evaluation.

Everything that changes between runs lives here or in a JSON file passed
on the command line, so a run can be repeated from its saved config.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Class order used by the web app. Keep this stable: the dashboard and
# the violation log store these names.
CLASS_NAMES = ["person", "no_vest", "no_helmet", "vest", "helmet"]
VIOLATION_CLASSES = {"no_vest", "no_helmet"}


@dataclass
class TrainConfig:
    data_yaml: str = "data/ppe.yaml"
    base_weights: str = "yolo11n.pt"
    epochs: int = 60
    image_size: int = 640
    batch: int = 16
    learning_rate: float = 0.01
    patience: int = 15
    seed: int = 42
    output_dir: str = "runs/ppe"
    run_name: str = "ppe-v1"
    device: str = "cpu"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "TrainConfig":
        data = json.loads(Path(path).read_text())
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)


@dataclass
class EvalConfig:
    confidence: float = 0.25
    iou_threshold: float = 0.5
    class_names: list = field(default_factory=lambda: list(CLASS_NAMES))
