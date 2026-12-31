"""Tests for the training helpers. Run from the repository root:

    python -m unittest discover -s tests
"""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.analytics import load_rows, summarise
from training.config import TrainConfig
from training.dataset import parse_label_line, split_dataset, validate_dataset
from training.metrics import evaluate, iou
from training.service import Detection, filter_detections


class LabelParsing(unittest.TestCase):
    def test_valid_line(self):
        self.assertEqual(parse_label_line("3 0.5 0.5 0.2 0.4", 5),
                         (3, 0.5, 0.5, 0.2, 0.4))

    def test_bad_class_and_coords(self):
        with self.assertRaises(ValueError):
            parse_label_line("9 0.5 0.5 0.2 0.4", 5)
        with self.assertRaises(ValueError):
            parse_label_line("1 1.5 0.5 0.2 0.4", 5)
        with self.assertRaises(ValueError):
            parse_label_line("1 0.5 0.5 0 0.4", 5)


class DatasetTools(unittest.TestCase):
    def _make(self, root, count=10):
        images, labels = root / "images", root / "labels"
        images.mkdir(); labels.mkdir()
        for i in range(count):
            (images / f"img{i}.jpg").write_bytes(b"fake")
            (labels / f"img{i}.txt").write_text("4 0.5 0.5 0.2 0.2\n")
        return images, labels

    def test_validate_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, labels = self._make(root)
            report = validate_dataset(images, labels, 5)
            self.assertEqual(report["images"], 10)
            self.assertEqual(report["problems"], [])
            self.assertEqual(report["boxes_per_class"], {4: 10})
            counts = split_dataset(images, labels, root / "out")
            self.assertEqual(counts, {"train": 8, "val": 1, "test": 1})

    def test_missing_label_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, labels = self._make(root, count=2)
            (labels / "img1.txt").unlink()
            report = validate_dataset(images, labels, 5)
            self.assertTrue(any("missing label" in p for p in report["problems"]))


class Metrics(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 1, 1), (0, 0, 1, 1)), 1.0)
        self.assertEqual(iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)

    def test_perfect_and_missed(self):
        gt = [[(4, 0.1, 0.1, 0.3, 0.3)], [(2, 0.5, 0.5, 0.7, 0.7)]]
        preds = [[(4, 0.9, 0.1, 0.1, 0.3, 0.3)], []]
        report = evaluate(preds, gt, 5)
        self.assertEqual(report["per_class"][4]["ap"], 1.0)
        self.assertEqual(report["per_class"][2]["recall"], 0.0)
        self.assertAlmostEqual(report["map"], 0.5)


class Analytics(unittest.TestCase):
    def test_violation_grouped_by_track(self):
        rows = [
            {"class": "no_helmet", "confidence": 0.8, "track_id": 1,
             "timestamp": "2026-12-31T10:00:00"},
            {"class": "no_helmet", "confidence": 0.9, "track_id": 1,
             "timestamp": "2026-12-31T10:00:05"},
            {"class": "helmet", "confidence": 0.95, "track_id": 2,
             "timestamp": "2026-12-31T10:01:00"},
        ]
        summary = summarise(rows)
        self.assertEqual(summary["violation_count"], 1)
        self.assertEqual(summary["violation_tracks"][0]["frames"], 2)
        self.assertEqual(summary["by_hour"], {10: 3})

    def test_web_app_rows_are_normalised(self):
        # The web app logs class_name with display names, not `class`.
        rows = [
            {"class_name": "No Helmet", "confidence": 0.8, "track_id": 7,
             "timestamp": "2026-12-31 10:00:00"},
            {"class_name": "Safety Vest", "confidence": 0.9, "track_id": 8,
             "timestamp": "2026-12-31 10:01:00"},
        ]
        summary = summarise(rows)
        self.assertEqual(summary["violation_count"], 1)
        self.assertEqual(summary["by_class"],
                         {"no_helmet": 1, "safety_vest": 1})

    def test_missing_db_is_empty(self):
        self.assertEqual(load_rows("/nonexistent/detections.db"), [])


class Service(unittest.TestCase):
    def test_filter(self):
        dets = [Detection(2, "no_helmet", 0.9, (0, 0, 1, 1)),
                Detection(4, "helmet", 0.2, (0, 0, 1, 1))]
        kept = filter_detections(dets, confidence=0.3)
        self.assertEqual([d.class_name for d in kept], ["no_helmet"])
        self.assertTrue(kept[0].is_violation)


class Config(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            TrainConfig(epochs=5).save(path)
            self.assertEqual(TrainConfig.load(path).epochs, 5)


if __name__ == "__main__":
    unittest.main()
