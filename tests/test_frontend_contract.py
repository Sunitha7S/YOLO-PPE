"""Checks that the page, the script and the server agree.

These read the files as text, so they run without Django, a webcam or
the model weights:

    python -m unittest discover -s tests
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "YOLO PPE"


def read(path):
    return path.read_text(encoding="utf-8")


class ConfidenceDefault(unittest.TestCase):
    def test_default_is_0_3_everywhere(self):
        script = read(APP / "static" / "js" / "script.js")
        self.assertIn("let confidenceThreshold = 0.3", script)

        template = read(APP / "templates" / "ppe_detection.html")
        slider = re.search(r'id="confidence-slider"[^>]*value="([\d.]+)"',
                           template)
        self.assertIsNotNone(slider)
        self.assertEqual(slider.group(1), "0.3")
        self.assertIn('<span id="confidence-value">0.3</span>', template)

        consumer = read(APP / "app1" / "consumers.py")
        self.assertIn("CONFIDENCE_THRESHOLD = 0.3", consumer)

        readme = read(ROOT / "README.md")
        self.assertIn("default `0.3`", readme)


class DetectionMessage(unittest.TestCase):
    def test_script_reads_detected_objects(self):
        # The consumer sends {'frame': ..., 'detected_objects': [...]},
        # where each item has a class_name. The script must read that
        # field, not a detected_classes list that is never sent.
        script = read(APP / "static" / "js" / "script.js")
        self.assertIn("data.detected_objects", script)
        self.assertIn("d.class_name", script)
        self.assertNotIn("data.detected_classes", script)

        consumer = read(APP / "app1" / "consumers.py")
        self.assertIn("'detected_objects': detections", consumer)


class LicenseAndReadme(unittest.TestCase):
    def test_root_license_keeps_original_notice(self):
        license_text = read(ROOT / "LICENSE")
        self.assertIn("MIT License", license_text)
        self.assertIn("Copyright (c) 2025 ApyCoder", license_text)

    def test_inner_readme_points_to_root(self):
        inner = read(APP / "README.md")
        self.assertIn("../README.md", inner)
        self.assertIn("ApyCoder", inner)


if __name__ == "__main__":
    unittest.main()
