import sqlite3
import tempfile
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase
from django.urls import reverse

from app1 import views


def make_detections_db(rows):
    """Create a temporary detections.db with the given rows."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    conn.execute(
        """CREATE TABLE detections (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               class_id INTEGER,
               class_name TEXT,
               confidence REAL,
               track_id INTEGER,
               bbox TEXT,
               timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
           )"""
    )
    conn.executemany(
        "INSERT INTO detections (class_id, class_name, confidence,"
        " track_id, bbox, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    return Path(tmp.name)


SAMPLE_ROWS = [
    (2, "No Helmet", 0.54, 1, "(316, 122, 429, 282)", "2025-03-25 09:58:01"),
    (3, "Safety Vest", 0.45, 3, "(253, 276, 501, 480)", "2025-03-25 09:58:03"),
    (3, "Safety Vest", 0.46, 3, "(254, 276, 500, 480)", "2025-03-25 21:15:00"),
]


class DashboardTests(SimpleTestCase):
    def test_home_page_loads(self):
        response = self.client.get(reverse("ppe_detection-page"))
        self.assertEqual(response.status_code, 200)

    def test_log_page_with_no_detections_yet(self):
        missing = Path(tempfile.gettempdir()) / "no-such-detections.db"
        with mock.patch.object(views, "DETECTIONS_DB", missing):
            response = self.client.get(reverse("detection_list"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["total_detections"], 0)

    def test_fetch_detections_json(self):
        db_path = make_detections_db(SAMPLE_ROWS)
        self.addCleanup(db_path.unlink, missing_ok=True)
        with mock.patch.object(views, "DETECTIONS_DB", db_path):
            response = self.client.get(reverse("fetch_detections"))
        data = response.json()
        self.assertEqual(data["total_detections"], 3)
        self.assertEqual(data["total_class_names"], 2)
        self.assertEqual(data["most_frequent_classes"][0], ["Safety Vest", 2])
        self.assertEqual(data["time_based_counts"]["6 AM - 12 PM"], 2)
        self.assertEqual(data["time_based_counts"]["6 PM - 12 AM"], 1)


class SummariseTests(SimpleTestCase):
    def test_empty(self):
        summary = views.summarise([])
        self.assertEqual(summary["total_detections"], 0)
        self.assertEqual(summary["most_frequent_classes"], [])

    def test_bad_timestamp_is_skipped_not_fatal(self):
        rows = [(1, 1, "No Vest", 0.5, 1, "(0, 0, 10, 10)", "not-a-date")]
        summary = views.summarise(rows)
        self.assertEqual(summary["total_detections"], 1)
        self.assertEqual(sum(summary["time_based_counts"].values()), 0)
