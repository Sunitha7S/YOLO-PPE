import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render

# Detections are written by the WebSocket consumer to a small SQLite
# file next to manage.py. It only exists after the first detection, so
# every read here has to cope with it being missing.
DETECTIONS_DB = Path(settings.BASE_DIR) / "detections.db"

TIME_BUCKETS = ["6 AM - 12 PM", "12 PM - 6 PM", "6 PM - 12 AM", "12 AM - 6 AM"]


def ppe_detection(request):
    return render(request, "ppe_detection.html")


def load_detections():
    """Return all detection rows, newest first, or [] if none yet."""
    if not DETECTIONS_DB.exists():
        return []
    conn = sqlite3.connect(DETECTIONS_DB)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='detections'"
        )
        if cursor.fetchone() is None:
            return []
        cursor.execute("SELECT * FROM detections ORDER BY timestamp DESC")
        return cursor.fetchall()
    finally:
        conn.close()


def summarise(detections):
    """Totals and breakdowns shown on the log dashboard."""
    class_name_counts = Counter(detection[2] for detection in detections)

    time_based_counts = {bucket: 0 for bucket in TIME_BUCKETS}
    for detection in detections:
        try:
            hour = datetime.strptime(detection[6], "%Y-%m-%d %H:%M:%S").hour
        except (TypeError, ValueError):
            continue
        if 6 <= hour < 12:
            time_based_counts["6 AM - 12 PM"] += 1
        elif 12 <= hour < 18:
            time_based_counts["12 PM - 6 PM"] += 1
        elif 18 <= hour < 24:
            time_based_counts["6 PM - 12 AM"] += 1
        else:
            time_based_counts["12 AM - 6 AM"] += 1

    return {
        "total_detections": len(detections),
        "total_class_ids": len({detection[1] for detection in detections}),
        "total_class_names": len(class_name_counts),
        "most_frequent_classes": class_name_counts.most_common(5),
        "time_based_counts": time_based_counts,
    }


def detection_list(request):
    detections = load_detections()
    context = {"detections": detections, **summarise(detections)}
    return render(request, "detection_logs.html", context)


def fetch_detections(request):
    detections = load_detections()
    detections_data = [
        {
            "id": detection[0],
            "class_id": detection[1],
            "class_name": detection[2],
            "confidence": detection[3],
            "track_id": detection[4],
            "bbox": detection[5],
            "timestamp": detection[6],
        }
        for detection in detections
    ]
    return JsonResponse(
        {"detections": detections_data, **summarise(detections)}
    )
