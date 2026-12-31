"""Summaries over the violation log the web app writes.

The log is a SQLite table `detections` with class, confidence,
track_id, box coordinates and a timestamp. Raw frame-by-frame rows
overcount one person standing in view, so violations are grouped by
track: one track seen without a helmet is one violation, however many
frames it lasted.
"""
from __future__ import annotations

import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

VIOLATIONS = ("no_vest", "no_helmet")


def load_rows(db_path: str | Path) -> list[dict]:
    path = Path(db_path)
    if not path.exists():
        return []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "detections" not in tables:
            return []
        return [dict(r) for r in conn.execute("SELECT * FROM detections")]
    finally:
        conn.close()


def summarise(rows: list[dict]) -> dict:
    by_class = Counter(r["class"] for r in rows)
    tracks = {}
    for row in rows:
        if row["class"] in VIOLATIONS:
            key = (row["class"], row.get("track_id"))
            tracks.setdefault(key, []).append(row)
    violations = []
    for (cls, track_id), group in sorted(tracks.items(), key=lambda kv: str(kv[0])):
        times = sorted(str(r["timestamp"]) for r in group)
        violations.append({
            "class": cls, "track_id": track_id, "frames": len(group),
            "first_seen": times[0], "last_seen": times[-1],
            "mean_confidence": sum(r["confidence"] for r in group) / len(group),
        })
    by_hour = Counter()
    for row in rows:
        try:
            by_hour[datetime.fromisoformat(str(row["timestamp"])).hour] += 1
        except ValueError:
            continue
    return {
        "total_detections": len(rows),
        "by_class": dict(by_class),
        "violation_tracks": violations,
        "violation_count": len(violations),
        "by_hour": dict(sorted(by_hour.items())),
    }
