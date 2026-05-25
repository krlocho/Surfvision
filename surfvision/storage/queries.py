"""Named query helpers for common database operations."""

import time

from surfvision.storage.database import Database


def get_last_hour_summary(db: Database) -> dict:
    """Get summary statistics for the last hour."""
    since = time.time() - 3600
    snapshots = db.get_snapshots(since)
    events = db.get_events(limit=100)

    if not snapshots:
        return {
            "avg_surfers": 0,
            "max_surfers": 0,
            "avg_wave_height": 0.0,
            "max_wave_height": 0.0,
            "events_count": 0,
            "period": "1h",
        }

    surfer_counts = [s["surfer_count"] for s in snapshots]
    wave_heights = [s["max_wave_height"] for s in snapshots if s["max_wave_height"]]

    last_hour_events = [e for e in events if e["timestamp"] >= since]

    return {
        "avg_surfers": round(sum(surfer_counts) / len(surfer_counts), 1),
        "max_surfers": max(surfer_counts),
        "avg_wave_height": round(sum(wave_heights) / len(wave_heights), 2) if wave_heights else 0.0,
        "max_wave_height": round(max(wave_heights), 2) if wave_heights else 0.0,
        "events_count": len(last_hour_events),
        "period": "1h",
    }
