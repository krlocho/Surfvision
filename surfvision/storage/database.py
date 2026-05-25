"""SQLite database management with schema migrations."""

import json
import logging
import os
import sqlite3
import threading

from surfvision.storage.models import (
    EventRow,
    SnapshotRow,
    SurferSessionRow,
    ZoneRow,
    RuleRow,
)

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    surfer_count INTEGER NOT NULL,
    wave_count INTEGER NOT NULL,
    avg_wave_height REAL,
    max_wave_height REAL,
    scene_description TEXT,
    scene_score REAL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON snapshots(timestamp);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    rule_name TEXT NOT NULL,
    condition_type TEXT NOT NULL,
    threshold REAL,
    surfer_count INTEGER,
    wave_height REAL,
    actions_taken TEXT,
    frame_path TEXT,
    extra TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_rule ON events(rule_name);

CREATE TABLE IF NOT EXISTS surfer_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tracker_id INTEGER NOT NULL,
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,
    duration_seconds REAL,
    avg_x REAL,
    avg_y REAL,
    zone TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_ts ON surfer_sessions(first_seen);

CREATE TABLE IF NOT EXISTS zones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    polygon TEXT NOT NULL,
    color TEXT DEFAULT '#00FF00',
    enabled INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    condition_type TEXT NOT NULL,
    threshold REAL NOT NULL,
    zone TEXT,
    cooldown_seconds INTEGER DEFAULT 300,
    actions TEXT NOT NULL,
    enabled INTEGER DEFAULT 1,
    last_fired REAL
);

CREATE TABLE IF NOT EXISTS config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS spot_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    spot_name TEXT NOT NULL,
    location TEXT,
    surfer_count INTEGER NOT NULL,
    wave_count INTEGER NOT NULL,
    avg_wave_height REAL,
    max_wave_height REAL,
    wave_size_text TEXT,
    wind_text TEXT
);
CREATE INDEX IF NOT EXISTS idx_spot_snap_ts ON spot_snapshots(timestamp);
CREATE INDEX IF NOT EXISTS idx_spot_snap_name ON spot_snapshots(spot_name);

CREATE TABLE IF NOT EXISTS wave_rides (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    spot_name TEXT NOT NULL,
    tracker_id INTEGER,
    estimated_height_m REAL,
    duration_seconds REAL,
    max_speed REAL
);
CREATE INDEX IF NOT EXISTS idx_rides_spot ON wave_rides(spot_name);
CREATE INDEX IF NOT EXISTS idx_rides_ts ON wave_rides(timestamp);
"""


class Database:
    """SQLite database wrapper with thread-safe writes."""

    def __init__(self, db_path: str = "data/surfvision.db"):
        self.db_path = db_path
        self._write_lock = threading.Lock()

        # Ensure directory exists
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a connection (one per call, safe for multi-thread)."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        conn = self._get_conn()
        try:
            conn.executescript(SCHEMA_SQL)
            conn.commit()
            logger.info("Database schema initialized: %s", self.db_path)
        finally:
            conn.close()

    # --- Snapshots ---

    def insert_snapshot(self, snap: SnapshotRow) -> int:
        with self._write_lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """INSERT INTO snapshots
                       (timestamp, surfer_count, wave_count, avg_wave_height, max_wave_height, scene_description, scene_score)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (snap.timestamp, snap.surfer_count, snap.wave_count,
                     snap.avg_wave_height, snap.max_wave_height,
                     snap.scene_description, snap.scene_score),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    def get_snapshots(self, since: float, limit: int = 1000) -> list[dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM snapshots WHERE timestamp >= ? ORDER BY timestamp DESC LIMIT ?",
                (since, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # --- Events ---

    def insert_event(self, event: EventRow) -> int:
        with self._write_lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """INSERT INTO events
                       (timestamp, rule_name, condition_type, threshold, surfer_count, wave_height, actions_taken, frame_path, extra)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (event.timestamp, event.rule_name, event.condition_type,
                     event.threshold, event.surfer_count, event.wave_height,
                     event.actions_taken, event.frame_path, event.extra),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    def get_events(self, limit: int = 50, offset: int = 0) -> list[dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # --- Surfer Sessions ---

    def insert_session(self, session: SurferSessionRow) -> int:
        with self._write_lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """INSERT INTO surfer_sessions
                       (tracker_id, first_seen, last_seen, duration_seconds, avg_x, avg_y, zone)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (session.tracker_id, session.first_seen, session.last_seen,
                     session.duration_seconds, session.avg_x, session.avg_y, session.zone),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    # --- Zones ---

    def save_zone(self, zone: ZoneRow) -> int:
        with self._write_lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """INSERT OR REPLACE INTO zones (name, polygon, color, enabled)
                       VALUES (?, ?, ?, ?)""",
                    (zone.name, zone.polygon, zone.color, int(zone.enabled)),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    def get_zones(self) -> list[dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute("SELECT * FROM zones").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_zone(self, name: str) -> None:
        with self._write_lock:
            conn = self._get_conn()
            try:
                conn.execute("DELETE FROM zones WHERE name = ?", (name,))
                conn.commit()
            finally:
                conn.close()

    # --- Rules ---

    def save_rule(self, rule: RuleRow) -> int:
        with self._write_lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """INSERT OR REPLACE INTO rules
                       (name, condition_type, threshold, zone, cooldown_seconds, actions, enabled, last_fired)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (rule.name, rule.condition_type, rule.threshold, rule.zone,
                     rule.cooldown_seconds, rule.actions, int(rule.enabled), rule.last_fired),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    def get_rules(self) -> list[dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute("SELECT * FROM rules").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_rule(self, name: str) -> None:
        with self._write_lock:
            conn = self._get_conn()
            try:
                conn.execute("DELETE FROM rules WHERE name = ?", (name,))
                conn.commit()
            finally:
                conn.close()

    # --- Stats queries ---

    def get_surfer_count_series(self, since: float) -> list[dict]:
        """Get surfer count time series for charts."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT timestamp, surfer_count FROM snapshots WHERE timestamp >= ? ORDER BY timestamp",
                (since,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_wave_height_series(self, since: float) -> list[dict]:
        """Get wave height time series for charts."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT timestamp, avg_wave_height, max_wave_height
                   FROM snapshots WHERE timestamp >= ? ORDER BY timestamp""",
                (since,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # --- Spot Snapshots ---

    def insert_spot_snapshot(
        self, timestamp: float, spot_name: str, location: str,
        surfer_count: int, wave_count: int,
        avg_wave_height: float | None, max_wave_height: float | None,
        wave_size_text: str = "", wind_text: str = "",
    ) -> int:
        with self._write_lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """INSERT INTO spot_snapshots
                       (timestamp, spot_name, location, surfer_count, wave_count,
                        avg_wave_height, max_wave_height, wave_size_text, wind_text)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (timestamp, spot_name, location, surfer_count, wave_count,
                     avg_wave_height, max_wave_height, wave_size_text, wind_text),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    def get_spot_stats(self, spot_name: str | None = None, since: float = 0) -> list[dict]:
        conn = self._get_conn()
        try:
            if spot_name:
                rows = conn.execute(
                    """SELECT spot_name, COUNT(*) as readings,
                              AVG(surfer_count) as avg_surfers, MAX(surfer_count) as max_surfers,
                              AVG(max_wave_height) as avg_wave, MAX(max_wave_height) as max_wave
                       FROM spot_snapshots WHERE spot_name = ? AND timestamp >= ?
                       GROUP BY spot_name""",
                    (spot_name, since),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT spot_name, COUNT(*) as readings,
                              AVG(surfer_count) as avg_surfers, MAX(surfer_count) as max_surfers,
                              AVG(max_wave_height) as avg_wave, MAX(max_wave_height) as max_wave
                       FROM spot_snapshots WHERE timestamp >= ?
                       GROUP BY spot_name ORDER BY readings DESC""",
                    (since,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_unique_spots(self) -> list[str]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT DISTINCT spot_name FROM spot_snapshots ORDER BY spot_name"
            ).fetchall()
            return [r["spot_name"] for r in rows]
        finally:
            conn.close()

    # --- Wave Rides ---

    def insert_wave_ride(
        self, timestamp: float, spot_name: str, tracker_id: int,
        estimated_height_m: float, duration_seconds: float, max_speed: float,
    ) -> int:
        with self._write_lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """INSERT INTO wave_rides
                       (timestamp, spot_name, tracker_id, estimated_height_m, duration_seconds, max_speed)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (timestamp, spot_name, tracker_id, estimated_height_m, duration_seconds, max_speed),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    def get_wave_rides(self, spot_name: str | None = None, limit: int = 50) -> list[dict]:
        conn = self._get_conn()
        try:
            if spot_name:
                rows = conn.execute(
                    "SELECT * FROM wave_rides WHERE spot_name = ? ORDER BY timestamp DESC LIMIT ?",
                    (spot_name, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM wave_rides ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_hourly_surfer_avg(self, since: float) -> list[dict]:
        """Get average surfer count per hour."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT
                     CAST((timestamp / 3600) AS INTEGER) * 3600 AS hour_ts,
                     AVG(surfer_count) AS avg_count,
                     MAX(surfer_count) AS max_count
                   FROM snapshots WHERE timestamp >= ?
                   GROUP BY hour_ts ORDER BY hour_ts""",
                (since,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
