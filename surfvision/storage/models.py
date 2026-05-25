"""Data models for database rows."""

from dataclasses import dataclass, field


@dataclass
class SnapshotRow:
    timestamp: float
    surfer_count: int
    wave_count: int
    avg_wave_height: float | None = None
    max_wave_height: float | None = None
    scene_description: str | None = None
    scene_score: float | None = None
    id: int | None = None


@dataclass
class EventRow:
    timestamp: float
    rule_name: str
    condition_type: str
    threshold: float | None = None
    surfer_count: int | None = None
    wave_height: float | None = None
    actions_taken: str | None = None  # JSON string
    frame_path: str | None = None
    extra: str | None = None  # JSON string
    id: int | None = None


@dataclass
class SurferSessionRow:
    tracker_id: int
    first_seen: float
    last_seen: float
    duration_seconds: float | None = None
    avg_x: float | None = None
    avg_y: float | None = None
    zone: str | None = None
    id: int | None = None


@dataclass
class ZoneRow:
    name: str
    polygon: str  # JSON string
    color: str = "#00FF00"
    enabled: bool = True
    id: int | None = None


@dataclass
class RuleRow:
    name: str
    condition_type: str
    threshold: float
    zone: str | None = None
    cooldown_seconds: int = 300
    actions: str = "[]"  # JSON string
    enabled: bool = True
    last_fired: float | None = None
    id: int | None = None
