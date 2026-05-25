"""Complex event pattern detection for surf conditions."""

import logging
import time
from collections import deque
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PatternEvent:
    """A detected pattern/event."""

    name: str
    timestamp: float
    description: str
    data: dict


class PatternAnalyzer:
    """Detects complex surf events from pipeline state history.

    Patterns detected:
    - Wave set: 3+ waves in sequence (within a time window)
    - Crowd surge: rapid increase in surfer count
    - Crowd decrease: rapid decrease (end of session/set)
    - Flat spell: no waves detected for extended period
    - Peak crowd: highest surfer count of the day
    """

    def __init__(
        self,
        set_window_seconds: float = 60.0,
        set_min_waves: int = 3,
        crowd_change_threshold: int = 3,
        crowd_change_window: float = 120.0,
        flat_spell_threshold: float = 300.0,
    ):
        self.set_window = set_window_seconds
        self.set_min_waves = set_min_waves
        self.crowd_change_threshold = crowd_change_threshold
        self.crowd_change_window = crowd_change_window
        self.flat_spell_threshold = flat_spell_threshold

        # History buffers
        self._wave_timestamps: deque[float] = deque(maxlen=100)
        self._surfer_counts: deque[tuple[float, int]] = deque(maxlen=500)
        self._last_wave_time: float = time.time()
        self._peak_surfer_count: int = 0
        self._last_events: dict[str, float] = {}  # pattern_name -> last_fired timestamp

    def _cooldown_ok(self, pattern_name: str, cooldown: float = 60.0) -> bool:
        """Check if enough time has passed since last event of this type."""
        last = self._last_events.get(pattern_name, 0)
        return (time.time() - last) >= cooldown

    def update(
        self,
        surfer_count: int,
        wave_count: int,
        wave_height: float,
        timestamp: float,
    ) -> list[PatternEvent]:
        """Update with current frame data and check for patterns.

        Returns list of newly detected pattern events.
        """
        events = []
        now = timestamp

        # Record wave activity
        if wave_count > 0:
            for _ in range(wave_count):
                self._wave_timestamps.append(now)
            self._last_wave_time = now

        # Record surfer count
        self._surfer_counts.append((now, surfer_count))

        # --- Pattern: Wave Set ---
        if self._cooldown_ok("wave_set", cooldown=120):
            recent_waves = [t for t in self._wave_timestamps if (now - t) <= self.set_window]
            if len(recent_waves) >= self.set_min_waves:
                events.append(PatternEvent(
                    name="wave_set",
                    timestamp=now,
                    description=f"Wave set detected: {len(recent_waves)} waves in {self.set_window}s",
                    data={"wave_count": len(recent_waves), "window": self.set_window},
                ))
                self._last_events["wave_set"] = now

        # --- Pattern: Flat Spell ---
        if self._cooldown_ok("flat_spell", cooldown=300):
            time_since_wave = now - self._last_wave_time
            if time_since_wave >= self.flat_spell_threshold:
                events.append(PatternEvent(
                    name="flat_spell",
                    timestamp=now,
                    description=f"Flat spell: no waves for {time_since_wave:.0f}s",
                    data={"seconds_without_waves": time_since_wave},
                ))
                self._last_events["flat_spell"] = now

        # --- Pattern: Crowd Surge / Decrease ---
        if len(self._surfer_counts) >= 2:
            old_counts = [
                c for t, c in self._surfer_counts
                if (now - t) >= self.crowd_change_window * 0.5
                and (now - t) <= self.crowd_change_window
            ]
            if old_counts:
                avg_old = sum(old_counts) / len(old_counts)
                change = surfer_count - avg_old

                if change >= self.crowd_change_threshold and self._cooldown_ok("crowd_surge", 180):
                    events.append(PatternEvent(
                        name="crowd_surge",
                        timestamp=now,
                        description=f"Crowd surge: +{change:.0f} surfers",
                        data={"change": change, "current": surfer_count},
                    ))
                    self._last_events["crowd_surge"] = now

                elif change <= -self.crowd_change_threshold and self._cooldown_ok("crowd_decrease", 180):
                    events.append(PatternEvent(
                        name="crowd_decrease",
                        timestamp=now,
                        description=f"Crowd decrease: {change:.0f} surfers",
                        data={"change": change, "current": surfer_count},
                    ))
                    self._last_events["crowd_decrease"] = now

        # --- Pattern: Peak Crowd ---
        if surfer_count > self._peak_surfer_count:
            self._peak_surfer_count = surfer_count
            if surfer_count >= 5 and self._cooldown_ok("peak_crowd", 600):
                events.append(PatternEvent(
                    name="peak_crowd",
                    timestamp=now,
                    description=f"New peak crowd: {surfer_count} surfers",
                    data={"count": surfer_count},
                ))
                self._last_events["peak_crowd"] = now

        return events

    def reset_daily(self) -> None:
        """Reset daily counters (call at midnight or on demand)."""
        self._peak_surfer_count = 0
        self._wave_timestamps.clear()
        self._surfer_counts.clear()
        self._last_events.clear()
