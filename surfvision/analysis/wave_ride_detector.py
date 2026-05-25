"""Detect when a surfer catches and rides a wave.

A surfer catching a wave shows these characteristics:
1. Was relatively stationary (in the lineup, low speed)
2. Suddenly accelerates (wave pushes them)
3. Moves towards shore (positive Y direction in most camera angles)
4. Maintains high speed for several frames

At the moment of riding, we measure the wave height using
the surfer's bounding box as scale reference.
"""

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)


@dataclass
class WaveRide:
    """A detected wave ride event."""

    tracker_id: int
    start_time: float
    end_time: float | None
    estimated_height_m: float
    surfer_bbox_at_catch: np.ndarray  # bbox when wave was caught
    max_speed: float  # max speed during ride (px/s)
    spot_name: str = ""

    @property
    def duration(self) -> float:
        if self.end_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time


class WaveRideDetector:
    """Detects when surfers catch waves based on speed and trajectory analysis.

    Each tracked surfer has a state:
    - "waiting": low speed, in lineup area
    - "catching": speed just increased significantly
    - "riding": sustained high speed moving towards shore
    - "finished": speed dropped back down
    """

    # Speed thresholds (pixels/second at 2 FPS)
    IDLE_SPEED = 15.0  # below this = waiting in lineup
    CATCH_SPEED = 40.0  # above this = catching a wave
    RIDE_SPEED = 25.0  # sustained above this = riding

    # Surfer reference height for wave measurement
    SURFER_HEIGHT_M = 1.75
    SURFER_SITTING_HEIGHT_M = 0.9

    def __init__(
        self,
        speed_history_len: int = 20,
        catch_speed_threshold: float = 40.0,
        ride_min_frames: int = 3,
    ):
        self.catch_threshold = catch_speed_threshold
        self.ride_min_frames = ride_min_frames

        # Per-surfer state tracking
        self._speeds: dict[int, deque[float]] = defaultdict(
            lambda: deque(maxlen=speed_history_len)
        )
        self._positions: dict[int, deque[tuple[float, float, float]]] = defaultdict(
            lambda: deque(maxlen=speed_history_len)
        )
        self._states: dict[int, str] = {}  # tracker_id -> state
        self._ride_start: dict[int, float] = {}  # tracker_id -> start timestamp
        self._ride_frames: dict[int, int] = {}  # frames in current ride
        self._catch_bboxes: dict[int, np.ndarray] = {}

        # Completed rides
        self._active_rides: dict[int, WaveRide] = {}
        self._completed_rides: list[WaveRide] = []

    def update(
        self,
        detections: sv.Detections,
        timestamp: float,
        spot_name: str = "",
    ) -> list[WaveRide]:
        """Update with new tracked detections and detect wave rides.

        Returns list of newly completed wave rides this frame.
        """
        new_rides = []

        if detections.tracker_id is None:
            return new_rides

        active_ids = set()

        for i, tracker_id in enumerate(detections.tracker_id):
            tid = int(tracker_id)
            active_ids.add(tid)
            bbox = detections.xyxy[i]

            # Compute center and speed
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2

            positions = self._positions[tid]
            if positions:
                last_t, last_x, last_y = positions[-1]
                dt = timestamp - last_t
                if dt > 0:
                    dist = ((cx - last_x) ** 2 + (cy - last_y) ** 2) ** 0.5
                    speed = dist / dt
                else:
                    speed = 0.0
            else:
                speed = 0.0

            positions.append((timestamp, cx, cy))
            self._speeds[tid].append(speed)

            # State machine
            prev_state = self._states.get(tid, "waiting")
            avg_speed = sum(self._speeds[tid]) / max(len(self._speeds[tid]), 1)

            if prev_state == "waiting":
                if speed > self.catch_threshold:
                    self._states[tid] = "catching"
                    self._ride_start[tid] = timestamp
                    self._ride_frames[tid] = 0
                    self._catch_bboxes[tid] = bbox.copy()
                    logger.debug("Surfer #%d catching wave (speed=%.1f)", tid, speed)

            elif prev_state == "catching":
                self._ride_frames[tid] = self._ride_frames.get(tid, 0) + 1
                if avg_speed > self.RIDE_SPEED and self._ride_frames[tid] >= self.ride_min_frames:
                    # Confirmed ride - estimate wave height
                    self._states[tid] = "riding"
                    height_m = self._estimate_wave_height(self._catch_bboxes.get(tid, bbox))

                    ride = WaveRide(
                        tracker_id=tid,
                        start_time=self._ride_start.get(tid, timestamp),
                        end_time=None,
                        estimated_height_m=height_m,
                        surfer_bbox_at_catch=self._catch_bboxes.get(tid, bbox),
                        max_speed=max(self._speeds[tid]),
                        spot_name=spot_name,
                    )
                    self._active_rides[tid] = ride
                    logger.info(
                        "Surfer #%d riding wave! Height ~%.1fm at %s",
                        tid, height_m, spot_name or "unknown",
                    )

                elif speed < self.IDLE_SPEED:
                    # False alarm, went back to idle
                    self._states[tid] = "waiting"

            elif prev_state == "riding":
                if tid in self._active_rides:
                    self._active_rides[tid].max_speed = max(
                        self._active_rides[tid].max_speed, speed
                    )

                if avg_speed < self.IDLE_SPEED:
                    # Ride finished
                    self._states[tid] = "waiting"
                    if tid in self._active_rides:
                        ride = self._active_rides.pop(tid)
                        ride.end_time = timestamp
                        self._completed_rides.append(ride)
                        new_rides.append(ride)
                        logger.info(
                            "Surfer #%d finished ride: %.1fm wave, %.1fs duration",
                            tid, ride.estimated_height_m, ride.duration,
                        )

        # Clean up stale surfers
        stale_ids = set(self._states.keys()) - active_ids
        for tid in stale_ids:
            if tid in self._active_rides:
                ride = self._active_rides.pop(tid)
                ride.end_time = timestamp
                self._completed_rides.append(ride)
                new_rides.append(ride)
            self._states.pop(tid, None)
            self._speeds.pop(tid, None)
            self._positions.pop(tid, None)

        return new_rides

    def _estimate_wave_height(self, surfer_bbox: np.ndarray) -> float:
        """Estimate wave height from surfer bbox at moment of catching.

        Uses surfer height as reference: standing ~1.75m, sitting ~0.9m.
        Wave face is approximately 2-3x the surfer's visible height in a
        typical catching position.
        """
        bbox_h = surfer_bbox[3] - surfer_bbox[1]
        bbox_w = surfer_bbox[2] - surfer_bbox[0]

        if bbox_h <= 0:
            return 0.0

        # Aspect ratio to determine posture
        ar = bbox_w / bbox_h
        if ar > 0.6:
            ref_height = self.SURFER_SITTING_HEIGHT_M
        else:
            ref_height = self.SURFER_HEIGHT_M

        # Scale factor: pixels to meters
        scale = ref_height / bbox_h

        # The wave the surfer catches is typically 1.5-2.5x the surfer's
        # visible height when they're in the catching position
        # We use 2x as a reasonable estimate
        estimated_wave_pixels = bbox_h * 2.0
        height_m = estimated_wave_pixels * scale

        return round(height_m, 2)

    @property
    def active_ride_count(self) -> int:
        return len(self._active_rides)

    def get_rides_for_spot(self, spot_name: str) -> list[WaveRide]:
        return [r for r in self._completed_rides if r.spot_name == spot_name]

    def get_all_rides(self) -> list[WaveRide]:
        return list(self._completed_rides)

    def get_stats(self, spot_name: str = "") -> dict:
        """Get wave ride statistics."""
        rides = self.get_rides_for_spot(spot_name) if spot_name else self._completed_rides
        if not rides:
            return {"total_rides": 0, "avg_height": 0, "max_height": 0, "avg_duration": 0}

        heights = [r.estimated_height_m for r in rides]
        durations = [r.duration for r in rides if r.end_time]

        return {
            "total_rides": len(rides),
            "avg_height": round(sum(heights) / len(heights), 2),
            "max_height": round(max(heights), 2),
            "avg_duration": round(sum(durations) / len(durations), 1) if durations else 0,
        }
