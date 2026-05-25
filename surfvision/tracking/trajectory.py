"""Per-surfer trajectory history for drawing paths and speed estimation."""

import logging
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryPoint:
    timestamp: float
    x: float  # center x (pixels)
    y: float  # center y (pixels)


class TrajectoryManager:
    """Stores position history for each tracked surfer.

    Used for:
    - Drawing trajectory lines on annotated frames
    - Speed estimation (pixels/second)
    - Detecting movement patterns (paddling out vs riding)
    """

    def __init__(self, max_history: int = 300):
        """
        Args:
            max_history: Max points per track (at 2 FPS, 300 = 2.5 minutes).
        """
        self.max_history = max_history
        self._trajectories: dict[int, deque[TrajectoryPoint]] = defaultdict(
            lambda: deque(maxlen=max_history)
        )

    def update(self, detections: sv.Detections, timestamp: float) -> None:
        """Add current positions to trajectory history.

        Args:
            detections: Tracked detections (must have tracker_id).
            timestamp: Current frame timestamp.
        """
        if detections.tracker_id is None:
            return

        for i, tracker_id in enumerate(detections.tracker_id):
            bbox = detections.xyxy[i]
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            self._trajectories[int(tracker_id)].append(
                TrajectoryPoint(timestamp=timestamp, x=center_x, y=center_y)
            )

    def get_trajectory(self, tracker_id: int) -> list[TrajectoryPoint]:
        """Get the trajectory history for a specific tracker ID."""
        return list(self._trajectories.get(tracker_id, []))

    def get_all_trajectories(self) -> dict[int, list[TrajectoryPoint]]:
        """Get all trajectories as a dict."""
        return {k: list(v) for k, v in self._trajectories.items()}

    def get_points_array(self, tracker_id: int) -> np.ndarray:
        """Get trajectory as Nx2 numpy array of (x, y) for drawing."""
        traj = self._trajectories.get(tracker_id, [])
        if not traj:
            return np.empty((0, 2), dtype=np.int32)
        return np.array([(int(p.x), int(p.y)) for p in traj], dtype=np.int32)

    def estimate_speed(self, tracker_id: int, window: int = 10) -> float:
        """Estimate speed in pixels/second over the last N points.

        Args:
            tracker_id: Track to estimate speed for.
            window: Number of recent points to use.

        Returns:
            Speed in pixels per second.
        """
        traj = self._trajectories.get(tracker_id, deque())
        if len(traj) < 2:
            return 0.0

        points = list(traj)[-window:]
        total_dist = 0.0
        for i in range(1, len(points)):
            dx = points[i].x - points[i - 1].x
            dy = points[i].y - points[i - 1].y
            total_dist += (dx**2 + dy**2) ** 0.5

        time_span = points[-1].timestamp - points[0].timestamp
        if time_span <= 0:
            return 0.0

        return total_dist / time_span

    def get_active_ids(self) -> set[int]:
        """Return set of all tracker IDs with stored trajectories."""
        return set(self._trajectories.keys())

    def cleanup_stale(self, active_ids: set[int]) -> list[int]:
        """Remove trajectories for IDs no longer being tracked.

        Returns list of removed tracker IDs (for session finalization).
        """
        stale = set(self._trajectories.keys()) - active_ids
        for tracker_id in stale:
            del self._trajectories[tracker_id]
        if stale:
            logger.debug("Cleaned up %d stale trajectories", len(stale))
        return list(stale)
