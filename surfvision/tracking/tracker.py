"""Multi-object tracking using supervision ByteTrack."""

import logging

import supervision as sv

logger = logging.getLogger(__name__)


class SurferTracker:
    """Assigns persistent IDs to detected surfers across frames.

    Wraps supervision.ByteTrack for consistent tracking.
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 60,
        minimum_consecutive_frames: int = 3,
        frame_rate: int = 2,
    ):
        self.byte_track = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_consecutive_frames=minimum_consecutive_frames,
            frame_rate=frame_rate,
        )

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Update tracker with new detections.

        Args:
            detections: Current frame detections from YOLO.

        Returns:
            Detections with tracker_id assigned to each detection.
        """
        tracked = self.byte_track.update_with_detections(detections)
        logger.debug(
            "Tracking: %d detections -> %d tracked", len(detections), len(tracked)
        )
        return tracked

    def get_active_count(self) -> int:
        """Return the number of currently active tracks."""
        # ByteTrack tracks include both confirmed and tentative
        return len([
            t for t in self.byte_track.tracked_stracks
            if t.is_activated
        ])

    def reset(self) -> None:
        """Reset all tracks."""
        self.byte_track.reset()
        logger.info("Tracker reset")
