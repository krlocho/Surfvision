"""Wave detection using YOLOv8 and optical flow fallback."""

import logging

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class WaveDetector:
    """Detects waves in video frames using a fine-tuned YOLOv8 model.

    Includes an optical flow fallback for when the YOLO model
    has low confidence (detects large coherent motion in water ROI).
    """

    def __init__(
        self,
        model: YOLO,
        confidence: float = 0.30,
    ):
        self.model = model
        self.confidence = confidence
        self._prev_gray: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Run wave detection on a single frame.

        Args:
            frame: BGR image as numpy array.

        Returns:
            supervision.Detections with wave bounding boxes.
        """
        results = self.model(
            frame,
            conf=self.confidence,
            verbose=False,
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        logger.debug("Detected %d waves", len(detections))
        return detections

    def compute_wave_activity(self, frame: np.ndarray) -> float:
        """Compute optical flow magnitude as a wave activity indicator.

        Returns a score 0.0-1.0 indicating wave activity level.
        Useful as a fallback when the YOLO wave model is uncertain.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Reset when the source resolution changes (rotating cam / stream switch /
        # loop reopen): Farneback asserts prev and next have identical size.
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return 0.0

        # Farneback dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

        self._prev_gray = gray

        # Compute flow magnitude
        magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])

        # Normalize: use the 95th percentile of magnitude as the "activity" score
        # Clamp to [0, 1] based on empirical thresholds
        p95 = np.percentile(magnitude, 95)
        activity = min(p95 / 20.0, 1.0)  # 20 pixels/frame = max activity

        return float(activity)

    def has_waves(
        self,
        detections: sv.Detections,
        optical_flow_activity: float = 0.0,
        detection_threshold: int = 1,
        flow_threshold: float = 0.3,
    ) -> bool:
        """Determine if there are currently waves.

        Combines YOLO detection count with optical flow activity.
        """
        if len(detections) >= detection_threshold:
            return True
        if optical_flow_activity >= flow_threshold:
            return True
        return False
