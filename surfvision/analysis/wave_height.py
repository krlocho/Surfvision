"""Wave height estimation using surfer bounding box as scale reference."""

import logging
from dataclasses import dataclass

import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)


@dataclass
class WaveEstimate:
    """Estimated wave height with metadata."""

    height_meters: float
    wave_bbox: np.ndarray  # [x1, y1, x2, y2]
    surfer_bbox: np.ndarray  # reference surfer used
    confidence: float
    surfer_posture: str  # "standing" or "sitting"


class WaveHeightEstimator:
    """Estimates wave height in meters using surfer as scale reference.

    Algorithm:
    1. For each wave bbox, find the nearest surfer bbox.
    2. Classify surfer posture by aspect ratio (standing ~1.75m, sitting ~0.9m).
    3. Compute pixel-to-meter scale from surfer bbox height.
    4. Apply scale to wave bbox height.
    5. Smooth with exponential moving average.
    """

    def __init__(
        self,
        reference_height_standing: float = 1.75,
        reference_height_sitting: float = 0.9,
        sitting_aspect_ratio: float = 0.6,
        ema_alpha: float = 0.3,
    ):
        self.ref_standing = reference_height_standing
        self.ref_sitting = reference_height_sitting
        self.sitting_ar = sitting_aspect_ratio
        self.ema_alpha = ema_alpha
        self._ema_height: float | None = None

    def _classify_posture(self, bbox: np.ndarray) -> tuple[str, float]:
        """Classify surfer posture from bounding box aspect ratio.

        Returns (posture_name, reference_height_meters).
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if h == 0:
            return "standing", self.ref_standing

        aspect_ratio = w / h
        if aspect_ratio > self.sitting_ar:
            return "sitting", self.ref_sitting
        else:
            return "standing", self.ref_standing

    def _find_nearest_surfer(
        self, wave_bbox: np.ndarray, surfer_bboxes: np.ndarray
    ) -> int | None:
        """Find the index of the nearest surfer to a wave bbox."""
        if len(surfer_bboxes) == 0:
            return None

        # Wave center
        wave_cx = (wave_bbox[0] + wave_bbox[2]) / 2
        wave_cy = (wave_bbox[1] + wave_bbox[3]) / 2

        # Surfer centers
        surfer_cx = (surfer_bboxes[:, 0] + surfer_bboxes[:, 2]) / 2
        surfer_cy = (surfer_bboxes[:, 1] + surfer_bboxes[:, 3]) / 2

        distances = np.sqrt((surfer_cx - wave_cx) ** 2 + (surfer_cy - wave_cy) ** 2)
        return int(np.argmin(distances))

    def estimate(
        self,
        surfer_detections: sv.Detections,
        wave_detections: sv.Detections,
    ) -> list[WaveEstimate]:
        """Estimate heights for all detected waves.

        Args:
            surfer_detections: Tracked surfer detections.
            wave_detections: Wave detections.

        Returns:
            List of WaveEstimate for each wave with a nearby surfer reference.
        """
        if len(wave_detections) == 0 or len(surfer_detections) == 0:
            return []

        estimates = []

        for i in range(len(wave_detections)):
            wave_bbox = wave_detections.xyxy[i]
            wave_h = wave_bbox[3] - wave_bbox[1]

            if wave_h <= 0:
                continue

            # Find nearest surfer
            idx = self._find_nearest_surfer(wave_bbox, surfer_detections.xyxy)
            if idx is None:
                continue

            surfer_bbox = surfer_detections.xyxy[idx]
            surfer_h = surfer_bbox[3] - surfer_bbox[1]

            if surfer_h <= 0:
                continue

            # Get reference height based on posture
            posture, ref_height = self._classify_posture(surfer_bbox)

            # Compute scale and estimate
            scale = ref_height / surfer_h
            height_m = wave_h * scale

            # Confidence based on surfer proximity and bbox sizes
            distance = np.sqrt(
                ((wave_bbox[0] + wave_bbox[2]) / 2 - (surfer_bbox[0] + surfer_bbox[2]) / 2) ** 2
                + ((wave_bbox[1] + wave_bbox[3]) / 2 - (surfer_bbox[1] + surfer_bbox[3]) / 2) ** 2
            )
            # Lower confidence for distant surfers
            max_distance = max(wave_h, surfer_h) * 5
            confidence = max(0.0, 1.0 - distance / max_distance) if max_distance > 0 else 0.0

            wave_conf = wave_detections.confidence[i] if wave_detections.confidence is not None else 0.5
            confidence *= wave_conf

            estimates.append(WaveEstimate(
                height_meters=round(height_m, 2),
                wave_bbox=wave_bbox,
                surfer_bbox=surfer_bbox,
                confidence=round(confidence, 3),
                surfer_posture=posture,
            ))

        return estimates

    def get_smoothed_height(self, estimates: list[WaveEstimate]) -> float:
        """Get EMA-smoothed wave height from latest estimates.

        Returns height in meters (0.0 if no estimates).
        """
        if not estimates:
            if self._ema_height is not None:
                # Decay towards 0 when no waves
                self._ema_height *= (1 - self.ema_alpha)
                if self._ema_height < 0.1:
                    self._ema_height = 0.0
            return self._ema_height or 0.0

        # Weighted average by confidence
        total_weight = sum(e.confidence for e in estimates)
        if total_weight == 0:
            return self._ema_height or 0.0

        current = sum(e.height_meters * e.confidence for e in estimates) / total_weight

        if self._ema_height is None:
            self._ema_height = current
        else:
            self._ema_height = self.ema_alpha * current + (1 - self.ema_alpha) * self._ema_height

        return round(self._ema_height, 2)
