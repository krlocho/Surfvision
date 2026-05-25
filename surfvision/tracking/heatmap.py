"""Activity heatmap accumulator for surfer positions."""

import cv2
import numpy as np
import supervision as sv


class HeatmapAccumulator:
    """Accumulates surfer center positions into a 2D heatmap.

    The heatmap shows zones with the most surfer activity over time.
    """

    def __init__(self, width: int = 640, height: int = 360, decay: float = 0.998):
        """
        Args:
            width: Heatmap resolution width.
            height: Heatmap resolution height.
            decay: Per-frame decay factor (0.998 = slow fade, 0.99 = faster fade).
        """
        self.width = width
        self.height = height
        self.decay = decay
        self._heatmap = np.zeros((height, width), dtype=np.float32)

    def update(self, detections: sv.Detections, frame_shape: tuple) -> None:
        """Add detection positions to the heatmap.

        Args:
            detections: Current tracked detections.
            frame_shape: (height, width) of the original frame for coordinate scaling.
        """
        frame_h, frame_w = frame_shape[:2]

        # Apply decay to existing values
        self._heatmap *= self.decay

        if len(detections) == 0:
            return

        # Scale detection centers to heatmap resolution
        for bbox in detections.xyxy:
            cx = (bbox[0] + bbox[2]) / 2 / frame_w * self.width
            cy = (bbox[1] + bbox[3]) / 2 / frame_h * self.height
            cx = int(np.clip(cx, 0, self.width - 1))
            cy = int(np.clip(cy, 0, self.height - 1))

            # Add gaussian blob around center
            cv2.circle(self._heatmap, (cx, cy), 8, 1.0, -1)

    def get_overlay(self, frame_shape: tuple, alpha: float = 0.4) -> np.ndarray:
        """Generate a colored heatmap overlay sized to the frame.

        Args:
            frame_shape: (height, width) of the target frame.
            alpha: Opacity of the heatmap overlay.

        Returns:
            BGR image (same size as frame) with heatmap coloring.
        """
        # Normalize to 0-255
        if self._heatmap.max() > 0:
            normalized = (self._heatmap / self._heatmap.max() * 255).astype(np.uint8)
        else:
            normalized = np.zeros((self.height, self.width), dtype=np.uint8)

        # Apply Gaussian blur for smoothing
        normalized = cv2.GaussianBlur(normalized, (15, 15), 0)

        # Apply colormap
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

        # Resize to frame size
        frame_h, frame_w = frame_shape[:2]
        overlay = cv2.resize(colored, (frame_w, frame_h))

        # Make areas with no data transparent (black)
        mask = cv2.resize(normalized, (frame_w, frame_h))
        overlay[mask < 5] = 0

        return overlay

    def apply_to_frame(
        self, frame: np.ndarray, alpha: float = 0.4
    ) -> np.ndarray:
        """Apply heatmap overlay directly onto a frame.

        Args:
            frame: BGR image to overlay onto.
            alpha: Opacity of the heatmap.

        Returns:
            Frame with heatmap overlay.
        """
        overlay = self.get_overlay(frame.shape, alpha)
        mask = overlay.sum(axis=2) > 0
        result = frame.copy()
        result[mask] = cv2.addWeighted(
            frame[mask], 1 - alpha, overlay[mask], alpha, 0
        )
        return result

    def reset(self) -> None:
        """Reset the heatmap to zeros."""
        self._heatmap = np.zeros((self.height, self.width), dtype=np.float32)

    def get_raw(self) -> np.ndarray:
        """Get the raw heatmap array."""
        return self._heatmap.copy()
