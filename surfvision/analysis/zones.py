"""Dynamic ROI zones for region-based surfer counting."""

import json
import logging

import cv2
import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)


class Zone:
    """A named polygonal region of interest."""

    def __init__(self, name: str, polygon: list[list[float]], color: str = "#00FF00", enabled: bool = True):
        """
        Args:
            name: Zone name (e.g., "lineup", "impact_zone").
            polygon: List of [x, y] normalized coordinates (0.0-1.0).
            color: Hex color for drawing.
            enabled: Whether the zone is active.
        """
        self.name = name
        self.polygon = polygon  # normalized coords
        self.color = color
        self.enabled = enabled
        self.id: int | None = None

    def get_pixel_polygon(self, frame_w: int, frame_h: int) -> np.ndarray:
        """Convert normalized polygon to pixel coordinates."""
        return np.array(
            [[int(p[0] * frame_w), int(p[1] * frame_h)] for p in self.polygon],
            dtype=np.int32,
        )

    def get_color_bgr(self) -> tuple[int, int, int]:
        """Convert hex color to BGR tuple."""
        hex_color = self.color.lstrip("#")
        r, g, b = int(hex_color[:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        return (b, g, r)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "polygon": self.polygon,
            "color": self.color,
            "enabled": self.enabled,
        }


class ZoneManager:
    """Manages ROI zones and provides region-based counting."""

    def __init__(self):
        self._zones: dict[str, Zone] = {}

    def add_zone(self, zone: Zone) -> None:
        self._zones[zone.name] = zone
        logger.info("Added zone: %s", zone.name)

    def remove_zone(self, name: str) -> None:
        if name in self._zones:
            del self._zones[name]
            logger.info("Removed zone: %s", name)

    def get_zone(self, name: str) -> Zone | None:
        return self._zones.get(name)

    def get_all_zones(self) -> list[Zone]:
        return list(self._zones.values())

    def is_inside(self, zone_name: str, point: tuple[float, float], frame_w: int, frame_h: int) -> bool:
        """Check if a point (pixels) is inside a named zone."""
        zone = self._zones.get(zone_name)
        if zone is None or not zone.enabled:
            return False

        polygon = zone.get_pixel_polygon(frame_w, frame_h)
        result = cv2.pointPolygonTest(polygon.astype(np.float32), point, False)
        return result >= 0

    def count_in_zone(
        self, zone_name: str, detections: sv.Detections, frame_w: int, frame_h: int
    ) -> int:
        """Count detections whose center falls inside a zone."""
        zone = self._zones.get(zone_name)
        if zone is None or not zone.enabled or len(detections) == 0:
            return 0

        polygon = zone.get_pixel_polygon(frame_w, frame_h)
        count = 0
        for bbox in detections.xyxy:
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            if cv2.pointPolygonTest(polygon.astype(np.float32), (cx, cy), False) >= 0:
                count += 1
        return count

    def count_all(
        self, detections: sv.Detections, frame_w: int, frame_h: int
    ) -> dict[str, int]:
        """Count detections in all enabled zones."""
        return {
            name: self.count_in_zone(name, detections, frame_w, frame_h)
            for name, zone in self._zones.items()
            if zone.enabled
        }

    def draw_zones(self, frame: np.ndarray, counts: dict[str, int] | None = None) -> np.ndarray:
        """Draw all enabled zones on the frame with optional counts."""
        frame_h, frame_w = frame.shape[:2]
        result = frame.copy()

        for name, zone in self._zones.items():
            if not zone.enabled:
                continue

            polygon = zone.get_pixel_polygon(frame_w, frame_h)
            color = zone.get_color_bgr()

            # Draw polygon outline
            cv2.polylines(result, [polygon], True, color, 2)

            # Semi-transparent fill
            overlay = result.copy()
            cv2.fillPoly(overlay, [polygon], color)
            cv2.addWeighted(overlay, 0.15, result, 0.85, 0, result)

            # Label
            centroid = polygon.mean(axis=0).astype(int)
            label = zone.name
            if counts and name in counts:
                label += f": {counts[name]}"
            cv2.putText(
                result, label, (centroid[0] - 30, centroid[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
            )

        return result

    def clear_zones(self) -> None:
        """Elimina todas las zonas en memoria (para cambiar de escenario)."""
        self._zones.clear()

    def create_beach_zones(self) -> None:
        """Zonas por defecto para el escenario de seguridad en playa.

        Son orientativas (bandas horizontales); el usuario las redibujará sobre
        el vídeo real con la herramienta de dibujo. Los nombres coinciden con los
        que usan las reglas de RulesEngine.create_beach_rules().
        """
        self.add_zone(Zone(
            name="zona_peligrosa",
            polygon=[[0.0, 0.25], [1.0, 0.25], [1.0, 0.45], [0.0, 0.45]],
            color="#FF3B30",  # rojo
        ))
        self.add_zone(Zone(
            name="zona_baño",
            polygon=[[0.05, 0.45], [0.95, 0.45], [0.95, 0.72], [0.05, 0.72]],
            color="#00C853",  # verde
        ))
        self.add_zone(Zone(
            name="orilla",
            polygon=[[0.0, 0.72], [1.0, 0.72], [1.0, 0.98], [0.0, 0.98]],
            color="#2979FF",  # azul
        ))

    def create_default_zones(self) -> None:
        """Create sensible default zones for a surf camera."""
        # These assume a typical surf cam angle
        self.add_zone(Zone(
            name="lineup",
            polygon=[[0.1, 0.2], [0.9, 0.2], [0.9, 0.5], [0.1, 0.5]],
            color="#00FF00",
        ))
        self.add_zone(Zone(
            name="impact_zone",
            polygon=[[0.1, 0.5], [0.9, 0.5], [0.9, 0.7], [0.1, 0.7]],
            color="#FF6600",
        ))
        self.add_zone(Zone(
            name="shore",
            polygon=[[0.1, 0.7], [0.9, 0.7], [0.9, 0.95], [0.1, 0.95]],
            color="#0066FF",
        ))
