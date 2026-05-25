"""Detect the current surf spot from Surfline's on-screen overlay text.

Surfline 24/7 streams rotate between cameras and show spot info
in the bottom-left corner:
  Line 1 (bold): Spot name (e.g., "Monuments")
  Line 2: Location (e.g., "Baja California Sur, Mexico")
  Line 3: Time | Wave size | Wind | Temperature
"""

import logging
import time
import re
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpotInfo:
    """Parsed spot information from Surfline overlay."""

    name: str
    location: str
    raw_texts: list[str]
    timestamp: float
    wave_size_text: str = ""  # e.g., "4-5ft"
    wind_text: str = ""  # e.g., "3mph Offshore"

    @property
    def full_name(self) -> str:
        """Spot name + location for unique identification."""
        if self.location:
            return f"{self.name} ({self.location})"
        return self.name


class SpotDetector:
    """Detects the current surf spot from Surfline's overlay using OCR.

    Crops the bottom-left region of the frame where Surfline places
    the spot name, then runs EasyOCR to extract the text.
    """

    def __init__(self, use_gpu: bool = False):
        self._reader = None
        self._use_gpu = use_gpu
        self._current_spot: SpotInfo | None = None
        self._last_ocr_time: float = 0
        self._ocr_interval: float = 5.0  # Run OCR every 5 seconds (not every frame)
        self._initialized = False
        # Probar import una sola vez para evitar log spam y latencia repetida
        try:
            import easyocr  # noqa: F401
            self.enabled = True
        except ImportError:
            self.enabled = False
            logger.warning("easyocr no instalado: spot detection desactivado (instalable con: pip install easyocr)")

    def _ensure_reader(self):
        """Lazy-load EasyOCR reader."""
        if self._reader is not None:
            return True
        if not self.enabled:
            return False
        try:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=self._use_gpu, verbose=False)
            self._initialized = True
            logger.info("EasyOCR reader initialized")
            return True
        except Exception:
            logger.exception("Failed to initialize EasyOCR")
            self.enabled = False
            return False

    def _crop_overlay_region(self, frame: np.ndarray) -> np.ndarray:
        """Crop the bottom-left region where Surfline shows spot info."""
        h, w = frame.shape[:2]
        # Surfline overlay is roughly bottom 18%, left 55% of frame
        y1 = int(h * 0.80)
        y2 = h
        x1 = 0
        x2 = int(w * 0.55)
        crop = frame[y1:y2, x1:x2]

        # Enhance contrast for better OCR
        # Convert to grayscale, apply CLAHE
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        return enhanced

    def _parse_spot_info(self, texts: list[tuple]) -> SpotInfo | None:
        """Parse OCR results into SpotInfo.

        Args:
            texts: List of (bbox, text, confidence) from EasyOCR.

        Returns:
            SpotInfo if a spot name was detected.
        """
        if not texts:
            return None

        # Sort by vertical position (top to bottom)
        sorted_texts = sorted(texts, key=lambda t: t[0][0][1])

        # Filter low-confidence results
        filtered = [(text, conf) for _, text, conf in sorted_texts if conf > 0.3 and len(text.strip()) > 1]

        if not filtered:
            return None

        raw = [t for t, _ in filtered]

        # First text with high confidence and no numbers is likely the spot name
        spot_name = ""
        location = ""
        wave_size = ""
        wind = ""

        for text, conf in filtered:
            text_clean = text.strip()
            # Spot name: typically the first line, no pipe separators, no numbers
            if not spot_name and conf > 0.4 and "|" not in text_clean:
                # Skip if it's clearly a data line (has ft, mph, etc.)
                if not re.search(r'\d+ft|\d+mph|°[CF]', text_clean, re.IGNORECASE):
                    spot_name = text_clean
                    continue

            # Location: second line, contains comma (city, country/state)
            if spot_name and not location and "," in text_clean:
                location = text_clean
                continue

            # Wave size: contains "ft" pattern
            ft_match = re.search(r'(\d+-?\d*)\s*ft', text_clean, re.IGNORECASE)
            if ft_match:
                wave_size = ft_match.group(0)

            # Wind: contains "mph"
            wind_match = re.search(r'(\d+)\s*mph\s*(\w+)?', text_clean, re.IGNORECASE)
            if wind_match:
                wind = wind_match.group(0)

        if not spot_name:
            return None

        return SpotInfo(
            name=spot_name,
            location=location,
            raw_texts=raw,
            timestamp=time.time(),
            wave_size_text=wave_size,
            wind_text=wind,
        )

    def detect(self, frame: np.ndarray, force: bool = False) -> SpotInfo | None:
        """Detect the current spot from a frame.

        Throttled to run OCR every N seconds to save CPU.

        Args:
            frame: Full BGR frame from the stream.
            force: Force OCR even if within throttle interval.

        Returns:
            SpotInfo if detected, or the cached current spot.
        """
        now = time.time()

        # Throttle OCR
        if not force and (now - self._last_ocr_time) < self._ocr_interval:
            return self._current_spot

        if not self._ensure_reader():
            return self._current_spot

        self._last_ocr_time = now

        try:
            crop = self._crop_overlay_region(frame)
            results = self._reader.readtext(crop)

            spot = self._parse_spot_info(results)

            if spot:
                # Check if the spot changed
                if self._current_spot is None or spot.name != self._current_spot.name:
                    logger.info(
                        "Spot changed: %s -> %s",
                        self._current_spot.name if self._current_spot else "None",
                        spot.full_name,
                    )
                self._current_spot = spot

        except Exception:
            logger.exception("OCR detection failed")

        return self._current_spot

    @property
    def current_spot(self) -> SpotInfo | None:
        return self._current_spot

    def spot_changed(self, new_spot: SpotInfo | None) -> bool:
        """Check if the spot has changed from the current one."""
        if new_spot is None or self._current_spot is None:
            return new_spot != self._current_spot
        return new_spot.name != self._current_spot.name
