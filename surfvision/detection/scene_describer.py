"""Multimodal LLM scene description using Gemini or Gemma."""

import base64
import io
import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SURF_PROMPT = """Analiza esta imagen de una cámara de playa/surf y responde EN ESPAÑOL de forma estructurada:

1. **Calidad** (1-10): valora las condiciones actuales
2. **Tamaño de las olas**: estima (p.ej. "0.5-1 m", "1-2 m", "plano")
3. **Afluencia**: ¿cuánta gente/surfistas se ve? (vacío/poca/moderada/lleno)
4. **Viento**: según pistas visuales (offshore/onshore/glassy/picado)
5. **Resumen**: una línea describiendo la situación de la playa

Sé conciso. Si la imagen no está clara o es de noche, dilo."""


@dataclass
class SceneReport:
    """Structured scene description from the LLM."""

    wave_quality: int  # 1-10
    wave_size: str
    crowd_level: str
    wind_conditions: str
    overall: str
    raw_text: str
    timestamp: float


class SceneDescriber:
    """Generates natural-language surf condition reports using a multimodal LLM.

    Supports Gemini (Google AI) as remote model.
    Runs on a timer (every N seconds) in its own thread.
    """

    def __init__(
        self,
        api_key: str = "",
        interval_seconds: int = 60,
        model_name: str = "gemini-1.5-flash",
    ):
        self.api_key = api_key
        self.interval = interval_seconds
        self.model_name = model_name

        self._running = False
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self.latest_report: SceneReport | None = None

        self._model = None
        if api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                self._model = genai.GenerativeModel(model_name)
                logger.info("Gemini scene describer initialized (%s)", model_name)
            except ImportError:
                logger.warning("google-generativeai not installed")
            except Exception:
                logger.exception("Failed to initialize Gemini")

    def update_frame(self, frame: np.ndarray) -> None:
        """Update the latest frame for analysis."""
        with self._frame_lock:
            self._latest_frame = frame.copy()

    def describe(self, frame: np.ndarray) -> SceneReport | None:
        """Generate a scene description for a single frame.

        Returns SceneReport or None if the API call fails.
        """
        if self._model is None:
            logger.debug("No LLM model configured")
            return None

        try:
            import google.generativeai as genai
            from PIL import Image

            # Convert BGR to RGB and to PIL Image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)

            # Resize for API efficiency
            pil_image.thumbnail((512, 512))

            response = self._model.generate_content([SURF_PROMPT, pil_image])
            text = response.text

            # Parse the response (basic extraction)
            report = self._parse_response(text)
            self.latest_report = report
            logger.info("Scene description updated: %s", report.overall[:80])
            return report

        except Exception:
            logger.exception("Scene description failed")
            return None

    def _parse_response(self, text: str) -> SceneReport:
        """Parse LLM response into structured SceneReport."""
        # Simple parsing - extract what we can
        wave_quality = 5
        wave_size = "unknown"
        crowd_level = "unknown"
        wind = "unknown"
        overall = text[:200] if text else "No description available"

        lines = text.lower().split("\n")
        for line in lines:
            if "wave quality" in line or "/10" in line:
                for word in line.split():
                    try:
                        num = int(word.strip("*:()./10"))
                        if 1 <= num <= 10:
                            wave_quality = num
                            break
                    except ValueError:
                        continue
            elif "wave size" in line:
                wave_size = line.split(":", 1)[-1].strip().strip("*")
            elif "crowd" in line:
                crowd_level = line.split(":", 1)[-1].strip().strip("*")
            elif "wind" in line:
                wind = line.split(":", 1)[-1].strip().strip("*")
            elif "overall" in line or "conditions" in line:
                overall = line.split(":", 1)[-1].strip().strip("*")

        return SceneReport(
            wave_quality=wave_quality,
            wave_size=wave_size,
            crowd_level=crowd_level,
            wind_conditions=wind,
            overall=overall,
            raw_text=text,
            timestamp=time.time(),
        )

    def _describe_loop(self) -> None:
        """Background loop that describes scenes at regular intervals."""
        while self._running:
            with self._frame_lock:
                frame = self._latest_frame.copy() if self._latest_frame is not None else None

            if frame is not None:
                self.describe(frame)

            # Wait for next interval
            for _ in range(self.interval):
                if not self._running:
                    break
                time.sleep(1)

    def start(self) -> None:
        """Start the background description thread."""
        if self._model is None:
            logger.info("Scene describer not started (no API key)")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._describe_loop,
            name="SceneDescriber",
            daemon=True,
        )
        self._thread.start()
        logger.info("Scene describer started (interval=%ds)", self.interval)

    def stop(self) -> None:
        """Stop the background thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=10)
        logger.info("Scene describer stopped")
