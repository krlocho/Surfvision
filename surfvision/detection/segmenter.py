"""Segundo modelo: segmentación de la lámina de agua con SAM (FastSAM).

Demuestra el "uso combinado de varios modelos": además del detector YOLO de
personas, este módulo usa FastSAM (variante rápida de Segment Anything) para
segmentar la superficie del agua y proponer automáticamente un polígono que se
puede sembrar como zona de baño. La heurística para elegir "agua" entre todas las
máscaras es: máscara grande, en la mitad inferior del frame y de tono azulado.

Los imports y la descarga del modelo van protegidos: si FastSAM no está disponible
la funcionalidad se desactiva sin romper la app.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    from ultralytics import FastSAM
    _FASTSAM_AVAILABLE = True
except ImportError:
    _FASTSAM_AVAILABLE = False


class WaterSegmenter:
    """Segmenta el agua con FastSAM y devuelve un polígono normalizado."""

    def __init__(self, model_name: str = "FastSAM-s.pt", device: str = "cpu", imgsz: int = 1024):
        self.model_name = model_name
        self.device = device
        self.imgsz = imgsz
        self._model = None  # carga perezosa en el primer uso

    @property
    def available(self) -> bool:
        return _FASTSAM_AVAILABLE

    def _ensure_model(self) -> bool:
        if not _FASTSAM_AVAILABLE:
            return False
        if self._model is None:
            try:
                self._model = FastSAM(self.model_name)  # descarga los pesos si faltan
                logger.info("FastSAM cargado (%s) en %s", self.model_name, self.device)
            except Exception as e:
                logger.warning("No se pudo cargar FastSAM: %s", e)
                self._model = None
                return False
        return True

    def suggest_water_polygon(self, frame: np.ndarray, max_points: int = 12) -> list[list[float]] | None:
        """Devuelve un polígono [[x,y]...] normalizado (0-1) de la zona de agua, o None."""
        if frame is None or not self._ensure_model():
            return None

        h, w = frame.shape[:2]
        try:
            results = self._model(
                frame, device=self.device, retina_masks=True,
                imgsz=self.imgsz, conf=0.4, iou=0.9, verbose=False,
            )
        except Exception as e:
            logger.warning("FastSAM falló en la inferencia: %s", e)
            return None

        if not results or results[0].masks is None:
            return None

        masks = results[0].masks.data.cpu().numpy()  # [N, H, W] en 0/1
        b, g, r = frame[:, :, 0].astype(np.float32), frame[:, :, 1].astype(np.float32), frame[:, :, 2].astype(np.float32)

        best_score, best_mask = -1e9, None
        for m in masks:
            mask = m.astype(bool)
            area = int(mask.sum())
            if area < (h * w) * 0.02:  # descarta máscaras diminutas
                continue
            ys = np.nonzero(mask.any(axis=1))[0]
            cy = ys.mean() / h if len(ys) else 0.5            # centroide vertical (0 arriba)
            blueness = float(b[mask].mean() - r[mask].mean())  # agua suele ser más azul que roja
            area_frac = area / (h * w)
            # Puntúa: azul + grande + en la mitad inferior (cy alto)
            score = blueness + 40.0 * area_frac + 25.0 * cy
            if score > best_score:
                best_score, best_mask = score, mask

        if best_mask is None:
            return None

        mask_u8 = (best_mask.astype(np.uint8)) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)

        # Simplifica hasta tener un número manejable de vértices
        peri = cv2.arcLength(contour, True)
        approx = contour
        for eps_frac in (0.01, 0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(contour, eps_frac * peri, True)
            if len(approx) <= max_points:
                break
        if len(approx) < 3:
            return None

        return [[round(float(p[0][0]) / w, 4), round(float(p[0][1]) / h, 4)] for p in approx]
