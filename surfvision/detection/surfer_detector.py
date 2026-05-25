"""Surfer detection using YOLOv8 with SAHI for small object detection.

Uses a hybrid approach:
- Every frame: fast YOLO at 1280px (catches nearby surfers)
- Every Nth frame: SAHI sliced prediction (catches distant tiny surfers)
- Results are merged for best coverage
"""

import logging
import time

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

logger = logging.getLogger(__name__)

try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    SAHI_AVAILABLE = True
except ImportError:
    SAHI_AVAILABLE = False
    logger.warning("SAHI not installed. pip install sahi")


class SurferDetector:
    """Detects surfers using fast YOLO + periodic SAHI for tiny objects."""

    PERSON_CLASS_ID = 0
    SURFBOARD_CLASS_ID = 37

    def __init__(
        self,
        model: YOLO,
        confidence: float = 0.15,
        use_coco_fallback: bool = False,
        use_sahi: bool = True,
        sahi_every_n: int = 5,
        slice_size: int = 320,
        overlap_ratio: float = 0.25,
        device: str = "cpu",
        infer_imgsz: int = 1280,
        surfer_class_id: int | None = None,
    ):
        self.model = model
        self.confidence = confidence
        self.use_coco_fallback = use_coco_fallback
        self.use_sahi = use_sahi and SAHI_AVAILABLE
        self.sahi_every_n = sahi_every_n
        self.slice_size = slice_size
        self.overlap_ratio = overlap_ratio
        self.device = device
        self.infer_imgsz = infer_imgsz
        # If set, only return detections with this class_id. None = keep all classes.
        self.surfer_class_id = surfer_class_id

        self._frame_count = 0
        self._last_sahi_detections: sv.Detections | None = None

        self._sahi_model = None
        self._build_sahi_model()
        if self.use_sahi and self._sahi_model is not None:
            logger.info(
                "SAHI initialized (every %d frames, slice=%dpx, device=%s)",
                self.sahi_every_n, self.slice_size, self.device,
            )

    def _build_sahi_model(self) -> None:
        """(Re)build the SAHI AutoDetectionModel from current self.model."""
        self._sahi_model = None
        if not self.use_sahi:
            return
        model_path = getattr(self.model, "ckpt_path", None) or "yolov8s.pt"
        try:
            self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=model_path,
                confidence_threshold=self.confidence,
                device=self.device,
            )
        except Exception as e:
            logger.warning("SAHI build failed for %s: %s — disabling SAHI", model_path, e)
            self._sahi_model = None

    def update_model(
        self,
        new_model: YOLO,
        confidence: float | None = None,
        use_sahi: bool | None = None,
        sahi_every_n: int | None = None,
        slice_size: int | None = None,
        overlap_ratio: float | None = None,
        infer_imgsz: int | None = None,
        surfer_class_id: int | None = -1,  # -1 sentinel: no change. None = clear (no filter). int = filter to that class
    ) -> None:
        """Hot-swap the underlying YOLO model and rebuild SAHI accordingly."""
        self.model = new_model
        if confidence is not None:
            self.confidence = confidence
        if infer_imgsz is not None:
            self.infer_imgsz = infer_imgsz
        if sahi_every_n is not None:
            self.sahi_every_n = sahi_every_n
        if slice_size is not None:
            self.slice_size = slice_size
        if surfer_class_id != -1:
            self.surfer_class_id = surfer_class_id
        if overlap_ratio is not None:
            self.overlap_ratio = overlap_ratio
        if use_sahi is not None:
            self.use_sahi = use_sahi and SAHI_AVAILABLE

        # Reset per-frame state so SAHI cadence and cached detections restart
        self._frame_count = 0
        self._last_sahi_detections = None

        # Rebuild SAHI (path may have changed)
        self._build_sahi_model()
        new_path = getattr(new_model, "ckpt_path", "?")
        logger.info(
            "Model swapped → %s (conf=%.2f, imgsz=%d, sahi=%s)",
            new_path, self.confidence, self.infer_imgsz, self.use_sahi,
        )

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Run detection - fast YOLO every frame, SAHI periodically."""
        self._frame_count += 1

        # Always run fast YOLO at high resolution
        fast_dets = self._detect_fast(frame)

        # Periodically run SAHI for tiny surfers
        if self.use_sahi and self._sahi_model and (self._frame_count % self.sahi_every_n == 0):
            sahi_dets = self._detect_sahi(frame)
            self._last_sahi_detections = sahi_dets
            # Merge: add SAHI detections that don't overlap with fast detections
            merged = self._merge_detections(fast_dets, sahi_dets)
            logger.debug("Frame %d: fast=%d, SAHI=%d, merged=%d",
                         self._frame_count, len(fast_dets), len(sahi_dets), len(merged))
            return merged

        # Non-SAHI frames: use fast + cached SAHI if available
        if self._last_sahi_detections is not None and len(self._last_sahi_detections) > 0:
            return self._merge_detections(fast_dets, self._last_sahi_detections)

        return fast_dets

    def _detect_fast(self, frame: np.ndarray) -> sv.Detections:
        """Fast YOLO inference at full configured resolution."""
        results = self.model(
            frame, conf=self.confidence, imgsz=self.infer_imgsz, verbose=False, device=self.device,
        )[0]
        detections = sv.Detections.from_ultralytics(results)
        return self._filter_classes(detections)

    def _detect_sahi(self, frame: np.ndarray) -> sv.Detections:
        """SAHI sliced prediction for tiny objects."""
        result = get_sliced_prediction(
            frame,
            self._sahi_model,
            slice_height=self.slice_size,
            slice_width=self.slice_size,
            overlap_height_ratio=self.overlap_ratio,
            overlap_width_ratio=self.overlap_ratio,
            verbose=0,
        )

        if not result.object_prediction_list:
            return sv.Detections.empty()

        bboxes, confidences, class_ids = [], [], []
        for pred in result.object_prediction_list:
            bbox = pred.bbox
            bboxes.append([bbox.minx, bbox.miny, bbox.maxx, bbox.maxy])
            confidences.append(pred.score.value)
            class_ids.append(pred.category.id)

        if not bboxes:
            return sv.Detections.empty()

        dets = sv.Detections(
            xyxy=np.array(bboxes, dtype=np.float32),
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.array(class_ids, dtype=int),
        )
        # Aplica el MISMO filtro de clase que el path rápido (antes SAHI no lo hacía,
        # por lo que colaba clases ajenas —coches, barcos— o la clase ola en modo surf).
        return self._filter_classes(dets)

    def _filter_classes(self, detections: sv.Detections) -> sv.Detections:
        """Filter detections to relevant classes.

        - If `surfer_class_id` is set, keep only detections with that exact class_id.
        - Else if `use_coco_fallback`, keep COCO person/surfboard.
        - Else: keep everything.
        """
        if len(detections) == 0:
            return detections

        # Filtro por class_id explícito (modelos multi-clase entrenados)
        if self.surfer_class_id is not None:
            mask = detections.class_id == self.surfer_class_id
            dets = detections[mask]
            if len(dets) > 0:
                dets.class_id[:] = 0  # normaliza a 0 para tracking/visualización
            return dets

        if not self.use_coco_fallback:
            return detections

        mask = (detections.class_id == self.PERSON_CLASS_ID) | (detections.class_id == self.SURFBOARD_CLASS_ID)
        dets = detections[mask]
        if len(dets) > 0:
            dets.class_id[:] = self.PERSON_CLASS_ID
        return dets

    def _merge_detections(self, det1: sv.Detections, det2: sv.Detections) -> sv.Detections:
        """Merge two detection sets, removing overlapping boxes (IoU > 0.3)."""
        if len(det1) == 0:
            return det2
        if len(det2) == 0:
            return det1

        # For each det2 box, check if it overlaps with any det1 box
        new_bboxes, new_confs, new_cids = [], [], []

        for i in range(len(det2)):
            box2 = det2.xyxy[i]
            overlaps = False
            for j in range(len(det1)):
                box1 = det1.xyxy[j]
                iou = self._compute_iou(box1, box2)
                if iou > 0.3:
                    overlaps = True
                    break
            if not overlaps:
                new_bboxes.append(box2)
                new_confs.append(det2.confidence[i])
                new_cids.append(det2.class_id[i])

        if not new_bboxes:
            return det1

        merged_xyxy = np.vstack([det1.xyxy, np.array(new_bboxes)])
        merged_conf = np.concatenate([det1.confidence, np.array(new_confs)])
        merged_cid = np.concatenate([det1.class_id, np.array(new_cids)])

        return sv.Detections(
            xyxy=merged_xyxy.astype(np.float32),
            confidence=merged_conf.astype(np.float32),
            class_id=merged_cid.astype(int),
        )

    @staticmethod
    def _compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0
