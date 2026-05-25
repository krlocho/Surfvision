"""Main processing pipeline orchestrator."""

import json
import logging
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv

from surfvision.capture.frame_buffer import FrameBuffer
from surfvision.detection.surfer_detector import SurferDetector
from surfvision.detection.wave_detector import WaveDetector
from surfvision.detection.scene_describer import SceneDescriber
from surfvision.detection.spot_detector import SpotDetector
from surfvision.tracking.tracker import SurferTracker
from surfvision.tracking.trajectory import TrajectoryManager
from surfvision.tracking.heatmap import HeatmapAccumulator
from surfvision.analysis.wave_height import WaveHeightEstimator
from surfvision.analysis.wave_ride_detector import WaveRideDetector
from surfvision.analysis.zones import ZoneManager
from surfvision.analysis.patterns import PatternAnalyzer
from surfvision.analysis.rules_engine import RulesEngine, PipelineState
from surfvision.actions.dispatcher import ActionDispatcher, EventContext
from surfvision.storage.database import Database
from surfvision.storage.models import SnapshotRow, SurferSessionRow

logger = logging.getLogger(__name__)


# Supervision annotators
BOX_ANNOTATOR = sv.BoxAnnotator(thickness=2)
LABEL_ANNOTATOR = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)
TRACE_ANNOTATOR = sv.TraceAnnotator(thickness=2, trace_length=60)


def _local_scene_es(n_people: int, zone_counts: dict, wave_count: int, max_height: float) -> str:
    """Descripción de la escena en español a partir de los datos del pipeline.

    No requiere ninguna API: sirve de respaldo cuando no hay clave de LLM configurada.
    """
    if n_people == 0:
        partes = ["Sin personas a la vista"]
    elif n_people <= 5:
        partes = [f"Poca afluencia: {n_people} personas"]
    elif n_people <= 15:
        partes = [f"Afluencia moderada: {n_people} personas"]
    elif n_people <= 30:
        partes = [f"Bastante gente: {n_people} personas"]
    else:
        partes = [f"Playa muy concurrida: {n_people} personas"]

    zc = zone_counts or {}
    agua = sum(c for z, c in zc.items() if any(k in z.lower() for k in ("agua", "mar", "baño", "bano")))
    peligro = sum(c for z, c in zc.items() if "peligro" in z.lower())
    if agua:
        partes.append(f"{agua} dentro del agua")
    if peligro:
        partes.append(f"⚠️ {peligro} en zona peligrosa")
    if wave_count:
        altura = f" (~{max_height:.1f} m)" if max_height else ""
        partes.append(f"{wave_count} olas detectadas{altura}")
    return ". ".join(partes) + "."


@dataclass
class PipelineSnapshot:
    """Current state snapshot for broadcasting to dashboard."""

    timestamp: float
    surfer_count: int
    wave_count: int
    max_wave_height: float
    avg_wave_height: float
    zone_counts: dict[str, int]
    has_waves: bool
    scene_description: str | None = None
    scene_quality: int = 0
    annotated_frame: np.ndarray | None = None
    events_fired: list[str] = field(default_factory=list)
    spot_name: str = ""
    spot_location: str = ""
    wave_size_text: str = ""
    active_rides: int = 0
    total_rides: int = 0
    surfer_boxes: list[dict] = field(default_factory=list)
    frame_size: tuple[int, int] = (0, 0)  # (width, height) of the source frame


class PipelineOrchestrator:
    """Orchestrates the full video analysis pipeline.

    Runs in a dedicated thread, pulling frames from the buffer,
    running detection -> tracking -> analysis -> rules -> actions.
    """

    def __init__(
        self,
        buffer: FrameBuffer,
        surfer_detector: SurferDetector,
        wave_detector: WaveDetector,
        tracker: SurferTracker,
        trajectory: TrajectoryManager,
        heatmap: HeatmapAccumulator,
        wave_height_estimator: WaveHeightEstimator,
        zone_manager: ZoneManager,
        pattern_analyzer: PatternAnalyzer,
        rules_engine: RulesEngine,
        dispatcher: ActionDispatcher,
        database: Database,
        scene_describer: SceneDescriber | None = None,
        spot_detector: SpotDetector | None = None,
        wave_ride_detector: WaveRideDetector | None = None,
        snapshot_interval: int = 10,
    ):
        self.buffer = buffer
        self.surfer_detector = surfer_detector
        # Segundo detector opcional (modo "2 modelos": personas COCO + surfistas surf_multi).
        # Lo setea main.py al aplicar el preset dual; None = desactivado.
        self.second_detector = None
        self.wave_detector = wave_detector
        self.tracker = tracker
        self.trajectory = trajectory
        self.heatmap = heatmap
        self.wave_height_estimator = wave_height_estimator
        self.zone_manager = zone_manager
        self.pattern_analyzer = pattern_analyzer
        self.rules_engine = rules_engine
        self.dispatcher = dispatcher
        self.database = database
        self.scene_describer = scene_describer
        self.spot_detector = spot_detector or SpotDetector()
        self.wave_ride_detector = wave_ride_detector or WaveRideDetector()
        self.snapshot_interval = snapshot_interval

        self._current_spot_name: str = ""
        self._current_spot_location: str = ""
        self._spot_snapshot_time: float = 0

        self._running = False
        self._thread: threading.Thread | None = None
        self._last_snapshot_time: float = 0
        self._last_wave_time: float = time.time()
        self._frame_count: int = 0

        # Latest state for dashboard access
        self.latest_snapshot: PipelineSnapshot | None = None
        self._snapshot_lock = threading.Lock()

        # WebSocket broadcast callback
        self._broadcast_callback: callable | None = None

        # Show overlays
        self.show_zones: bool = True
        self.show_trajectories: bool = True
        self.show_heatmap: bool = False
        self.show_boxes: bool = True
        self.show_wave_heights: bool = True

    def set_broadcast_callback(self, callback: callable) -> None:
        """Set a callback for broadcasting frames + state to WebSocket clients."""
        self._broadcast_callback = callback

    def _annotate_frame(
        self,
        frame: np.ndarray,
        surfer_dets: sv.Detections,
        wave_dets: sv.Detections,
        wave_estimates: list,
        zone_counts: dict[str, int],
    ) -> np.ndarray:
        """Create the annotated frame with all overlays."""
        annotated = frame.copy()

        # Heatmap overlay
        if self.show_heatmap:
            annotated = self.heatmap.apply_to_frame(annotated, alpha=0.3)

        # Zones
        if self.show_zones:
            annotated = self.zone_manager.draw_zones(annotated, zone_counts)

        # Surfer bounding boxes + labels
        if self.show_boxes and len(surfer_dets) > 0:
            labels = []
            for i in range(len(surfer_dets)):
                tid = surfer_dets.tracker_id[i] if surfer_dets.tracker_id is not None else "?"
                conf = surfer_dets.confidence[i] if surfer_dets.confidence is not None else 0
                labels.append(f"#{tid} {conf:.2f}")

            annotated = BOX_ANNOTATOR.annotate(scene=annotated, detections=surfer_dets)
            annotated = LABEL_ANNOTATOR.annotate(
                scene=annotated, detections=surfer_dets, labels=labels
            )

        # Trajectories
        if self.show_trajectories and surfer_dets.tracker_id is not None:
            annotated = TRACE_ANNOTATOR.annotate(scene=annotated, detections=surfer_dets)

        # Wave bounding boxes
        if self.show_boxes and len(wave_dets) > 0:
            wave_labels = []
            if wave_dets.confidence is not None:
                wave_labels = [f"wave {c:.2f}" for c in wave_dets.confidence]
            annotated = sv.BoxAnnotator(color=sv.Color.BLUE, thickness=2).annotate(
                scene=annotated, detections=wave_dets
            )

        # Wave height annotations
        if self.show_wave_heights and wave_estimates:
            for est in wave_estimates:
                bbox = est.wave_bbox
                x = int((bbox[0] + bbox[2]) / 2)
                y = int(bbox[1]) - 10
                cv2.putText(
                    annotated, f"{est.height_meters:.1f}m",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )

        # Info overlay
        info_y = 30
        scene = self.scene_describer.latest_report if self.scene_describer else None
        info_lines = [
            f"Surfers: {len(surfer_dets)} | Waves: {len(wave_dets)}",
        ]
        if wave_estimates:
            max_h = max(e.height_meters for e in wave_estimates)
            info_lines.append(f"Max wave: {max_h:.1f}m")
        if scene:
            info_lines.append(f"Quality: {scene.wave_quality}/10 | {scene.overall[:60]}")

        for line in info_lines:
            cv2.putText(
                annotated, line, (10, info_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
            info_y += 25

        return annotated

    def _process_frame(self, frame: np.ndarray, timestamp: float) -> PipelineSnapshot:
        """Process a single frame through the full pipeline."""
        frame_h, frame_w = frame.shape[:2]

        # Detection
        surfer_dets = self.surfer_detector.detect(frame)
        # Modo "2 modelos": fusiona surfistas (surf_multi) con las personas ANTES del tracker.
        # Así CUENTAN, se trackean y entran en zonas igual que las personas. class_id 1 = surfer.
        if self.second_detector is not None:
            try:
                surf = self.second_detector.detect(frame)
                if len(surf) > 0:
                    surf.class_id = np.ones(len(surf), dtype=int)
                    if len(surfer_dets) > 0:
                        surfer_dets.class_id = np.zeros(len(surfer_dets), dtype=int)
                    surfer_dets = sv.Detections.merge([surfer_dets, surf]).with_nms(
                        threshold=0.5, class_agnostic=True
                    )
            except Exception:
                logger.exception("Fusión del segundo detector (surfistas) falló")
        wave_dets = self.wave_detector.detect(frame)

        # Optical flow wave activity
        wave_activity = self.wave_detector.compute_wave_activity(frame)
        has_waves = self.wave_detector.has_waves(wave_dets, wave_activity)

        if has_waves:
            self._last_wave_time = timestamp

        # Tracking
        tracked_surfers = self.tracker.update(surfer_dets)

        # Trajectories
        self.trajectory.update(tracked_surfers, timestamp)

        # Heatmap
        self.heatmap.update(tracked_surfers, frame.shape)

        # Wave height estimation
        wave_estimates = self.wave_height_estimator.estimate(tracked_surfers, wave_dets)
        smoothed_height = self.wave_height_estimator.get_smoothed_height(wave_estimates)

        # Zone counting
        zone_counts = self.zone_manager.count_all(tracked_surfers, frame_w, frame_h)

        # Compute heights
        max_height = max((e.height_meters for e in wave_estimates), default=0.0)
        avg_height = (
            sum(e.height_meters for e in wave_estimates) / len(wave_estimates)
            if wave_estimates else 0.0
        )

        # Pattern analysis
        pattern_events = self.pattern_analyzer.update(
            surfer_count=len(tracked_surfers),
            wave_count=len(wave_dets),
            wave_height=max_height,
            timestamp=timestamp,
        )

        # Spot detection (OCR on Surfline overlay) — solo si tiene OCR disponible
        spot_info = None
        if self.spot_detector is not None and getattr(self.spot_detector, "enabled", True):
            spot_info = self.spot_detector.detect(frame)
            if spot_info:
                if spot_info.name != self._current_spot_name:
                    logger.info("Camera rotated: %s -> %s", self._current_spot_name or "start", spot_info.full_name)
                    self.tracker.reset()
                    self.heatmap.reset()
                    self._current_spot_name = spot_info.name
                    self._current_spot_location = spot_info.location

        # Wave ride detection
        new_rides = self.wave_ride_detector.update(
            tracked_surfers, timestamp, spot_name=self._current_spot_name
        )
        for ride in new_rides:
            self.database.insert_wave_ride(
                timestamp=ride.start_time,
                spot_name=ride.spot_name,
                tracker_id=ride.tracker_id,
                estimated_height_m=ride.estimated_height_m,
                duration_seconds=ride.duration,
                max_speed=ride.max_speed,
            )
            logger.info("Wave ride logged: #%d at %s, ~%.1fm", ride.tracker_id, ride.spot_name, ride.estimated_height_m)

        # Update scene describer with latest frame
        if self.scene_describer:
            self.scene_describer.update_frame(frame)

        # Build pipeline state for rules engine
        scene_report = self.scene_describer.latest_report if self.scene_describer else None
        # Si hay LLM con descripción, se usa; si no, descripción local en español.
        scene_desc = scene_report.overall if scene_report else _local_scene_es(
            len(tracked_surfers), zone_counts, len(wave_dets), max_height
        )
        state = PipelineState(
            timestamp=timestamp,
            surfer_count=len(tracked_surfers),
            wave_count=len(wave_dets),
            max_wave_height=max_height,
            avg_wave_height=avg_height,
            zone_counts=zone_counts,
            time_since_last_wave=timestamp - self._last_wave_time,
            scene_description=scene_desc,
            scene_score=scene_report.wave_quality if scene_report else 0.0,
            pattern_events=[pe.name for pe in pattern_events],
        )

        # Evaluate rules
        fired_rules = self.rules_engine.evaluate(state)

        # Annotate frame
        annotated = self._annotate_frame(
            frame, tracked_surfers, wave_dets, wave_estimates, zone_counts
        )

        # Dispatch actions for fired rules
        events_fired = []
        for rule in fired_rules:
            ctx = EventContext(
                rule_name=rule.name,
                condition_type=rule.condition_type,
                threshold=rule.threshold,
                timestamp=timestamp,
                frame=annotated,
                surfer_count=len(tracked_surfers),
                wave_height=max_height,
                zone_counts=zone_counts,
                scene_description=scene_desc,
                extra={"actions": rule.actions},
            )
            self.dispatcher.dispatch(rule.actions, ctx)
            events_fired.append(rule.name)

        # Clean up stale trajectories
        if tracked_surfers.tracker_id is not None:
            active_ids = set(int(x) for x in tracked_surfers.tracker_id)
        else:
            active_ids = set()
        stale_ids = self.trajectory.cleanup_stale(active_ids)

        # Finalize surfer sessions for stale tracks
        for stale_id in stale_ids:
            traj = self.trajectory.get_trajectory(stale_id)
            if traj and len(traj) >= 2:
                session = SurferSessionRow(
                    tracker_id=stale_id,
                    first_seen=traj[0].timestamp,
                    last_seen=traj[-1].timestamp,
                    duration_seconds=traj[-1].timestamp - traj[0].timestamp,
                    avg_x=sum(p.x for p in traj) / len(traj),
                    avg_y=sum(p.y for p in traj) / len(traj),
                )
                self.database.insert_session(session)

        # Log snapshot to DB (throttled)
        if (timestamp - self._last_snapshot_time) >= self.snapshot_interval:
            snap = SnapshotRow(
                timestamp=timestamp,
                surfer_count=len(tracked_surfers),
                wave_count=len(wave_dets),
                avg_wave_height=avg_height or None,
                max_wave_height=max_height or None,
                scene_description=scene_desc,
                scene_score=scene_report.wave_quality if scene_report else None,
            )
            self.database.insert_snapshot(snap)

            # Log per-spot snapshot
            if self._current_spot_name:
                self.database.insert_spot_snapshot(
                    timestamp=timestamp,
                    spot_name=self._current_spot_name,
                    location=self._current_spot_location,
                    surfer_count=len(tracked_surfers),
                    wave_count=len(wave_dets),
                    avg_wave_height=avg_height or None,
                    max_wave_height=max_height or None,
                    wave_size_text=spot_info.wave_size_text if spot_info else "",
                    wind_text=spot_info.wind_text if spot_info else "",
                )

            self._last_snapshot_time = timestamp

        # Build snapshot for dashboard
        ride_stats = self.wave_ride_detector.get_stats(self._current_spot_name)
        h, w = frame.shape[:2]
        boxes_payload: list[dict] = []
        if len(tracked_surfers) > 0:
            for i in range(len(tracked_surfers)):
                xyxy = tracked_surfers.xyxy[i]
                tid = int(tracked_surfers.tracker_id[i]) if tracked_surfers.tracker_id is not None else None
                cf = float(tracked_surfers.confidence[i]) if tracked_surfers.confidence is not None else None
                cls = int(tracked_surfers.class_id[i]) if tracked_surfers.class_id is not None else 0
                boxes_payload.append({
                    "x1": float(xyxy[0]), "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]), "y2": float(xyxy[3]),
                    "track_id": tid, "conf": cf,
                    "kind": "surfer" if cls == 1 else "persona",
                })
        snapshot = PipelineSnapshot(
            timestamp=timestamp,
            surfer_count=len(tracked_surfers),
            wave_count=len(wave_dets),
            max_wave_height=max_height,
            avg_wave_height=avg_height,
            zone_counts=zone_counts,
            has_waves=has_waves,
            scene_description=scene_desc,
            scene_quality=scene_report.wave_quality if scene_report else 0,
            annotated_frame=annotated,
            events_fired=events_fired,
            spot_name=self._current_spot_name,
            spot_location=self._current_spot_location,
            wave_size_text=spot_info.wave_size_text if spot_info else "",
            active_rides=self.wave_ride_detector.active_ride_count,
            total_rides=ride_stats.get("total_rides", 0),
            surfer_boxes=boxes_payload,
            frame_size=(w, h),
        )

        return snapshot

    def _process_loop(self) -> None:
        """Main processing loop."""
        logger.info("Pipeline processing loop started")

        while self._running:
            # Grab the freshest frame and drop any backlog, so boxes stay in
            # sync with the near-real-time displayed video.
            item = self.buffer.get_latest(timeout=5.0)
            if item is None:
                continue

            try:
                snapshot = self._process_frame(item.frame, item.timestamp)
                self._frame_count += 1

                with self._snapshot_lock:
                    self.latest_snapshot = snapshot

                # Broadcast to WebSocket clients
                if self._broadcast_callback and snapshot.annotated_frame is not None:
                    self._broadcast_callback(snapshot)

            except Exception:
                logger.exception("Error processing frame")

        logger.info("Pipeline processing loop stopped")

    def start(self) -> None:
        """Start the pipeline processing thread."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._process_loop,
            name="PipelineOrchestrator",
            daemon=True,
        )
        self._thread.start()
        logger.info("Pipeline orchestrator started")

    def stop(self) -> None:
        """Stop the pipeline."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=10)
        logger.info("Pipeline orchestrator stopped")

    def get_latest_snapshot(self) -> PipelineSnapshot | None:
        with self._snapshot_lock:
            return self.latest_snapshot

    @property
    def frames_processed(self) -> int:
        return self._frame_count
