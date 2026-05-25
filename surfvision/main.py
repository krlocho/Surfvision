"""SurfVision AI - FastAPI application entrypoint."""

import asyncio
import json
import logging
import os
import time

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse

from surfvision.config import AppConfig
from surfvision.capture.frame_buffer import FrameBuffer
from surfvision.capture.stream import StreamCapture
from surfvision.detection.model_manager import ModelManager
from surfvision.detection.surfer_detector import SurferDetector
from surfvision.detection.wave_detector import WaveDetector
from surfvision.detection.scene_describer import SceneDescriber
from surfvision.detection.segmenter import WaterSegmenter
from surfvision.tracking.tracker import SurferTracker
from surfvision.tracking.trajectory import TrajectoryManager
from surfvision.tracking.heatmap import HeatmapAccumulator
from surfvision.analysis.wave_height import WaveHeightEstimator
from surfvision.analysis.zones import ZoneManager
from surfvision.analysis.patterns import PatternAnalyzer
from surfvision.analysis.rules_engine import RulesEngine
from surfvision.actions.dispatcher import ActionDispatcher
from surfvision.actions.screenshot_action import ScreenshotAction
from surfvision.actions.csv_action import CsvAction
from surfvision.actions.db_action import DbLogAction
from surfvision.actions.telegram_action import TelegramAction
from surfvision.actions.email_action import EmailAction
from surfvision.actions.tts_action import TTSAction
from surfvision.actions.calendar_action import CalendarAction
from surfvision.actions.sheets_action import SheetsAction
from surfvision.storage.database import Database
from surfvision.pipeline.orchestrator import PipelineOrchestrator
from surfvision.bot.telegram_bot import SurfVisionBot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Load config
config = AppConfig()

# Initialize all components
db = Database(config.db_path)
buffer = FrameBuffer(maxlen=config.frame_buffer_size)
stream = StreamCapture(config.youtube_url, buffer, config.target_fps)

# Models - use custom if available, otherwise fall back to COCO pretrained
model_manager = ModelManager(config.device)

def _is_custom_path(path: str) -> bool:
    """Custom = file exists AND lives in a directory (not bare 'yolov8X.pt')."""
    return os.path.exists(path) and os.path.dirname(path) != ""


surfer_has_custom = _is_custom_path(config.surfer_model_path)
wave_has_custom = _is_custom_path(config.wave_model_path)

surfer_model_path = config.surfer_model_path
wave_model_path = config.wave_model_path

surfer_model = model_manager.load("surfer", surfer_model_path)
wave_model = model_manager.load("wave", wave_model_path)

surfer_detector = SurferDetector(
    surfer_model,
    confidence=config.surfer_confidence,
    use_coco_fallback=not surfer_has_custom,
    use_sahi=config.sahi_enabled,
    sahi_every_n=config.sahi_every_n,
    slice_size=config.sahi_slice_size,
    overlap_ratio=config.sahi_overlap,
    device=model_manager.device,
    infer_imgsz=config.surfer_infer_imgsz,
)
wave_detector = WaveDetector(wave_model, config.wave_confidence)

logger.info("Surfer detector: model=%s, SAHI=every 5 frames", surfer_model_path)
if not surfer_has_custom:
    logger.warning("Using COCO fallback for surfer detection")
if not wave_has_custom:
    logger.warning("Using COCO fallback + optical flow for wave detection")

# Tracking
tracker = SurferTracker(
    track_activation_threshold=config.track_activation_threshold,
    lost_track_buffer=config.lost_track_buffer,
    minimum_consecutive_frames=config.minimum_consecutive_frames,
    frame_rate=config.target_fps,
)
trajectory = TrajectoryManager()
heatmap = HeatmapAccumulator()

# Analysis
wave_height_estimator = WaveHeightEstimator(
    reference_height_standing=config.surfer_reference_height_m,
    reference_height_sitting=config.surfer_sitting_height_m,
    sitting_aspect_ratio=config.sitting_aspect_ratio_threshold,
    ema_alpha=config.ema_alpha,
)
zone_manager = ZoneManager()
# Sin zonas por defecto: el usuario las dibuja (o usa "Segmentar agua" con SAM).
pattern_analyzer = PatternAnalyzer()
rules_engine = RulesEngine()
# Sin reglas por defecto: las reglas de aviso se crean al marcar una zona como peligrosa.

# Segundo modelo: FastSAM para segmentar el agua y proponer zona de baño
water_segmenter = WaterSegmenter(device=model_manager.device)

# Scene describer
scene_describer = SceneDescriber(
    api_key=config.gemini_api_key,
    interval_seconds=config.scene_description_interval,
)

# Actions
dispatcher = ActionDispatcher()
dispatcher.register("screenshot", ScreenshotAction())
dispatcher.register("csv", CsvAction())
dispatcher.register("db_log", DbLogAction(db))
dispatcher.register("tts", TTSAction())
dispatcher.register(
    "telegram",
    TelegramAction(config.telegram_bot_token, config.telegram_chat_id),
)
dispatcher.register(
    "email",
    EmailAction(
        config.smtp_host, config.smtp_port,
        config.smtp_user, config.smtp_password,
        [e.strip() for e in config.email_recipients.split(",") if e.strip()],
    ),
)
dispatcher.register(
    "calendar",
    CalendarAction(config.google_calendar_id, config.google_token_path),
)
dispatcher.register("sheets", SheetsAction(config.google_sheets_webhook_url))

# Pipeline
pipeline = PipelineOrchestrator(
    buffer=buffer,
    surfer_detector=surfer_detector,
    wave_detector=wave_detector,
    tracker=tracker,
    trajectory=trajectory,
    heatmap=heatmap,
    wave_height_estimator=wave_height_estimator,
    zone_manager=zone_manager,
    pattern_analyzer=pattern_analyzer,
    rules_engine=rules_engine,
    dispatcher=dispatcher,
    database=db,
    scene_describer=scene_describer,
    snapshot_interval=config.snapshot_interval_seconds,
)

# Store the latest JPEG frame and state for serving via REST
import threading as _th
_latest_frame_bytes: bytes | None = None
_latest_state: dict | None = None
_frame_lock = _th.Lock()

_event_loop: asyncio.AbstractEventLoop | None = None
ws_clients: set[WebSocket] = set()


async def broadcast_snapshot(snapshot):
    """Broadcast pipeline snapshot to all connected WebSocket clients."""
    if not ws_clients:
        return

    state_json = json.dumps({
        "type": "state",
        "timestamp": float(snapshot.timestamp),
        "surfer_count": int(snapshot.surfer_count),
        "wave_count": int(snapshot.wave_count),
        "max_wave_height": float(snapshot.max_wave_height),
        "avg_wave_height": float(snapshot.avg_wave_height),
        "zone_counts": {k: int(v) for k, v in snapshot.zone_counts.items()},
        "has_waves": bool(snapshot.has_waves),
        "scene_description": snapshot.scene_description,
        "scene_quality": int(snapshot.scene_quality),
        "events_fired": list(snapshot.events_fired),
        "spot_name": str(snapshot.spot_name),
        "spot_location": str(snapshot.spot_location),
        "wave_size_text": str(snapshot.wave_size_text),
        "active_rides": int(snapshot.active_rides),
        "total_rides": int(snapshot.total_rides),
        "surfer_boxes": list(snapshot.surfer_boxes),
        "frame_size": list(snapshot.frame_size),
    })

    disconnected = set()
    for ws in ws_clients:
        try:
            await ws.send_text(state_json)
        except Exception:
            disconnected.add(ws)
    ws_clients -= disconnected


def sync_broadcast(snapshot):
    """Sync callback from pipeline thread - caches frame + schedules WS broadcast."""
    global _latest_frame_bytes, _latest_state

    # Cache the JPEG frame for the REST endpoint
    if snapshot.annotated_frame is not None:
        _, encoded = cv2.imencode(".jpg", snapshot.annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        with _frame_lock:
            _latest_frame_bytes = encoded.tobytes()

    _latest_state = {
        "timestamp": float(snapshot.timestamp),
        "surfer_count": int(snapshot.surfer_count),
        "wave_count": int(snapshot.wave_count),
        "max_wave_height": float(snapshot.max_wave_height),
        "avg_wave_height": float(snapshot.avg_wave_height),
        "zone_counts": {k: int(v) for k, v in snapshot.zone_counts.items()},
        "has_waves": bool(snapshot.has_waves),
        "scene_description": snapshot.scene_description,
        "scene_quality": int(snapshot.scene_quality),
        "events_fired": list(snapshot.events_fired),
        "spot_name": str(snapshot.spot_name),
        "spot_location": str(snapshot.spot_location),
        "wave_size_text": str(snapshot.wave_size_text),
        "active_rides": int(snapshot.active_rides),
        "total_rides": int(snapshot.total_rides),
        "surfer_boxes": list(snapshot.surfer_boxes),
        "frame_size": list(snapshot.frame_size),
    }

    # Schedule WS broadcast on the event loop
    if _event_loop is not None and ws_clients:
        asyncio.run_coroutine_threadsafe(broadcast_snapshot(snapshot), _event_loop)


pipeline.set_broadcast_callback(sync_broadcast)

# Telegram bot (control/consultas: /agua, /crowd, /status, /snap...). Se inicia si hay token.
telegram_bot = SurfVisionBot(config.telegram_bot_token, config.telegram_chat_id)
telegram_bot.pipeline = pipeline
telegram_bot.database = db
telegram_bot.rules_engine = rules_engine
telegram_bot.dispatcher = dispatcher
telegram_bot.scene_describer = scene_describer
telegram_bot.heatmap = heatmap
telegram_bot.stream = stream

# FastAPI app
app = FastAPI(title="Vigía de Playa (SurfVision)", version="0.2.0")

# Static files and templates
dashboard_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard")
app.mount("/static", StaticFiles(directory=os.path.join(dashboard_dir, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(dashboard_dir, "templates"))


# --- Lifecycle ---

@app.on_event("startup")
async def startup():
    global _event_loop
    _event_loop = asyncio.get_event_loop()
    stream.start()
    pipeline.start()
    scene_describer.start()
    telegram_bot.start()
    logger.info("SurfVision AI started - Dashboard at http://%s:%d", config.host, config.port)


@app.on_event("shutdown")
async def shutdown():
    pipeline.stop()
    stream.stop()
    scene_describer.stop()
    telegram_bot.stop()
    dispatcher.shutdown()
    logger.info("SurfVision AI stopped")


# --- WebSocket ---

@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket):
    await ws.accept()
    ws_clients.add(ws)
    logger.info("WebSocket client connected (%d total)", len(ws_clients))
    try:
        while True:
            data = await ws.receive_text()
            if data.startswith("toggle:"):
                toggle = data.split(":", 1)[1]
                if toggle == "zones":
                    pipeline.show_zones = not pipeline.show_zones
                elif toggle == "trajectories":
                    pipeline.show_trajectories = not pipeline.show_trajectories
                elif toggle == "heatmap":
                    pipeline.show_heatmap = not pipeline.show_heatmap
                elif toggle == "boxes":
                    pipeline.show_boxes = not pipeline.show_boxes
    except WebSocketDisconnect:
        ws_clients.discard(ws)
        logger.info("WebSocket client disconnected (%d remaining)", len(ws_clients))


# --- REST endpoints for frame + state (polling fallback) ---

from fastapi.responses import Response, StreamingResponse

@app.get("/api/frame.jpg")
async def get_latest_frame():
    """Return the latest annotated frame as JPEG (low-rate, with overlays burned in)."""
    with _frame_lock:
        fb = _latest_frame_bytes
    if fb is None:
        return Response(content=b"", status_code=204)
    return Response(content=fb, media_type="image/jpeg")


@app.get("/api/raw-frame.jpg")
async def get_raw_frame():
    """Return the latest raw frame as JPEG (high-rate, no overlays). Use with /api/state for boxes."""
    frame = stream.get_latest_raw_frame()
    if frame is None:
        return Response(content=b"", status_code=204)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return Response(content=b"", status_code=204)
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@app.get("/api/stream.mjpg")
async def stream_mjpg(width: int = 960, quality: int = 70, fps: int = 20, hm: int = 0):
    """MJPEG stream of raw frames over a single long-lived connection.

    Avoids the per-frame HTTP round-trip that makes individual-JPEG polling
    laggy through the RunPod proxy. Downscaled + lower quality to keep the
    bandwidth low enough to sustain a smooth rate remotely. Boxes are drawn
    client-side as a separate overlay (fed by /api/state or WS), so this
    stays a clean raw video feed.
    """
    boundary = "frame"
    interval = 1.0 / max(1, min(fps, 30))
    enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(30, min(quality, 95))]

    async def gen():
        loop = asyncio.get_event_loop()
        placeholder = None
        while True:
            frame = stream.get_latest_raw_frame()
            if frame is None:
                # Sin señal (stream abriendo o fallido): cartel en vez de imagen colapsada.
                if placeholder is None:
                    import numpy as _np
                    placeholder = _np.full((360, 640, 3), 28, _np.uint8)
                    cv2.putText(placeholder, "Conectando con la camara...", (45, 190),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (210, 210, 210), 2)
                ok, enc = cv2.imencode(".jpg", placeholder, enc_params)
                if ok:
                    data = enc.tobytes()
                    yield (b"--" + boundary.encode() + b"\r\n"
                           b"Content-Type: image/jpeg\r\n"
                           b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n"
                           + data + b"\r\n")
                await asyncio.sleep(0.5)
                continue
            if frame is not None:
                # Redimensiona + (opcional) superpone el mapa de calor + codifica, todo
                # fuera del event loop para no bloquear otras peticiones.
                def _render(f=frame):
                    fh, fw = f.shape[:2]
                    if width and fw > width:
                        f = cv2.resize(f, (width, int(fh * width / fw)))
                    if hm:
                        f = heatmap.apply_to_frame(f, alpha=0.55)
                    return cv2.imencode(".jpg", f, enc_params)
                ok, enc = await loop.run_in_executor(None, _render)
                if ok:
                    data = enc.tobytes()
                    yield (
                        b"--" + boundary.encode() + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n"
                        + data + b"\r\n"
                    )
            await asyncio.sleep(interval)

    return StreamingResponse(
        gen(),
        media_type=f"multipart/x-mixed-replace; boundary={boundary}",
        headers={"Cache-Control": "no-cache, no-store", "Connection": "close"},
    )


@app.get("/api/state")
async def get_latest_state():
    """Return the latest pipeline state as JSON."""
    if _latest_state is None:
        return {"status": "waiting"}
    return _latest_state


# Streams predefinidos (extiende a tu gusto)
PRESET_STREAMS = [
    # --- Clips grabados (MP4 limpio, no crashea ffmpeg). Recomendados para la demo. ---
    {"name": "🎬 Playa día (mar + bañistas) · clip", "url": "videos/playa_dia_10min.mp4"},
    {"name": "🎬 Hawaii (gente en el agua) · clip", "url": "videos/hawaii_pipeline_10min.mp4"},
    {"name": "🏄 Surfline rotating · clip", "url": "videos/surfline_rotating.mp4"},
    {"name": "🏄 Surfline rotating v2 · clip", "url": "videos/surfline_rotating_v2.mp4"},
    {"name": "🏄 Surfline rotating v3 · clip", "url": "videos/surfline_rotating_v3.mp4"},
    {"name": "🏄 Pipeline · clip", "url": "videos/pipeline_demo.mp4"},
    # --- Directos de YouTube: SOLO en ejecución local (YouTube bloquea la IP del pod). ---
    {"name": "🏝️ Playa tropical (directo · solo local)", "url": "https://www.youtube.com/watch?v=gX7c8hzR17Y"},
    {"name": "🏖️ Benidorm Levante (directo · solo local)", "url": "https://www.youtube.com/@benicam/live"},
    {"name": "🏄 Banzai Pipeline (directo · solo local)", "url": "https://www.youtube.com/watch?v=iHw4jLNvUJA"},
]


@app.get("/api/streams")
async def list_streams():
    """Lista de streams disponibles + el activo actualmente."""
    return {"current": stream.youtube_url, "presets": PRESET_STREAMS}


from pydantic import BaseModel

class SwitchStreamReq(BaseModel):
    url: str


@app.post("/api/streams/switch")
async def switch_stream(req: SwitchStreamReq):
    """Cambia el stream en caliente. Reinicia la captura SIN bloquear el event loop
    (switch_url hace thread.join + posible resolución yt-dlp lenta → va en executor)."""
    if not req.url.strip():
        return Response(content="empty url", status_code=400)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, stream.switch_url, req.url.strip())
    return {"ok": True, "now_streaming": stream.youtube_url}


# Modelos predefinidos (cada uno con sus parámetros de inferencia óptimos)
PRESET_MODELS = [
    {
        # Escenario PLAYA: detección de personas/bañistas con la clase 'person' de COCO.
        # Funciona de fábrica (objetos grandes ~40px+); ultralytics descarga yolov8m.pt solo.
        # SAHI desactivado: las personas son grandes y el path SAHI no aplica el filtro de clase.
        "name": "👥 Personas (COCO yolov8m)",
        "path": "yolov8m.pt",
        "confidence": 0.15,    # bajo = pilla más bañistas lejanos/poco contrastados (sin FPs apreciables)
        "imgsz": 960,          # LOCAL: ligero para M1 (el pod usa 1536+SAHI; no redesplegar esto al pod)
        "sahi_enabled": False, # LOCAL: SAHI off para fluidez en M1 (gente de día grande, se detecta igual)
        "sahi_every_n": 5,
        "sahi_slice_size": 448,
        "sahi_overlap": 0.30,
        "surfer_class_id": 0,  # COCO person (el path SAHI ya respeta este filtro)
    },
    {
        # Modo COMBINADO (2 modelos a la vez): COCO 'person' (primario) + surf_multi 'surfer' (secundario).
        # Pinta personas en rojo y surfistas en azul. Demuestra "uso combinado de modelos".
        "name": "👥 Personas + 🏄 Surfistas (2 modelos)",
        "path": "yolov8m.pt",
        "confidence": 0.15,
        "imgsz": 960,
        "sahi_enabled": False,
        "sahi_every_n": 5,
        "sahi_slice_size": 448,
        "sahi_overlap": 0.30,
        "surfer_class_id": 0,           # primario = persona
        "dual_surf_model": "models/surf_multi.pt",  # secundario = surfer (clase 1)
    },
    {
        "name": "SurfVision (mío, surfer-spotting)",
        "path": "models/surfer_yolov8m.pt",
        "confidence": 0.30,
        "imgsz": 1280,
        "sahi_enabled": False,
        "sahi_every_n": 5,
        "sahi_slice_size": 384,
        "sahi_overlap": 0.30,
    },
    {
        "name": "surf-check (Roboflow Universe)",
        "path": "models/surf-check.pt",
        "confidence": 0.25,
        "imgsz": 640,
        "sahi_enabled": True,
        "sahi_every_n": 5,
        "sahi_slice_size": 320,
        "sahi_overlap": 0.30,
    },
    {
        "name": "SurfVision multi (mi v2 fine-tune con surf-check)",
        "path": "models/surf_multi.pt",
        "confidence": 0.15,
        "imgsz": 1536,        # surfistas diminutos (~8-12px): 1536 casi duplica el recall vs 1280
        "sahi_enabled": True,  # slices de 256 hacen zoom efectivo a los objetos pequeños
        "sahi_every_n": 5,
        "sahi_slice_size": 256,
        "sahi_overlap": 0.30,
        "surfer_class_id": 1,  # surfer = id 1, surfable_wave = id 0
    },
]


@app.get("/api/models")
async def list_models():
    """Lista de modelos disponibles + el activo."""
    presets = []
    for m in PRESET_MODELS:
        # Nombre bare de ultralytics (sin carpeta) → se auto-descarga, lo damos por disponible.
        is_bare = os.path.dirname(m["path"]) == ""
        presets.append({**m, "exists": is_bare or os.path.exists(m["path"])})
    current_path = getattr(surfer_detector.model, "ckpt_path", None) or config.surfer_model_path
    return {"current": current_path, "presets": presets}


class SwitchModelReq(BaseModel):
    name: str


@app.post("/api/models/switch")
async def switch_model(req: SwitchModelReq):
    """Hot-swap del modelo activo según preset por nombre."""
    preset = next((m for m in PRESET_MODELS if m["name"] == req.name), None)
    if preset is None:
        return Response(content=f"model not found: {req.name}", status_code=404)
    is_bare = os.path.dirname(preset["path"]) == ""
    if not is_bare and not os.path.exists(preset["path"]):
        return Response(content=f"weights not found: {preset['path']}", status_code=404)
    def _do_switch():
        new_yolo = model_manager.load(preset["name"], preset["path"])
        surfer_detector.update_model(
            new_yolo,
            confidence=preset["confidence"],
            use_sahi=preset["sahi_enabled"],
            sahi_every_n=preset["sahi_every_n"],
            slice_size=preset["sahi_slice_size"],
            overlap_ratio=preset["sahi_overlap"],
            infer_imgsz=preset["imgsz"],
            surfer_class_id=preset.get("surfer_class_id"),
        )
        _setup_second_detector(preset)
    # Fuera del event loop: cargar el/los modelo(s) bloquea (sobre todo el modo dual).
    await asyncio.get_event_loop().run_in_executor(None, _do_switch)
    return {"ok": True, "now": preset["name"], "path": preset["path"]}


# --- Escenarios (conmutan stream + modelo + zonas + reglas en un clic) ---

SCENARIOS = {
    "playa": {
        "label": "🏖️ Playa · seguridad (bañistas)",
        "stream": "videos/playa_dia_10min.mp4",   # MP4 limpio (no crashea)
        "model": "👥 Personas (COCO yolov8m)",
    },
    "surf": {
        "label": "🏄 Surf (heredado)",
        "stream": "videos/surfline_rotating.mp4",
        "model": "SurfVision multi (mi v2 fine-tune con surf-check)",
    },
}


def _setup_second_detector(preset: dict) -> None:
    """Modo '2 modelos': crea/quita el detector secundario de surfistas (surf_multi, clase 1)."""
    dual = preset.get("dual_surf_model")
    if dual and os.path.exists(dual):
        surf_yolo = model_manager.load("surf_multi (surfer)", dual)
        if pipeline.second_detector is None:
            pipeline.second_detector = SurferDetector(
                surf_yolo, confidence=0.25, use_sahi=False,
                device=surfer_detector.device, infer_imgsz=preset["imgsz"], surfer_class_id=1,
            )
        else:
            pipeline.second_detector.update_model(
                surf_yolo, confidence=0.25, use_sahi=False,
                infer_imgsz=preset["imgsz"], surfer_class_id=1,
            )
        logger.info("Modo 2 modelos: detector de surfistas ACTIVADO (surf_multi clase 1)")
    else:
        if pipeline.second_detector is not None:
            logger.info("Modo 2 modelos desactivado")
        pipeline.second_detector = None


def _apply_model_preset(name: str) -> bool:
    """Aplica un preset de modelo por nombre (hot-swap). Devuelve False si no es aplicable."""
    preset = next((m for m in PRESET_MODELS if m["name"] == name), None)
    if preset is None:
        return False
    is_bare = os.path.dirname(preset["path"]) == ""
    if not is_bare and not os.path.exists(preset["path"]):
        logger.warning("Modelo del escenario no disponible: %s", preset["path"])
        return False
    new_yolo = model_manager.load(preset["name"], preset["path"])
    surfer_detector.update_model(
        new_yolo,
        confidence=preset["confidence"],
        use_sahi=preset["sahi_enabled"],
        sahi_every_n=preset["sahi_every_n"],
        slice_size=preset["sahi_slice_size"],
        overlap_ratio=preset["sahi_overlap"],
        infer_imgsz=preset["imgsz"],
        surfer_class_id=preset.get("surfer_class_id"),
    )
    _setup_second_detector(preset)
    return True


current_scenario = "playa"  # escenario activo (playa/surf), para que el frontend sepa el modo


@app.get("/api/scenarios")
async def list_scenarios():
    return {
        "scenarios": [{"name": k, "label": v["label"]} for k, v in SCENARIOS.items()],
        "current": current_scenario,
    }


@app.post("/api/segment")
async def segment_water():
    """Segunda IA (FastSAM): segmenta el agua del frame actual y siembra una zona 'agua_sam'."""
    if not water_segmenter.available:
        return Response(content="FastSAM no disponible (requiere ultralytics con SAM)", status_code=503)
    frame = stream.get_latest_raw_frame()
    if frame is None:
        return Response(content="sin frame disponible todavía", status_code=503)
    loop = asyncio.get_event_loop()
    poly = await loop.run_in_executor(None, lambda: water_segmenter.suggest_water_polygon(frame))
    if not poly:
        return {"ok": False, "reason": "no se encontró una región de agua clara"}

    from surfvision.analysis.zones import Zone
    from surfvision.storage.models import ZoneRow
    name, color = "agua_sam", "#00E5FF"
    zone_manager.add_zone(Zone(name=name, polygon=poly, color=color, enabled=True))
    try:
        db.save_zone(ZoneRow(name=name, polygon=json.dumps(poly), color=color, enabled=True))
    except Exception:
        logger.exception("No se pudo persistir la zona agua_sam")
    return {"ok": True, "zone": {"name": name, "polygon": poly, "color": color}}


class SwitchScenarioReq(BaseModel):
    name: str


@app.post("/api/scenario/switch")
async def switch_scenario(req: SwitchScenarioReq):
    """Conmuta de escenario: ajusta stream, modelo, zonas y reglas de golpe."""
    sc = SCENARIOS.get(req.name)
    if sc is None:
        return Response(content=f"scenario not found: {req.name}", status_code=404)
    global current_scenario
    current_scenario = req.name
    loop = asyncio.get_event_loop()
    # Fuera del event loop: switch_url (join) + carga de modelo bloquean si no.
    await loop.run_in_executor(None, stream.switch_url, sc["stream"])
    model_ok = await loop.run_in_executor(None, _apply_model_preset, sc["model"])
    # Las zonas/reglas las define el usuario (no se tocan al cambiar de escenario).
    logger.info("Escenario → %s (modelo aplicado=%s)", req.name, model_ok)
    return {"ok": True, "scenario": req.name, "stream": sc["stream"],
            "model": sc["model"], "model_applied": model_ok}


# --- Dashboard Pages ---

@app.get("/", response_class=HTMLResponse)
async def page_live(request: Request):
    return templates.TemplateResponse(request, "live.html")


@app.get("/stats", response_class=HTMLResponse)
async def page_stats(request: Request):
    return templates.TemplateResponse(request, "stats.html")


@app.get("/events", response_class=HTMLResponse)
async def page_events(request: Request):
    return templates.TemplateResponse(request, "events.html")


@app.get("/config", response_class=HTMLResponse)
async def page_config(request: Request):
    return templates.TemplateResponse(request, "config.html")


# --- Import API routes ---

from surfvision.api.routes_stats import router as stats_router
from surfvision.api.routes_config import router as config_router
from surfvision.api.routes_health import router as health_router

app.include_router(stats_router, prefix="/api")
app.include_router(config_router, prefix="/api")
app.include_router(health_router)
