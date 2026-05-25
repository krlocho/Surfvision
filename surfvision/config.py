"""Application configuration using Pydantic Settings."""

from pydantic_settings import BaseSettings


class AppConfig(BaseSettings):
    """Main application configuration loaded from environment variables."""

    # Stream
    youtube_url: str = "https://www.youtube.com/watch?v=rnXIjl_Rzy4"
    target_fps: int = 2
    frame_buffer_size: int = 30

    # Detection
    surfer_model_path: str = "models/surfer_yolov8n.pt"
    wave_model_path: str = "models/wave_yolov8n.pt"
    surfer_confidence: float = 0.35
    wave_confidence: float = 0.30
    surfer_infer_imgsz: int = 1280  # imgsz for fast inference (matches training)
    device: str = "auto"  # auto, cpu, cuda, mps

    # SAHI (slicing inference para surfistas pequeños)
    sahi_enabled: bool = True
    sahi_every_n: int = 5            # ejecutar SAHI cada N frames
    sahi_slice_size: int = 384       # tamaño del tile (px)
    sahi_overlap: float = 0.25       # solape entre tiles

    # Tracking
    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 60
    minimum_consecutive_frames: int = 3

    # Wave height estimation
    surfer_reference_height_m: float = 1.75
    surfer_sitting_height_m: float = 0.9
    sitting_aspect_ratio_threshold: float = 0.6
    ema_alpha: float = 0.3

    # Storage
    db_path: str = "data/surfvision.db"
    snapshot_interval_seconds: int = 10

    # Scene description
    gemini_api_key: str = ""
    scene_description_interval: int = 60

    # Telegram
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Email
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_recipients: str = ""  # comma-separated

    # Google Calendar (acción opcional; requiere token OAuth generado por el usuario)
    google_calendar_id: str = "primary"
    google_token_path: str = "data/google_token.json"

    # Google Sheets (acción opcional; URL de un webhook de Apps Script que hace appendRow)
    google_sheets_webhook_url: str = ""

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}
