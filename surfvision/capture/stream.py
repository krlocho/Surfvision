"""YouTube live stream capture using yt-dlp and OpenCV."""

import logging
import os
import shutil
import threading
import time
import subprocess
import json
import sys

import cv2
import numpy as np

from surfvision.capture.frame_buffer import FrameBuffer

logger = logging.getLogger(__name__)


class StreamCapture:
    """Captures frames from a YouTube live stream (or any yt-dlp compatible URL).

    Runs in a dedicated daemon thread. Resolves the HLS stream URL using yt-dlp,
    then reads frames with cv2.VideoCapture, pushing them into a FrameBuffer
    at the configured target FPS.
    """

    def __init__(
        self,
        youtube_url: str,
        buffer: FrameBuffer,
        target_fps: int = 2,
    ):
        self.youtube_url = youtube_url
        self.buffer = buffer
        self.target_fps = target_fps

        self._running = False
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._stream_url: str | None = None
        self._last_resolve_time: float = 0
        self._resolve_interval: float = 1800  # re-resolve every 30 min
        self._is_local_file: bool = self._detect_local_file(youtube_url)
        self._source_fps: float = 0  # filled in for local files

        # Latest raw frame for smooth dashboard streaming (independent of throttled buffer)
        self._latest_raw_frame: np.ndarray | None = None
        self._latest_raw_lock = threading.Lock()

        # Stats
        self.frames_captured: int = 0
        self.last_frame_time: float = 0
        self.is_connected: bool = False

    @staticmethod
    def _detect_local_file(src: str) -> bool:
        """Treat anything that isn't an http(s) URL as a local file path."""
        s = src.strip().lower()
        if s.startswith(("http://", "https://", "rtsp://", "rtmp://")):
            return False
        return os.path.exists(src) or src.endswith((".mp4", ".mov", ".mkv", ".avi", ".webm", ".ts"))

    def _find_ytdlp(self) -> str:
        """Find yt-dlp binary - check venv first, then system PATH."""
        # Check in same directory as python executable
        venv_ytdlp = os.path.join(os.path.dirname(sys.executable), "yt-dlp")
        if os.path.exists(venv_ytdlp):
            return venv_ytdlp
        # Fallback to system PATH
        found = shutil.which("yt-dlp")
        if found:
            return found
        return "yt-dlp"

    def _resolve_stream_url(self) -> str | None:
        """Resolve the playable source. For local files, returns the path directly."""
        if self._is_local_file:
            if not os.path.exists(self.youtube_url):
                logger.error("Local video file not found: %s", self.youtube_url)
                return None
            logger.info("Using local video file: %s", self.youtube_url)
            self._last_resolve_time = time.time()
            return self.youtube_url

        logger.info("Resolving stream URL for: %s", self.youtube_url)
        ytdlp = self._find_ytdlp()
        cmd = [ytdlp, "-f", "best[height<=1080]/best", "--get-url", "--no-warnings"]
        # Cookies de YouTube (para saltar el "confirm you're not a bot" desde IP de datacenter).
        # Deja un cookies.txt en el cwd, o apunta YTDLP_COOKIES a su ruta.
        cookies = os.environ.get("YTDLP_COOKIES") or os.path.join(os.getcwd(), "cookies.txt")
        if cookies and os.path.exists(cookies):
            cmd += ["--cookies", cookies]
            logger.info("yt-dlp usando cookies: %s", cookies)
        cmd.append(self.youtube_url)
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0 and result.stdout.strip():
                url = result.stdout.strip().split("\n")[0]
                logger.info("Stream URL resolved successfully")
                self._last_resolve_time = time.time()
                return url
            else:
                logger.error("yt-dlp failed: %s", result.stderr.strip())
                return None
        except subprocess.TimeoutExpired:
            logger.error("yt-dlp timed out resolving URL")
            return None
        except FileNotFoundError:
            logger.error("yt-dlp not found. Install it: pip install yt-dlp")
            return None

    def _open_capture(self) -> bool:
        """Open cv2.VideoCapture on the resolved stream URL."""
        if self._cap is not None:
            self._cap.release()

        self._stream_url = self._resolve_stream_url()
        if self._stream_url is None:
            return False

        self._cap = cv2.VideoCapture(self._stream_url)
        if not self._cap.isOpened():
            logger.error("Failed to open video capture")
            return False

        if self._is_local_file:
            self._source_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        else:
            self._source_fps = 0.0

        self.is_connected = True
        logger.info("Video capture opened successfully")
        return True

    def _needs_re_resolve(self) -> bool:
        """Check if the HLS URL needs refreshing. Local files never re-resolve."""
        if self._is_local_file:
            return False
        return (time.time() - self._last_resolve_time) > self._resolve_interval

    def _capture_loop(self) -> None:
        """Main capture loop running in a dedicated thread."""
        frame_interval = 1.0 / self.target_fps
        consecutive_failures = 0
        max_failures = 30

        while self._running:
            # Open or re-open capture if needed
            if self._cap is None or not self._cap.isOpened() or self._needs_re_resolve():
                self.is_connected = False
                if not self._open_capture():
                    consecutive_failures += 1
                    wait_time = min(5 * consecutive_failures, 60)
                    logger.warning(
                        "Reconnecting in %ds (attempt %d)", wait_time, consecutive_failures
                    )
                    time.sleep(wait_time)
                    continue
                consecutive_failures = 0

            # Read frame
            ret, frame = self._cap.read()
            if not ret or frame is None:
                if self._is_local_file:
                    # EOF: reopen the file. cv2 seek on .ts triggers an ffmpeg
                    # libavcodec async_lock assertion, so a full reopen is safer.
                    logger.debug("Local video loop: reopening at EOF")
                    self._cap.release()
                    self._cap = cv2.VideoCapture(self._stream_url)
                    if not self._cap.isOpened():
                        logger.error("Failed to reopen local video, retrying")
                        time.sleep(0.5)
                    continue
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    logger.warning("Too many read failures, re-resolving stream")
                    self._cap.release()
                    self._cap = None
                    consecutive_failures = 0
                continue

            consecutive_failures = 0
            now = time.time()

            # Always store latest raw frame for the dashboard (smooth display)
            with self._latest_raw_lock:
                self._latest_raw_frame = frame

            # Throttle to target FPS for the inference pipeline
            if (now - self.last_frame_time) >= frame_interval:
                self.buffer.put(frame, timestamp=now)
                self.frames_captured += 1
                self.last_frame_time = now

            # Local files would otherwise drain instantly — pace them at native FPS.
            if self._is_local_file and self._source_fps > 0:
                time.sleep(1.0 / self._source_fps)

        # Cleanup
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.is_connected = False

    def start(self) -> None:
        """Start the capture thread."""
        if self._running:
            logger.warning("StreamCapture already running")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="StreamCapture",
            daemon=True,
        )
        self._thread.start()
        logger.info("StreamCapture started (target %d FPS)", self.target_fps)

    def stop(self) -> None:
        """Stop the capture thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        logger.info("StreamCapture stopped")

    def switch_url(self, new_url: str) -> None:
        """Swap to a new stream URL. Stops, resets state, and restarts."""
        logger.info("Switching stream URL: %s -> %s", self.youtube_url, new_url)
        was_running = self._running
        self.stop()
        self.youtube_url = new_url
        self._is_local_file = self._detect_local_file(new_url)
        self._source_fps = 0.0
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._stream_url = None
        self._last_resolve_time = 0
        with self._latest_raw_lock:
            self._latest_raw_frame = None
        if was_running:
            self.start()

    def get_latest_raw_frame(self) -> np.ndarray | None:
        """Return a copy of the latest raw frame (or None if not available)."""
        with self._latest_raw_lock:
            return self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None

    @property
    def status(self) -> dict:
        """Return capture status info."""
        return {
            "running": self._running,
            "connected": self.is_connected,
            "frames_captured": self.frames_captured,
            "target_fps": self.target_fps,
            "youtube_url": self.youtube_url,
        }
