"""Thread-safe ring buffer for video frames."""

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class TimestampedFrame:
    """A video frame with its capture timestamp."""

    timestamp: float
    frame: np.ndarray


class FrameBuffer:
    """Thread-safe ring buffer that stores (timestamp, frame) tuples.

    The capture thread pushes frames; the processing thread pops them.
    When the buffer is full, the oldest frame is automatically discarded.
    """

    def __init__(self, maxlen: int = 30):
        self._buffer: deque[TimestampedFrame] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._not_empty = threading.Event()

    def put(self, frame: np.ndarray, timestamp: float | None = None) -> None:
        """Add a frame to the buffer. Drops oldest if full."""
        if timestamp is None:
            timestamp = time.time()
        with self._lock:
            self._buffer.append(TimestampedFrame(timestamp=timestamp, frame=frame))
            self._not_empty.set()

    def get(self, timeout: float = 5.0) -> TimestampedFrame | None:
        """Get the oldest frame from the buffer. Blocks up to timeout seconds."""
        if not self._not_empty.wait(timeout=timeout):
            return None
        with self._lock:
            if not self._buffer:
                self._not_empty.clear()
                return None
            item = self._buffer.popleft()
            if not self._buffer:
                self._not_empty.clear()
            return item

    def get_latest(self, timeout: float = 5.0) -> TimestampedFrame | None:
        """Get the most recent frame, discarding older ones. Blocks up to timeout.

        Dropping the backlog keeps detections in sync with the near-real-time
        displayed video: if inference is slower than capture, processing the
        oldest queued frame makes boxes lag seconds behind the surfer.
        """
        if not self._not_empty.wait(timeout=timeout):
            return None
        with self._lock:
            if not self._buffer:
                self._not_empty.clear()
                return None
            item = self._buffer[-1]
            self._buffer.clear()
            self._not_empty.clear()
            return item

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return len(self._buffer) == 0

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._not_empty.clear()
