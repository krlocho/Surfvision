"""Action dispatcher - routes rule firings to action handlers."""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EventContext:
    """Context passed to action handlers when a rule fires."""

    rule_name: str
    condition_type: str
    threshold: float
    timestamp: float
    frame: np.ndarray | None  # current annotated frame
    surfer_count: int
    wave_height: float
    zone_counts: dict[str, int]
    scene_description: str | None = None
    extra: dict = field(default_factory=dict)

    def summary_text(self) -> str:
        """Generate a human-readable summary of the event."""
        lines = [
            f"🏖️ Vigía de Playa · Aviso: {self.rule_name}",
            f"Detecciones: {self.surfer_count}",
            f"Altura de ola: {self.wave_height:.1f}m",
        ]
        if self.zone_counts:
            zones_str = ", ".join(f"{k}: {v}" for k, v in self.zone_counts.items())
            lines.append(f"Zones: {zones_str}")
        if self.scene_description:
            lines.append(f"Scene: {self.scene_description}")
        return "\n".join(lines)


class ActionDispatcher:
    """Dispatches events to registered action handlers.

    Actions are executed in a thread pool to avoid blocking the pipeline.
    """

    def __init__(self, max_workers: int = 4):
        self._handlers: dict[str, callable] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="action")
        self._muted_until: float = 0  # timestamp until which notifications are suppressed

    def register(self, action_name: str, handler: callable) -> None:
        """Register an action handler.

        Args:
            action_name: e.g., "telegram", "email", "screenshot", "db_log", "tts"
            handler: Callable that takes (EventContext) -> None
        """
        self._handlers[action_name] = handler
        logger.info("Registered action handler: %s", action_name)

    def mute(self, seconds: int) -> None:
        """Mute all notifications for N seconds."""
        self._muted_until = time.time() + seconds
        logger.info("Notifications muted for %d seconds", seconds)

    def unmute(self) -> None:
        self._muted_until = 0

    @property
    def is_muted(self) -> bool:
        return time.time() < self._muted_until

    def dispatch(self, actions: list[str], context: EventContext) -> None:
        """Dispatch an event to the specified action handlers.

        Args:
            actions: List of action names to execute.
            context: Event context with all relevant data.
        """
        if self.is_muted:
            logger.debug("Notifications muted, skipping dispatch for %s", context.rule_name)
            # Still allow db_log even when muted
            actions = [a for a in actions if a == "db_log"]
            if not actions:
                return

        for action_name in actions:
            handler = self._handlers.get(action_name)
            if handler is None:
                logger.warning("No handler registered for action: %s", action_name)
                continue

            self._executor.submit(self._safe_execute, action_name, handler, context)

    def _safe_execute(self, name: str, handler: callable, context: EventContext) -> None:
        """Execute a handler with error catching."""
        try:
            handler(context)
            logger.debug("Action '%s' executed for rule '%s'", name, context.rule_name)
        except Exception:
            logger.exception("Action '%s' failed for rule '%s'", name, context.rule_name)

    def shutdown(self) -> None:
        """Shutdown the thread pool."""
        self._executor.shutdown(wait=True)
