"""Model lifecycle management - loading, caching, device selection."""

import logging
import os

import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def select_device(preference: str = "auto") -> str:
    """Select the best available device for inference.

    Args:
        preference: "auto", "cpu", "cuda", or "mps"

    Returns:
        Device string compatible with ultralytics.
    """
    if preference != "auto":
        return preference

    if torch.cuda.is_available():
        logger.info("Using CUDA device")
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Using MPS device (Apple Silicon)")
        return "mps"
    else:
        logger.info("Using CPU device")
        return "cpu"


class ModelManager:
    """Manages loading and caching of YOLO models."""

    def __init__(self, device: str = "auto"):
        self.device = select_device(device)
        self._models: dict[str, YOLO] = {}

    def load(self, name: str, model_path: str) -> YOLO:
        """Load a YOLO model by name. Returns cached if already loaded."""
        if name in self._models:
            return self._models[name]

        if not os.path.exists(model_path):
            # Fall back to pretrained model name (e.g., "yolov8n.pt")
            logger.warning(
                "Model file not found at %s, loading as pretrained name", model_path
            )

        logger.info("Loading model '%s' from %s on %s", name, model_path, self.device)
        model = YOLO(model_path)
        self._models[name] = model
        return model

    def get(self, name: str) -> YOLO | None:
        """Get a loaded model by name."""
        return self._models.get(name)

    def unload(self, name: str) -> None:
        """Remove a model from cache."""
        if name in self._models:
            del self._models[name]
            logger.info("Unloaded model '%s'", name)

    @property
    def loaded_models(self) -> list[str]:
        return list(self._models.keys())
