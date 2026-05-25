"""Screenshot action - saves annotated frames on events."""

import logging
import os
import time
from datetime import datetime

import cv2

from surfvision.actions.dispatcher import EventContext

logger = logging.getLogger(__name__)


class ScreenshotAction:
    """Saves annotated frames to disk when events trigger."""

    def __init__(self, save_dir: str = "saved_frames"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def __call__(self, ctx: EventContext) -> None:
        if ctx.frame is None:
            logger.warning("No frame available for screenshot")
            return

        dt = datetime.fromtimestamp(ctx.timestamp)
        filename = f"{dt.strftime('%Y%m%d_%H%M%S')}_{ctx.rule_name}.jpg"
        filepath = os.path.join(self.save_dir, filename)

        cv2.imwrite(filepath, ctx.frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        logger.info("Screenshot saved: %s", filepath)

        # Store path in context for DB logging
        ctx.extra["frame_path"] = filepath
