"""Database logging action - records events to SQLite."""

import json
import logging

from surfvision.actions.dispatcher import EventContext
from surfvision.storage.database import Database
from surfvision.storage.models import EventRow

logger = logging.getLogger(__name__)


class DbLogAction:
    """Logs events to the SQLite database."""

    def __init__(self, db: Database):
        self.db = db

    def __call__(self, ctx: EventContext) -> None:
        event = EventRow(
            timestamp=ctx.timestamp,
            rule_name=ctx.rule_name,
            condition_type=ctx.condition_type,
            threshold=ctx.threshold,
            surfer_count=ctx.surfer_count,
            wave_height=ctx.wave_height,
            actions_taken=json.dumps(list(ctx.extra.get("actions", []))),
            frame_path=ctx.extra.get("frame_path"),
            extra=json.dumps(ctx.extra),
        )
        row_id = self.db.insert_event(event)
        logger.info("Event logged to DB (id=%d): %s", row_id, ctx.rule_name)
