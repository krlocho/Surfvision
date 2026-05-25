"""Telegram notification action."""

import io
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class TelegramAction:
    """Sends notifications via Telegram bot."""

    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self._bot = None

        if bot_token and chat_id:
            try:
                import telegram
                self._bot = telegram.Bot(token=bot_token)
                logger.info("Telegram action initialized")
            except ImportError:
                logger.warning("python-telegram-bot not installed")
            except Exception:
                logger.exception("Failed to initialize Telegram bot")

    def __call__(self, ctx) -> None:
        if self._bot is None:
            logger.debug("Telegram bot not configured, skipping")
            return

        import asyncio

        text = ctx.summary_text()

        try:
            loop = asyncio.new_event_loop()

            if ctx.frame is not None:
                # Send photo with caption
                _, buffer = cv2.imencode(".jpg", ctx.frame)
                photo_bytes = io.BytesIO(buffer.tobytes())
                photo_bytes.name = "surfvision.jpg"
                loop.run_until_complete(
                    self._bot.send_photo(
                        chat_id=self.chat_id,
                        photo=photo_bytes,
                        caption=text[:1024],
                    )
                )
            else:
                loop.run_until_complete(
                    self._bot.send_message(
                        chat_id=self.chat_id,
                        text=text,
                    )
                )

            loop.close()
            logger.info("Telegram notification sent: %s", ctx.rule_name)
        except Exception:
            logger.exception("Failed to send Telegram notification")
