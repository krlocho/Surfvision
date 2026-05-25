"""Telegram bot for controlling and monitoring SurfVision AI."""

import asyncio
import io
import logging
import threading
import time

import cv2

logger = logging.getLogger(__name__)


class SurfVisionBot:
    """Telegram bot with commands for monitoring and controlling the surf analysis system."""

    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self._thread: threading.Thread | None = None
        self._running = False
        self._app = None

        # References to pipeline components (set after creation)
        self.pipeline = None
        self.database = None
        self.rules_engine = None
        self.dispatcher = None
        self.scene_describer = None
        self.heatmap = None
        self.stream = None

    def _setup_handlers(self):
        """Register all command handlers."""
        from telegram import Update
        from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

        self._app = Application.builder().token(self.token).build()

        async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
            await update.message.reply_text(
                "🏖️ Vigía de Playa\n\n"
                "Puedes preguntarme en texto, p.ej. «¿hay alguien en el agua?»\n\n"
                "Comandos:\n"
                "/agua - ¿Hay gente en la zona de agua?\n"
                "/status - Estado actual\n"
                "/snap - Foto actual\n"
                "/waves - Condiciones de olas\n"
                "/crowd - Conteo por zona\n"
                "/stats - Last hour summary\n"
                "/heatmap - Activity heatmap\n"
                "/describe - Force scene description\n"
                "/rules - List active rules\n"
                "/enable <name> - Enable a rule\n"
                "/disable <name> - Disable a rule\n"
                "/mute <minutes> - Mute notifications\n"
                "/help - Show this message"
            )

        async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
            snapshot = self.pipeline.get_latest_snapshot() if self.pipeline else None
            stream_status = self.stream.status if self.stream else {}

            text = "SurfVision Status\n\n"
            text += f"Stream: {'Connected' if stream_status.get('connected') else 'Disconnected'}\n"
            text += f"Frames processed: {self.pipeline.frames_processed if self.pipeline else 0}\n"

            if snapshot:
                text += f"\nSurfers: {snapshot.surfer_count}\n"
                text += f"Waves: {snapshot.wave_count}\n"
                text += f"Max wave height: {snapshot.max_wave_height:.1f}m\n"
                text += f"Has waves: {'Yes' if snapshot.has_waves else 'No'}\n"

            await update.message.reply_text(text)

        async def cmd_snap(update: Update, context: ContextTypes.DEFAULT_TYPE):
            snapshot = self.pipeline.get_latest_snapshot() if self.pipeline else None
            if snapshot and snapshot.annotated_frame is not None:
                _, buffer = cv2.imencode(".jpg", snapshot.annotated_frame)
                photo = io.BytesIO(buffer.tobytes())
                photo.name = "surfvision.jpg"
                await update.message.reply_photo(
                    photo=photo,
                    caption=f"Surfers: {snapshot.surfer_count} | Waves: {snapshot.wave_count} | Height: {snapshot.max_wave_height:.1f}m",
                )
            else:
                await update.message.reply_text("No frame available yet.")

        async def cmd_waves(update: Update, context: ContextTypes.DEFAULT_TYPE):
            snapshot = self.pipeline.get_latest_snapshot() if self.pipeline else None
            if snapshot:
                text = f"Wave Report\n\n"
                text += f"Waves detected: {'Yes' if snapshot.has_waves else 'No'}\n"
                text += f"Wave count: {snapshot.wave_count}\n"
                text += f"Max height: {snapshot.max_wave_height:.1f}m\n"
                text += f"Avg height: {snapshot.avg_wave_height:.1f}m\n"
                if snapshot.scene_description:
                    text += f"\nScene: {snapshot.scene_description}\n"
                if snapshot.scene_quality:
                    text += f"Quality: {snapshot.scene_quality}/10\n"
            else:
                text = "No data available yet."
            await update.message.reply_text(text)

        async def cmd_crowd(update: Update, context: ContextTypes.DEFAULT_TYPE):
            snapshot = self.pipeline.get_latest_snapshot() if self.pipeline else None
            if snapshot:
                text = f"Crowd Report\n\n"
                text += f"Total surfers: {snapshot.surfer_count}\n\n"
                if snapshot.zone_counts:
                    text += "By zone:\n"
                    for zone, count in snapshot.zone_counts.items():
                        text += f"  {zone}: {count}\n"
            else:
                text = "No data available yet."
            await update.message.reply_text(text)

        def _water_zone_counts(snapshot):
            """Devuelve (total, {zona:conteo}) de las zonas cuyo nombre sugiere agua/mar."""
            if not snapshot or not snapshot.zone_counts:
                return None, {}
            water = {z: c for z, c in snapshot.zone_counts.items()
                     if any(k in z.lower() for k in ("agua", "mar", "baño", "bano"))}
            if not water:
                return None, {}
            return sum(water.values()), water

        async def cmd_agua(update: Update, context: ContextTypes.DEFAULT_TYPE):
            snapshot = self.pipeline.get_latest_snapshot() if self.pipeline else None
            total, water = _water_zone_counts(snapshot)
            if total is None:
                await update.message.reply_text(
                    "No hay ninguna zona de agua definida todavía. Dibuja una zona sobre el mar "
                    "(o pulsa «Segmentar agua») y que su nombre contenga «agua»."
                )
                return
            if total > 0:
                detalle = ", ".join(f"{z}: {c}" for z, c in water.items())
                await update.message.reply_text(f"⚠️ Sí, hay {total} persona(s) en el agua ({detalle}).")
            else:
                await update.message.reply_text("✅ No hay nadie en el agua ahora mismo.")

        async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
            """Responde a preguntas en lenguaje natural (sin comando)."""
            t = (update.message.text or "").lower()
            if any(k in t for k in ("agua", "mar", "baño", "bano", "nada")):
                await cmd_agua(update, context)
            elif any(k in t for k in ("zona", "cuant", "gente", "persona", "aforo")):
                await cmd_crowd(update, context)
            elif any(k in t for k in ("estado", "status", "como va", "cómo va")):
                await cmd_status(update, context)
            else:
                await update.message.reply_text(
                    "Pregúntame p.ej. «¿hay alguien en el agua?» o usa /agua, /crowd, /status, /snap, /help"
                )

        async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if self.database:
                from surfvision.storage.queries import get_last_hour_summary
                summary = get_last_hour_summary(self.database)
                text = f"Last Hour Summary\n\n"
                text += f"Avg surfers: {summary['avg_surfers']}\n"
                text += f"Max surfers: {summary['max_surfers']}\n"
                text += f"Avg wave height: {summary['avg_wave_height']}m\n"
                text += f"Max wave height: {summary['max_wave_height']}m\n"
                text += f"Events fired: {summary['events_count']}\n"
            else:
                text = "Database not available."
            await update.message.reply_text(text)

        async def cmd_heatmap(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if self.heatmap:
                snapshot = self.pipeline.get_latest_snapshot() if self.pipeline else None
                if snapshot and snapshot.annotated_frame is not None:
                    heatmap_frame = self.heatmap.apply_to_frame(snapshot.annotated_frame, alpha=0.5)
                    _, buffer = cv2.imencode(".jpg", heatmap_frame)
                    photo = io.BytesIO(buffer.tobytes())
                    photo.name = "heatmap.jpg"
                    await update.message.reply_photo(photo=photo, caption="Activity Heatmap")
                    return
            await update.message.reply_text("Heatmap not available yet.")

        async def cmd_describe(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if self.scene_describer and self.pipeline:
                snapshot = self.pipeline.get_latest_snapshot()
                if snapshot and snapshot.annotated_frame is not None:
                    await update.message.reply_text("Analyzing scene...")
                    report = self.scene_describer.describe(snapshot.annotated_frame)
                    if report:
                        text = f"Scene Analysis\n\n"
                        text += f"Quality: {report.wave_quality}/10\n"
                        text += f"Wave size: {report.wave_size}\n"
                        text += f"Crowd: {report.crowd_level}\n"
                        text += f"Wind: {report.wind_conditions}\n"
                        text += f"Overall: {report.overall}\n"
                        await update.message.reply_text(text)
                        return
            await update.message.reply_text("Scene description not available.")

        async def cmd_rules(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if self.rules_engine:
                rules = self.rules_engine.get_all_rules()
                if rules:
                    text = "Active Rules\n\n"
                    for r in rules:
                        status = "ON" if r.enabled else "OFF"
                        text += f"[{status}] {r.name}: {r.condition_type} > {r.threshold}\n"
                        text += f"    Actions: {', '.join(r.actions)} | Cooldown: {r.cooldown_seconds}s\n"
                else:
                    text = "No rules configured."
            else:
                text = "Rules engine not available."
            await update.message.reply_text(text)

        async def cmd_enable(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not context.args:
                await update.message.reply_text("Usage: /enable <rule_name>")
                return
            name = context.args[0]
            if self.rules_engine:
                for rule in self.rules_engine.get_all_rules():
                    if rule.name == name:
                        self.rules_engine.enable_rule(rule.id)
                        await update.message.reply_text(f"Rule '{name}' enabled.")
                        return
                await update.message.reply_text(f"Rule '{name}' not found.")
            else:
                await update.message.reply_text("Rules engine not available.")

        async def cmd_disable(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not context.args:
                await update.message.reply_text("Usage: /disable <rule_name>")
                return
            name = context.args[0]
            if self.rules_engine:
                for rule in self.rules_engine.get_all_rules():
                    if rule.name == name:
                        self.rules_engine.disable_rule(rule.id)
                        await update.message.reply_text(f"Rule '{name}' disabled.")
                        return
                await update.message.reply_text(f"Rule '{name}' not found.")
            else:
                await update.message.reply_text("Rules engine not available.")

        async def cmd_mute(update: Update, context: ContextTypes.DEFAULT_TYPE):
            minutes = int(context.args[0]) if context.args else 30
            if self.dispatcher:
                self.dispatcher.mute(minutes * 60)
                await update.message.reply_text(f"Notifications muted for {minutes} minutes.")
            else:
                await update.message.reply_text("Dispatcher not available.")

        # Register handlers
        self._app.add_handler(CommandHandler("start", cmd_start))
        self._app.add_handler(CommandHandler("help", cmd_start))
        self._app.add_handler(CommandHandler("status", cmd_status))
        self._app.add_handler(CommandHandler("snap", cmd_snap))
        self._app.add_handler(CommandHandler("waves", cmd_waves))
        self._app.add_handler(CommandHandler("crowd", cmd_crowd))
        self._app.add_handler(CommandHandler("agua", cmd_agua))
        self._app.add_handler(CommandHandler("stats", cmd_stats))
        self._app.add_handler(CommandHandler("heatmap", cmd_heatmap))
        self._app.add_handler(CommandHandler("describe", cmd_describe))
        self._app.add_handler(CommandHandler("rules", cmd_rules))
        self._app.add_handler(CommandHandler("enable", cmd_enable))
        self._app.add_handler(CommandHandler("disable", cmd_disable))
        self._app.add_handler(CommandHandler("mute", cmd_mute))
        # Preguntas en lenguaje natural (texto sin comando) → on_text
        self._app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    def _run_bot(self):
        """Run the bot in its own event loop."""
        try:
            from telegram.ext import Application
            self._setup_handlers()
            self._app.run_polling(stop_signals=None)
        except Exception:
            logger.exception("Telegram bot crashed")

    def start(self):
        """Start the Telegram bot in a background thread."""
        if not self.token:
            logger.info("Telegram bot not started (no token)")
            return

        try:
            import telegram
        except ImportError:
            logger.warning("python-telegram-bot not installed")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._run_bot,
            name="TelegramBot",
            daemon=True,
        )
        self._thread.start()
        logger.info("Telegram bot started")

    def stop(self):
        """Stop the bot."""
        self._running = False
        if self._app:
            try:
                self._app.stop()
            except Exception:
                pass
        logger.info("Telegram bot stopped")
