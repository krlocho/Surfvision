"""Text-to-speech action for announcing events."""

import io
import logging
import tempfile
import os

from surfvision.actions.dispatcher import EventContext

logger = logging.getLogger(__name__)


class TTSAction:
    """Announces events via text-to-speech."""

    def __init__(self, language: str = "en"):
        self.language = language
        self._gtts_available = False

        try:
            from gtts import gTTS
            self._gtts_available = True
        except ImportError:
            logger.warning("gTTS not installed, TTS disabled")

    def __call__(self, ctx: EventContext) -> None:
        if not self._gtts_available:
            return

        from gtts import gTTS

        # Build announcement text
        text = f"Surf Vision Alert: {ctx.rule_name}. "
        text += f"{ctx.surfer_count} surfers detected. "
        if ctx.wave_height > 0:
            text += f"Wave height approximately {ctx.wave_height:.1f} meters."

        try:
            tts = gTTS(text=text, lang=self.language, slow=False)

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                tts.save(f.name)
                temp_path = f.name

            # Try to play the audio
            try:
                from playsound import playsound
                playsound(temp_path)
            except ImportError:
                # Fallback: use system command
                os.system(f"afplay {temp_path} 2>/dev/null || aplay {temp_path} 2>/dev/null &")
            finally:
                os.unlink(temp_path)

            logger.info("TTS announcement played: %s", ctx.rule_name)
        except Exception:
            logger.exception("TTS failed")
