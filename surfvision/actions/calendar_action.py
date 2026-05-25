"""Acción Google Calendar - agenda un evento cuando se dispara un hito.

Cubre el requisito de la rúbrica "agendar una cita en un calendario de Google".
Los imports de Google son opcionales y van protegidos: si las librerías no están
instaladas o no hay credenciales, la acción simplemente se desactiva (no-op) y la
aplicación sigue funcionando con normalidad.

Configuración (la realiza la usuaria, ver README):
1. Crear credenciales OAuth en Google Cloud y autorizar el alcance de Calendar.
2. Generar un `token.json` (flujo de quickstart de Google) y apuntarlo en
   GOOGLE_TOKEN_PATH (.env). GOOGLE_CALENDAR_ID por defecto = "primary".
"""

import logging
import os
from datetime import datetime, timedelta

from surfvision.actions.dispatcher import EventContext

logger = logging.getLogger(__name__)

# Imports opcionales de Google. Si faltan, la acción queda inactiva.
try:
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request as GoogleRequest
    from googleapiclient.discovery import build
    _GOOGLE_AVAILABLE = True
except ImportError:
    _GOOGLE_AVAILABLE = False

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]


class CalendarAction:
    """Inserta un evento en Google Calendar por cada hito disparado."""

    def __init__(
        self,
        calendar_id: str = "primary",
        token_path: str = "data/google_token.json",
        event_minutes: int = 15,
    ):
        self.calendar_id = calendar_id or "primary"
        self.token_path = token_path
        self.event_minutes = event_minutes
        self._service = None

        if not _GOOGLE_AVAILABLE:
            logger.warning(
                "CalendarAction inactiva: faltan librerías de Google "
                "(pip install google-api-python-client google-auth google-auth-oauthlib)."
            )
            return
        if not token_path or not os.path.exists(token_path):
            logger.warning(
                "CalendarAction inactiva: no existe el token en %s. "
                "Genera las credenciales OAuth (ver README).", token_path,
            )
            return
        try:
            self._service = self._build_service()
            logger.info("CalendarAction lista (calendar_id=%s).", self.calendar_id)
        except Exception as e:
            logger.warning("CalendarAction no pudo inicializarse: %s", e)
            self._service = None

    def _build_service(self):
        creds = Credentials.from_authorized_user_file(self.token_path, SCOPES)
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(GoogleRequest())
            with open(self.token_path, "w", encoding="utf-8") as f:
                f.write(creds.to_json())
        return build("calendar", "v3", credentials=creds, cache_discovery=False)

    def __call__(self, ctx: EventContext) -> None:
        if self._service is None:
            return  # no configurado → no-op silencioso

        start = datetime.fromtimestamp(ctx.timestamp)
        end = start + timedelta(minutes=self.event_minutes)
        zonas = ", ".join(f"{k}: {v}" for k, v in (ctx.zone_counts or {}).items())
        body = {
            "summary": f"⚠️ Vigía de Playa: {ctx.rule_name}",
            "description": (
                f"Hito '{ctx.rule_name}' ({ctx.condition_type}, umbral {ctx.threshold}).\n"
                f"Detecciones: {ctx.surfer_count}. Zonas: {zonas or 'n/d'}.\n"
                f"{ctx.scene_description or ''}"
            ),
            "start": {"dateTime": start.isoformat()},
            "end": {"dateTime": end.isoformat()},
        }
        try:
            ev = self._service.events().insert(calendarId=self.calendar_id, body=body).execute()
            logger.info("Evento de calendario creado: %s", ev.get("htmlLink", "ok"))
        except Exception:
            logger.exception("CalendarAction falló al crear el evento")
