"""Acción Google Sheets - envía cada hito a una hoja de cálculo.

Usa un webhook de Google Apps Script (POST JSON) para no depender de credenciales
OAuth/Service Account: la usuaria crea la hoja + un doPost que hace appendRow, lo
publica como app web y pega la URL en GOOGLE_SHEETS_WEBHOOK_URL (.env). Si no hay
URL configurada, la acción se desactiva sola (no-op) y no rompe nada.
"""

import json
import logging
import urllib.request
from datetime import datetime

from surfvision.actions.dispatcher import EventContext

logger = logging.getLogger(__name__)


class SheetsAction:
    """Manda una fila a Google Sheets por cada hito disparado (vía webhook Apps Script)."""

    def __init__(self, webhook_url: str = ""):
        self.webhook_url = (webhook_url or "").strip()
        if not self.webhook_url:
            logger.info("SheetsAction inactiva: sin GOOGLE_SHEETS_WEBHOOK_URL.")
        else:
            logger.info("SheetsAction lista (Google Sheets webhook).")

    def __call__(self, ctx: EventContext) -> None:
        if not self.webhook_url:
            return  # no configurado → no-op
        zonas = "; ".join(f"{k}={v}" for k, v in (ctx.zone_counts or {}).items())
        payload = {
            "timestamp": f"{ctx.timestamp:.0f}",
            "fecha_hora": datetime.fromtimestamp(ctx.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            "regla": ctx.rule_name,
            "condicion": ctx.condition_type,
            "umbral": ctx.threshold,
            "conteo": ctx.surfer_count,
            "zonas": zonas,
            "frame_path": ctx.extra.get("frame_path", ""),
            "escena": (ctx.scene_description or "")[:200],
        }
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self.webhook_url, data=data,
                headers={"Content-Type": "application/json"}, method="POST",
            )
            urllib.request.urlopen(req, timeout=10)
            logger.info("Hito enviado a Google Sheets: %s", ctx.rule_name)
        except Exception:
            logger.exception("SheetsAction falló al enviar a la hoja")
