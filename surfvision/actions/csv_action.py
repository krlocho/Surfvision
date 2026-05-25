"""Acción CSV - registra cada hito disparado en un fichero de incidencias.

Complementa el log en SQLite (db_log) y cubre el requisito de la rúbrica de
"registrar en una hoja de cálculo / crear un fichero". Cada regla que se dispara
añade una fila con marca de tiempo, zona y conteo, de modo que el CSV sirve como
parte de incidencias revisable/exportable a Excel.
"""

import csv
import logging
import os
from datetime import datetime

from surfvision.actions.dispatcher import EventContext

logger = logging.getLogger(__name__)


class CsvAction:
    """Hace append de una fila por hito disparado a un CSV de incidencias."""

    FIELDS = [
        "timestamp",
        "fecha_hora",
        "regla",
        "condicion",
        "umbral",
        "conteo",
        "zonas",
        "frame_path",
        "escena",
    ]

    def __init__(self, csv_path: str = "data/incidencias.csv"):
        self.csv_path = csv_path
        parent = os.path.dirname(csv_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Escribe la cabecera si el fichero aún no existe.
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.FIELDS)

    def __call__(self, ctx: EventContext) -> None:
        zonas = "; ".join(f"{k}={v}" for k, v in (ctx.zone_counts or {}).items())
        row = [
            f"{ctx.timestamp:.0f}",
            datetime.fromtimestamp(ctx.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            ctx.rule_name,
            ctx.condition_type,
            ctx.threshold,
            ctx.surfer_count,  # conteo de elementos (personas/surfistas según escenario)
            zonas,
            ctx.extra.get("frame_path", ""),  # best-effort: lo rellena ScreenshotAction si corre antes
            (ctx.scene_description or "")[:200],
        ]
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        logger.info("Incidencia registrada en CSV: %s → %s", ctx.rule_name, self.csv_path)
