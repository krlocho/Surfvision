# Vigía de Playa — Agente de visión por computador en tiempo real
### Memoria / guion de presentación · carlocho · 2026-05

> Agente que vigila una **webcam de playa en directo**, **detecta y cuenta bañistas**, permite
> **dibujar zonas** sobre el vídeo, y cuando se cumplen ciertos **hitos** (aforo alto, persona en
> zona peligrosa, etc.) ejecuta **acciones** (aviso por Telegram, registro en Google Sheets,
> captura de evidencia…). Panel web en tiempo real, histórico, gráficas, control por Telegram y
> **uso combinado de varios modelos de IA**.

---

## 1. Idea y escenario

Escenario elegido de la guía: **«Playas/surf cams → contar bañistas, detectar zonas peligrosas»**.

El proyecto nació como detector de **surfistas** (de ahí el nombre del repo, *surfvision-ai*), pero
en las cámaras disponibles los surfistas medían **8–12 px** — el **suelo de detección** de YOLO — y
ni bajando confianza ni con *slicing* se recuperaban. Esa iteración se documenta como trabajo previo
y **se conserva como "modo surf" conmutable**. La decisión de ingeniería fue **pivotar** a un caso
donde la IA luce: **seguridad en playa con bañistas grandes y bien visibles**. (Ver §7.)

## 2. Cómo funciona (visión general)

```
Webcam YouTube / clip  →  captura (yt-dlp + OpenCV, hilo dedicado)  →  buffer de frames
   → detección (YOLO/SAM)  → tracking (ByteTrack) + trayectorias + heatmap
   → conteo por zona  → motor de reglas (hitos)  → acciones (Telegram, Sheets, captura…)
   → panel web en tiempo real (MJPEG + WebSocket) + histórico (Google Sheets) + gráficas (Chart.js)
```

## 3. Cobertura de la rúbrica (requisitos obligatorios)

| Requisito | Cómo está implementado |
|---|---|
| **Detectar y contar un elemento** | Personas/bañistas con **YOLOv8m (clase `person` de COCO)**. Conteo total en vivo. |
| **Zonas dinámicas + conteo por zona** | Se **dibujan con el ratón** sobre el vídeo (polígonos), se reflejan en la imagen y el conteo se hace **solo dentro de cada zona** (point-in-polygon). |
| **Hitos → acciones** | Motor de reglas con umbral, zona y *cooldown*. Acciones: **Telegram, Google Sheets, Google Calendar, CSV (fichero), captura de evidencia**. |
| **Funcionalidades avanzadas** | **Tracking en el tiempo (ByteTrack)** + trayectorias · **análisis de patrones** · **detección de eventos** (reglas) · **almacenamiento histórico (Google Sheets)** · **GUI en tiempo real**. |
| **Sistema de reglas configurable** | Página de configuración + creación de regla al marcar una zona como «peligrosa». |
| **Varios modelos de IA combinados** | YOLO (personas) + **FastSAM** (segmentación) + **surf_multi** (surfistas) + descripción de escena. Modo **"2 modelos a la vez"**. |
| **Memoria explicativa** | Este documento + `docs/iteracion_surf.md`. |

## 4. Opciones extra implementadas (la guía pide "el mayor número posible")

- ✅ **Reentrenamiento de un modelo propio** — modelos *fine-tune* `surf_multi.pt` (clases
  `surfable_wave`, `surfer`) y `surfer_yolov8m.pt`, entrenados con dataset propio para el modo surf.
- ✅ **Varios modelos locales y remotos / no vistos en clase** — YOLOv8 (local), **FastSAM/SAM**
  (segmentación, local), **Gemini** (descripción multimodal, remoto, opcional).
- ✅ **Uso COMBINADO de modelos** — preset *"👥 Personas + 🏄 Surfistas (2 modelos)"*: corre COCO
  `person` **y** `surf_multi` `surfer` en el mismo frame y los pinta en **colores distintos**
  (personas en rojo, surfistas en azul).
- ✅ **Control desde Telegram** — comandos `/agua` («¿hay alguien en el agua?»), `/crowd`, `/status`,
  `/snap`, y **preguntas en lenguaje natural**.
- ✅ **Panel web en tiempo real con estadísticas** — conteos actuales + históricos + **gráficas
  temporales (Chart.js)** y *sparklines*.
- ✅ **Registro con timestamp/tipo/zona/captura** — en **Google Sheets** (webhook de Apps Script) + **CSV**.
- ✅ **Guardado automático de frames (evidencia)** al dispararse un hito.
- ✅ **Descripción de la situación de la imagen** — texto en español generado de los datos
  (afluencia, gente en el agua, zona peligrosa); con clave de Gemini, descripción multimodal.
- ✅ **Tracking + trayectoria dibujada con color por elemento** — rastro por persona (color propio
  por `track_id`), activable por zona.
- ✅ **Mapas de calor** — superpuestos sobre el vídeo, acumulan las zonas con más actividad.
- ✅ **Detección de distintos elementos por zona** — COCO trae `person`, `boat`, `dog`, `bicycle`,
  `umbrella`…; reglas con criterio distinto por zona.
- ✅ **Localización en tiempo real** — cajas en vivo + `/agua` y `/snap` por Telegram.
- ✅ **Docker** — `Dockerfile` + `docker-compose.yml`.
- ✅ **Repositorio documentado**.

*Pendientes/descartadas:* Arduino/Raspberry Pi (sin hardware) y tickets vía servidor **MCP**
(planteado como trabajo futuro).

## 5. Arquitectura y tecnologías

Cada pieza, qué es y **para qué la uso** en el proyecto:

| Tecnología | Qué es | Para qué la uso aquí |
|---|---|---|
| **Python** | Lenguaje de programación | Todo el backend y la lógica de visión |
| **FastAPI** | Framework web (Python) | Crear la API y servir el panel web (endpoints `/api/...`) |
| **Uvicorn** | Servidor que ejecuta FastAPI | Levantar el servidor que atiende al navegador |
| **WebSocket** | Canal en tiempo real navegador↔servidor | Enviar el estado (conteo, cajas, zonas) sin recargar la página |
| **MJPEG** | Flujo de imágenes JPEG seguidas | Mandar el vídeo en directo fluido (evita el lag del proxy) |
| **OpenCV** | Librería de visión por computador | Leer los frames del vídeo, dibujar y *optical flow* (movimiento) |
| **YOLOv8 (Ultralytics)** | Modelo de detección de objetos | **Detectar y localizar personas/surfistas** en cada frame |
| **PyTorch (cu128)** | Motor de redes neuronales | Ejecutar YOLO en la **GPU** (rápido, tiempo real) |
| **supervision** | Utilidades sobre las detecciones | Anotadores (dibujar cajas) y el tracker |
| **ByteTrack** | Algoritmo de *tracking* | Dar a cada persona un **ID y seguirla** entre frames (trayectorias/rastro) |
| **SAHI** | Inferencia por *tiles* (trozos) | Pillar objetos **pequeños/lejanos** troceando el frame |
| **FastSAM** | Modelo de **segmentación** | Marcar la lámina de **agua** → sembrar la zona de baño con un clic |
| **yt-dlp** | Resolutor de vídeo de YouTube | Obtener la URL real del **directo** para que OpenCV lo lea |
| **Google Sheets** (Apps Script) | Hoja de cálculo en la nube | **Registrar cada hito** (hora, zona, conteo, escena) — histórico |
| **Chart.js** | Librería de gráficas | Gráficas temporales y *sparklines* en el panel |
| **HTML/CSS/JS + `<canvas>`** | Frontend del navegador | Panel, **dibujar zonas con el ratón** y overlays (cajas/rastro/heatmap) |
| **Fraunces + Archivo** | Tipografías (Google Fonts) | La estética editorial del panel y la presentación |
| **python-telegram-bot** | Cliente de la API de Telegram | Avisos de hito + **control por chat** (`/agua`, `/crowd`…) |
| **Google Calendar API** | API de calendario | Crear un evento/recordatorio al dispararse un hito |
| **Docker** | Empaquetado de la aplicación | Desplegar el sistema reproducible (`docker compose up`) |
| **RunPod (GPU) / local** | Dónde se ejecuta | GPU para tiempo real a 1080p, o local en el Mac (respaldo fiable) |

## 6. Modelos usados (resumen)

| Modelo | Tipo | Uso |
|---|---|---|
| `yolov8m.pt` (COCO) | preentrenado | **Personas/bañistas** (clase `person`) y otros objetos por zona |
| `surf_multi.pt` | **fine-tune propio** | Surfistas + olas (`surfer`, `surfable_wave`) |
| `surfer_yolov8m.pt` | **fine-tune propio** | Surfistas (modo surf) |
| **FastSAM** | preentrenado (segmentación) | Segmentar la lámina de agua → sembrar zona de baño |
| **Gemini** (opcional) | multimodal remoto | Descripción de la escena |

## 7. Iteración e ingeniería (lo que demuestra trabajo real)

1. **Límite físico de detección:** surfistas a 8–12 px ≈ suelo de YOLO. Medido que bajar confianza o
   usar SAHI 1536+256 solo daba mejoras marginales → **decisión de pivotar** a bañistas (objetos
   grandes), conservando surf como modo conmutable.
2. **Despliegue en GPU (RunPod, RTX Blackwell):** requería **torch cu128** (sm_120); el preinstalado
   fallaba con *no kernel image*. Volumen de red para persistir código/pesos entre migraciones.
3. **Lag de vídeo:** se sustituyó el *polling* de JPEG por **streaming MJPEG** (sin round-trip por
   frame) → vídeo fluido a través del proxy.
4. **Estabilidad:** *crash* de FFmpeg (`pthread_frame` assertion) al decodificar → mitigado forzando
   **decodificación a 1 hilo** y re-codificando el clip a MP4 limpio.
5. **Cambio de webcam sin congelar:** el cambio de stream se movió **fuera del *event loop***
   (executor) para no bloquear la web mientras `yt-dlp` resuelve.
6. **Uso combinado de modelos** y **respaldo local** (la misma app corre en el portátil sin depender
   del pod) por fiabilidad en la presentación.

## 8. Guion de demo (orden sugerido)

1. Abrir el panel → mostrar el **vídeo en vivo con las cajas** de personas y el **conteo**.
2. **Dibujar una zona** sobre la arena/agua con el ratón → ver el **conteo por zona** actualizarse.
3. Marcar una zona como **⚠️ peligrosa** → cuando entra alguien, salta el **aviso de Telegram**
   (con foto) + fila en **Google Sheets** + **captura de evidencia**.
4. Pulsar **«Segmentar agua (SAM)»** → segunda IA dibuja la zona de agua; activar **rastro** para ver
   las trayectorias de quien entra en el mar.
5. Activar **mapa de calor** → zonas de mayor afluencia.
6. Cambiar el **Modelo → "👥 Personas + 🏄 Surfistas (2 modelos)"** → dos modelos a la vez en
   colores distintos.
7. Preguntar al **bot de Telegram**: «¿hay alguien en el agua?».
8. Pestaña **Estadísticas** (gráficas en vivo) y tu **Google Sheet** llenándose con los hitos.
9. Conmutar **Escenario → Surf** para enseñar que el sistema es configurable y multi-escenario.

## 9. Limitaciones (honestas) y trabajo futuro

- **Bañistas lejanos en el agua** (~10 px, solo cabeza) están cerca del suelo de detección; mitigado
  con más resolución + SAHI, pero recall imperfecto. *Futuro:* fine-tune con dataset de nadadores
  aéreos.
- **`surf_multi` en una playa sin surf** marca a gente del agua como "surfer" (entrenado para surf);
  brilla en cámaras de surf reales.
- **Descripción de escena** sin clave de API usa un generador local en español; con Gemini sería
  multimodal completa.
- *Futuro:* **servidor MCP** propio para tickets/consultas, y despliegue en **Raspberry Pi** con
  aviso físico (luz/sirena) al detectar zona peligrosa ocupada.

## 10. Cómo ejecutarlo

- **Local:** `OPENCV_FFMPEG_CAPTURE_OPTIONS="threads;1" uvicorn surfvision.main:app --port 8001`
  → abrir `http://localhost:8001`.
- **Docker:** `docker compose -f docker/docker-compose.yml up --build`.
- **Pod GPU:** uvicorn en `:8001`; URL `https://{POD_ID}-8001.proxy.runpod.net`.
