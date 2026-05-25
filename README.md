# Vigía de Playa (SurfVision)

Agente de visión por computador en tiempo real sobre webcams de playa. Detecta y **cuenta bañistas por zonas**, los **sigue en el tiempo** y **dispara acciones automáticas** cuando se cumplen reglas configurables (masificación, presencia en zona peligrosa, oleaje, etc.). Todo se controla desde un panel web en directo.

> Autor: **carlocho** · Proyecto de módulo (visión por computador)

---

## Funcionalidades

- **Conteo de personas/bañistas en tiempo real**, con seguimiento por identidad y por zona.
- **Zonas peligrosas dibujables con el ratón** sobre el propio vídeo (clic para marcar los vértices, guardar y borrar). Conteo por zona y **aviso cuando alguien entra en una zona de riesgo** o cuando hay masificación.
- **3 modelos de visión combinados**, conmutables desde el selector del panel:
  1. **YOLOv8 de serie (COCO `yolov8m`)** — detecta personas/bañistas (clase `person`).
  2. **YOLOv8 reentrenado** con un **dataset propio de ~500 imágenes etiquetadas** (surfistas), preparado en Roboflow y entrenado en Colab (`colab_train_surfer.ipynb`).
  3. **FastSAM** — segmenta el agua para proponer y ajustar la zona de baño.
  - *(4ª opción del selector: combina el YOLO de personas + el YOLO de surfistas en un único conteo, ya que un surfista también es una persona a efectos de aforo y zonas.)*
- **Seguimiento con ByteTrack**: IDs persistentes, **trayectorias** por persona/zona y **mapa de calor acumulado** de actividad.
- **Motor de reglas → acciones**: al cumplirse un hito se disparan acciones encadenables:
  - **Aviso por Telegram** (alertas push).
  - Registro de incidencias en **Google Sheets**.
  - **CSV** de eventos.
  - **Captura-evidencia** (snapshot anotado del momento).
  - Evento en **Google Calendar** (opcional).
- **Bot de Telegram** con comandos: `/status`, `/snap`, `/crowd`, `/stats`, `/heatmap`.
- **Dashboard web en tiempo real** (FastAPI + MJPEG + WebSocket): vídeo anotado, conteo por zona, **gráficas en directo con Chart.js** e histórico de eventos.
- **Descripción de escena** opcional mediante un LLM multimodal (Gemini).
- **Dos escenarios conmutables** que reusan la misma infraestructura: 🏖️ *playa / seguridad* (objetivo principal) y 🏄 *surf* (iteración previa, heredada — ver [`docs/iteracion_surf.md`](docs/iteracion_surf.md)).
- Despliegue en **Docker**, **RunPod (GPU)** o **local**.

---

## Stack

| Capa | Tecnologías |
|---|---|
| Visión | OpenCV · Ultralytics **YOLOv8** · **FastSAM** · supervision (**ByteTrack**) |
| Inferencia | SAHI (recupera objetos pequeños/lejanos), inferencia por tiles |
| Backend | **FastAPI** · WebSockets · streaming MJPEG · uvicorn |
| Frontend | HTML/CSS/JS · **Chart.js** |
| Datos / acciones | **Google Sheets** · CSV · Google Calendar · **Telegram** (python-telegram-bot) |
| Captura | yt-dlp + OpenCV (webcams de YouTube en directo) |
| Infra | Docker · RunPod |

*Los datos de eventos se registran en **Google Sheets** (el proyecto no usa base de datos ni síntesis de voz).*

---

## Requisitos

- Python 3.11+
- ffmpeg
- yt-dlp

## Instalación

```bash
git clone https://github.com/krlocho/Surfvision.git
cd Surfvision

python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows

pip install -r requirements.txt

cp .env.example .env              # rellena tus claves (Telegram, Sheets, etc.)
```

## Uso

```bash
uvicorn surfvision.main:app --host 0.0.0.0 --port 8000
```

Abre **http://localhost:8000** en el navegador. Desde el panel puedes elegir el escenario, el modelo, dibujar zonas y activar las acciones.

### Docker

```bash
cd docker
docker-compose up --build
```

---

## Entrenamiento del modelo propio

El YOLO reentrenado se preparó con un dataset propio de ~500 imágenes etiquetadas (Roboflow) y se entrenó en Colab:

```bash
# Preparar dataset
python training/prepare_dataset.py --api-key TU_API_KEY

# Entrenar (o usar el notebook colab_train_surfer.ipynb)
python training/train_surfer.py --epochs 100

# Evaluar
python training/evaluate.py --model models/surfer_yolov8m.pt --dataset datasets/surfers/data.yaml
```

---

## Configuración

Variables principales en `.env` (ver `.env.example`):

| Variable | Descripción |
|---|---|
| `YOUTUBE_URL` | URL del stream de la webcam |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Bot y chat para los avisos |
| `GOOGLE_SHEETS_WEBHOOK_URL` | Webhook de Apps Script para registrar eventos |
| `GEMINI_API_KEY` | (Opcional) descripción de escena |
| `DEVICE` | `auto`, `cuda`, `cpu` |

---

## Arquitectura

```
Webcam (YouTube)
      │  yt-dlp + OpenCV
      ▼
[Captura de frames] ──▶ [Orquestador del pipeline]
                              │
        ┌─────────────┬───────┴───────┬──────────────┐
   YOLO personas   YOLO surfistas   FastSAM (agua)   Tracking (ByteTrack)
        └─────────────┴───────┬───────┴──────────────┘
                              ▼
                        [Zonas + Reglas]
                              ▼
                        [Dispatcher de acciones]
            ┌───────────┬─────────────┬───────────────┐
        Telegram   Google Sheets    CSV       Captura-evidencia
```
