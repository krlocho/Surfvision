#!/bin/bash
# Deploy script para servidores GPU (RunPod, Vast.ai, etc.)
# Asume: Linux, Python 3.10+, GPU NVIDIA con CUDA disponible
# Ejecutar después de extraer surfvision-deploy.tar.gz en ~/surfvision/

set -e

WORK_DIR="${WORK_DIR:-$HOME/surfvision}"
cd "$WORK_DIR"

echo "============================================================"
echo "SurfVision AI - Deploy GPU pod"
echo "============================================================"
echo "Directorio: $WORK_DIR"
echo ""

# Verifica GPU
echo "[1/5] Verificando GPU…"
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi no encontrado. ¿El pod tiene GPU?"
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Instala dependencias del sistema
echo "[2/5] Instalando dependencias del sistema…"
if command -v apt-get >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq ffmpeg libsm6 libxext6 libgl1 wget curl
fi

# Python venv
echo "[3/5] Creando venv Python…"
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate
pip install -q --upgrade pip

# Dependencias Python
echo "[4/5] Instalando paquetes Python (~3-5 min)…"
pip install -q \
    ultralytics sahi roboflow \
    fastapi "uvicorn[standard]" jinja2 python-multipart websockets \
    aiosqlite yt-dlp streamlink \
    pydantic pydantic-settings python-dotenv \
    aiosmtplib python-telegram-bot google-generativeai gTTS

# .env por defecto si no existe
if [ ! -f ".env" ]; then
    echo "[5/5] Creando .env desde plantilla…"
    cat > .env <<EOF
YOUTUBE_URL=https://www.youtube.com/watch?v=hm9iAviOZ20
TARGET_FPS=4

SURFER_MODEL_PATH=models/surf_multi.pt
WAVE_MODEL_PATH=yolov8s.pt

SURFER_CONFIDENCE=0.15
WAVE_CONFIDENCE=0.95
SURFER_INFER_IMGSZ=1280
DEVICE=cuda

SAHI_ENABLED=true
SAHI_EVERY_N=5
SAHI_SLICE_SIZE=384
SAHI_OVERLAP=0.30

HOST=0.0.0.0
PORT=8001
EOF
else
    echo "[5/5] .env ya existe, no se sobrescribe."
fi

echo ""
echo "============================================================"
echo "Deploy completo. Para arrancar el server:"
echo ""
echo "  source venv/bin/activate"
echo "  python -m uvicorn surfvision.main:app --host 0.0.0.0 --port 8001"
echo ""
echo "RunPod expone automáticamente el puerto 8001 vía HTTPS proxy."
echo "Mira en 'Connect → HTTP Service [8001]' en el panel del pod."
echo "============================================================"
