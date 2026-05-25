"""Health check endpoint."""

import time

from fastapi import APIRouter

router = APIRouter(tags=["health"])
_start_time = time.time()


@router.get("/health")
async def health():
    from surfvision.main import stream, pipeline, model_manager

    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - _start_time),
        "stream_connected": stream.is_connected,
        "frames_processed": pipeline.frames_processed,
        "models_loaded": model_manager.loaded_models,
    }
