"""REST API routes for statistics and historical data."""

import time

from fastapi import APIRouter, Query

router = APIRouter(tags=["stats"])

PERIOD_SECONDS = {
    "1h": 3600,
    "6h": 21600,
    "24h": 86400,
    "7d": 604800,
}


def _get_db():
    from surfvision.main import db
    return db


@router.get("/stats/surfer-count")
async def get_surfer_count_series(period: str = Query("1h", enum=list(PERIOD_SECONDS.keys()))):
    """Surfer count time series for charts."""
    since = time.time() - PERIOD_SECONDS[period]
    data = _get_db().get_surfer_count_series(since)
    return {"period": period, "data": data}


@router.get("/stats/wave-height")
async def get_wave_height_series(period: str = Query("1h", enum=list(PERIOD_SECONDS.keys()))):
    """Wave height time series for charts."""
    since = time.time() - PERIOD_SECONDS[period]
    data = _get_db().get_wave_height_series(since)
    return {"period": period, "data": data}


@router.get("/stats/hourly")
async def get_hourly_stats(period: str = Query("24h", enum=list(PERIOD_SECONDS.keys()))):
    """Hourly average surfer count."""
    since = time.time() - PERIOD_SECONDS[period]
    data = _get_db().get_hourly_surfer_avg(since)
    return {"period": period, "data": data}


@router.get("/stats/events")
async def get_events(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    """Paginated event log."""
    data = _get_db().get_events(limit=limit, offset=offset)
    return {"data": data, "limit": limit, "offset": offset}


@router.get("/stats/summary")
async def get_summary():
    """Current summary statistics."""
    from surfvision.storage.queries import get_last_hour_summary
    return get_last_hour_summary(_get_db())


@router.get("/stats/spots")
async def get_spot_stats(period: str = Query("24h", enum=list(PERIOD_SECONDS.keys()))):
    """Per-spot statistics."""
    import time
    since = time.time() - PERIOD_SECONDS[period]
    data = _get_db().get_spot_stats(since=since)
    return {"period": period, "data": data}


@router.get("/stats/spots/{spot_name}")
async def get_spot_detail(spot_name: str, period: str = Query("24h", enum=list(PERIOD_SECONDS.keys()))):
    """Detailed stats for a specific spot."""
    import time
    since = time.time() - PERIOD_SECONDS[period]
    stats = _get_db().get_spot_stats(spot_name=spot_name, since=since)
    rides = _get_db().get_wave_rides(spot_name=spot_name, limit=100)
    return {"spot_name": spot_name, "period": period, "stats": stats, "rides": rides}


@router.get("/stats/rides")
async def get_wave_rides(spot_name: str | None = None, limit: int = Query(50, ge=1, le=500)):
    """Wave ride log."""
    data = _get_db().get_wave_rides(spot_name=spot_name, limit=limit)
    return {"data": data}


@router.get("/stats/spots-list")
async def get_spots_list():
    """List all detected spots."""
    spots = _get_db().get_unique_spots()
    return {"spots": spots}
