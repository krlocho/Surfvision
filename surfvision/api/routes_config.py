"""REST API routes for zones and rules configuration."""

import json
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(tags=["config"])
logger = logging.getLogger(__name__)


# --- Pydantic models for request bodies ---

class ZoneCreate(BaseModel):
    name: str
    polygon: list[list[float]]  # [[x,y], ...]
    color: str = "#00FF00"
    enabled: bool = True


class RuleCreate(BaseModel):
    name: str
    condition_type: str
    threshold: float
    zone: str | None = None
    cooldown_seconds: int = 300
    actions: list[str] = []
    enabled: bool = True


class RuleUpdate(BaseModel):
    threshold: float | None = None
    cooldown_seconds: int | None = None
    actions: list[str] | None = None
    enabled: bool | None = None


def _get_components():
    from surfvision.main import zone_manager, rules_engine, db, pipeline, stream
    return zone_manager, rules_engine, db, pipeline, stream


# --- Zones ---

@router.get("/zones")
async def list_zones():
    zm, _, _, _, _ = _get_components()
    return {"zones": [z.to_dict() for z in zm.get_all_zones()]}


@router.post("/zones")
async def create_zone(body: ZoneCreate):
    zm, _, db, _, _ = _get_components()
    from surfvision.analysis.zones import Zone
    from surfvision.storage.models import ZoneRow

    zone = Zone(name=body.name, polygon=body.polygon, color=body.color, enabled=body.enabled)
    zm.add_zone(zone)
    db.save_zone(ZoneRow(name=body.name, polygon=json.dumps(body.polygon), color=body.color, enabled=body.enabled))
    return {"status": "created", "zone": zone.to_dict()}


@router.delete("/zones/{name}")
async def delete_zone(name: str):
    zm, _, db, _, _ = _get_components()
    zm.remove_zone(name)
    db.delete_zone(name)
    return {"status": "deleted", "name": name}


# --- Rules ---

@router.get("/rules")
async def list_rules():
    _, re, _, _, _ = _get_components()
    return {"rules": [r.to_dict() for r in re.get_all_rules()]}


@router.post("/rules")
async def create_rule(body: RuleCreate):
    _, re, _, _, _ = _get_components()
    from surfvision.analysis.rules_engine import Rule

    rule = Rule(
        id=0, name=body.name, condition_type=body.condition_type,
        threshold=body.threshold, zone=body.zone,
        cooldown_seconds=body.cooldown_seconds, actions=body.actions,
        enabled=body.enabled,
    )
    rule = re.add_rule(rule)
    return {"status": "created", "rule": rule.to_dict()}


@router.put("/rules/{rule_id}")
async def update_rule(rule_id: int, body: RuleUpdate):
    _, re, _, _, _ = _get_components()
    rule = re.get_rule(rule_id)
    if rule is None:
        raise HTTPException(404, "Rule not found")

    if body.threshold is not None:
        rule.threshold = body.threshold
    if body.cooldown_seconds is not None:
        rule.cooldown_seconds = body.cooldown_seconds
    if body.actions is not None:
        rule.actions = body.actions
    if body.enabled is not None:
        rule.enabled = body.enabled

    return {"status": "updated", "rule": rule.to_dict()}


@router.delete("/rules/{rule_id}")
async def delete_rule(rule_id: int):
    _, re, _, _, _ = _get_components()
    re.remove_rule(rule_id)
    return {"status": "deleted", "id": rule_id}


# --- Pipeline Config ---

@router.get("/pipeline/status")
async def pipeline_status():
    _, _, _, pipeline, stream = _get_components()
    snapshot = pipeline.get_latest_snapshot()
    return {
        "stream": stream.status,
        "frames_processed": pipeline.frames_processed,
        "overlays": {
            "zones": pipeline.show_zones,
            "trajectories": pipeline.show_trajectories,
            "heatmap": pipeline.show_heatmap,
            "boxes": pipeline.show_boxes,
        },
        "latest": {
            "surfer_count": snapshot.surfer_count if snapshot else 0,
            "wave_count": snapshot.wave_count if snapshot else 0,
            "max_wave_height": snapshot.max_wave_height if snapshot else 0,
            "has_waves": snapshot.has_waves if snapshot else False,
        } if snapshot else None,
    }


@router.post("/pipeline/reconnect")
async def reconnect_stream(url: str | None = None):
    _, _, _, _, stream = _get_components()
    if url:
        stream.youtube_url = url
    stream.stop()
    stream.start()
    return {"status": "reconnecting", "url": stream.youtube_url}


@router.post("/pipeline/toggle")
async def toggle_overlay(overlay: str):
    _, _, _, pipeline, _ = _get_components()
    if overlay == "zones":
        pipeline.show_zones = not pipeline.show_zones
    elif overlay == "trajectories":
        pipeline.show_trajectories = not pipeline.show_trajectories
    elif overlay == "heatmap":
        pipeline.show_heatmap = not pipeline.show_heatmap
    elif overlay == "boxes":
        pipeline.show_boxes = not pipeline.show_boxes
    return {"overlay": overlay, "enabled": getattr(pipeline, f"show_{overlay}", None)}
