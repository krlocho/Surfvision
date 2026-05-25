"""Configurable rules engine for event-driven actions."""

import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class PipelineState:
    """Snapshot of the current pipeline state for rule evaluation."""

    timestamp: float
    surfer_count: int
    wave_count: int
    max_wave_height: float
    avg_wave_height: float
    zone_counts: dict[str, int]
    time_since_last_wave: float
    scene_description: str | None = None
    scene_score: float = 0.0
    pattern_events: list[str] = field(default_factory=list)


@dataclass
class Rule:
    """A configurable rule that triggers actions when conditions are met."""

    id: int
    name: str
    condition_type: str  # e.g., "surfer_count_gt", "wave_height_gt"
    threshold: float
    zone: str | None = None  # optional zone constraint
    cooldown_seconds: int = 300
    actions: list[str] = field(default_factory=list)  # e.g., ["telegram", "screenshot"]
    enabled: bool = True
    last_fired: float | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "condition_type": self.condition_type,
            "threshold": self.threshold,
            "zone": self.zone,
            "cooldown_seconds": self.cooldown_seconds,
            "actions": self.actions,
            "enabled": self.enabled,
            "last_fired": self.last_fired,
        }


# Condition evaluators: each takes (state, threshold, zone) -> bool
def _surfer_count_gt(state: PipelineState, threshold: float, zone: str | None) -> bool:
    if zone and zone in state.zone_counts:
        return state.zone_counts[zone] > threshold
    return state.surfer_count > threshold


def _surfer_count_lt(state: PipelineState, threshold: float, zone: str | None) -> bool:
    if zone and zone in state.zone_counts:
        return state.zone_counts[zone] < threshold
    return state.surfer_count < threshold


def _wave_height_gt(state: PipelineState, threshold: float, zone: str | None) -> bool:
    return state.max_wave_height > threshold


def _wave_height_lt(state: PipelineState, threshold: float, zone: str | None) -> bool:
    return state.max_wave_height < threshold and state.max_wave_height > 0


def _no_waves_for(state: PipelineState, threshold: float, zone: str | None) -> bool:
    return state.time_since_last_wave > threshold


def _wave_count_gt(state: PipelineState, threshold: float, zone: str | None) -> bool:
    """Fires when se detectan más de N olas (señal de oleaje presente)."""
    return state.wave_count > threshold


def _pattern_detected(state: PipelineState, threshold: float, zone: str | None) -> bool:
    """Fires when a specific pattern name is in the current events.
    The 'zone' field is repurposed to hold the pattern name.
    """
    if zone is None:
        return False
    return zone in state.pattern_events


CONDITION_EVALUATORS = {
    "surfer_count_gt": _surfer_count_gt,
    "surfer_count_lt": _surfer_count_lt,
    "wave_height_gt": _wave_height_gt,
    "wave_height_lt": _wave_height_lt,
    "wave_count_gt": _wave_count_gt,
    "no_waves_for": _no_waves_for,
    "pattern_detected": _pattern_detected,
}


class RulesEngine:
    """Evaluates configurable rules against the current pipeline state."""

    def __init__(self):
        self._rules: dict[int, Rule] = {}
        self._next_id: int = 1

    def add_rule(self, rule: Rule) -> Rule:
        """Add a rule. Assigns ID if not set."""
        if rule.id == 0:
            rule.id = self._next_id
            self._next_id += 1
        self._rules[rule.id] = rule
        logger.info("Added rule: %s (id=%d)", rule.name, rule.id)
        return rule

    def remove_rule(self, rule_id: int) -> None:
        if rule_id in self._rules:
            name = self._rules[rule_id].name
            del self._rules[rule_id]
            logger.info("Removed rule: %s (id=%d)", name, rule_id)

    def get_rule(self, rule_id: int) -> Rule | None:
        return self._rules.get(rule_id)

    def get_all_rules(self) -> list[Rule]:
        return list(self._rules.values())

    def enable_rule(self, rule_id: int) -> None:
        if rule_id in self._rules:
            self._rules[rule_id].enabled = True

    def disable_rule(self, rule_id: int) -> None:
        if rule_id in self._rules:
            self._rules[rule_id].enabled = False

    def update_threshold(self, rule_id: int, threshold: float) -> None:
        if rule_id in self._rules:
            self._rules[rule_id].threshold = threshold

    def evaluate(self, state: PipelineState) -> list[Rule]:
        """Evaluate all enabled rules against current state.

        Returns list of rules that fired (conditions met + cooldown elapsed).
        """
        fired = []

        for rule in self._rules.values():
            if not rule.enabled:
                continue

            # Check cooldown
            if rule.last_fired is not None:
                elapsed = state.timestamp - rule.last_fired
                if elapsed < rule.cooldown_seconds:
                    continue

            # Evaluate condition
            evaluator = CONDITION_EVALUATORS.get(rule.condition_type)
            if evaluator is None:
                logger.warning("Unknown condition type: %s", rule.condition_type)
                continue

            if evaluator(state, rule.threshold, rule.zone):
                rule.last_fired = state.timestamp
                fired.append(rule)
                logger.info("Rule fired: %s", rule.name)

        return fired

    def create_default_rules(self) -> None:
        """Create sensible default rules for a surf camera."""
        self.add_rule(Rule(
            id=0, name="crowded_alert",
            condition_type="surfer_count_gt", threshold=10,
            cooldown_seconds=600, actions=["telegram", "db_log"],
        ))
        self.add_rule(Rule(
            id=0, name="big_wave",
            condition_type="wave_height_gt", threshold=2.0,
            cooldown_seconds=300, actions=["telegram", "screenshot", "db_log"],
        ))
        self.add_rule(Rule(
            id=0, name="flat_alert",
            condition_type="no_waves_for", threshold=600,
            cooldown_seconds=1800, actions=["telegram", "db_log"],
        ))
        self.add_rule(Rule(
            id=0, name="empty_lineup",
            condition_type="surfer_count_lt", threshold=1,
            cooldown_seconds=900, actions=["telegram", "db_log"],
        ))
        self.add_rule(Rule(
            id=0, name="wave_set_alert",
            condition_type="pattern_detected", threshold=0,
            zone="wave_set",
            cooldown_seconds=120, actions=["telegram", "tts", "screenshot", "db_log"],
        ))

    def clear_rules(self) -> None:
        """Elimina todas las reglas (para cambiar de escenario)."""
        self._rules.clear()

    def create_beach_rules(self) -> None:
        """Reglas para el escenario de seguridad en playa (bañistas / zonas peligrosas).

        Las reglas por zona asumen que existen las zonas creadas por
        ZoneManager.create_beach_zones() (zona_baño, zona_peligrosa). Si dibujas
        otras zonas, crea reglas equivalentes desde /config o ajusta estas.
        """
        # Demasiada gente concentrada en la zona de baño → posible masificación/peligro.
        self.add_rule(Rule(
            id=0, name="aforo_alto",
            condition_type="surfer_count_gt", threshold=12, zone="zona_baño",
            cooldown_seconds=300, actions=["csv", "screenshot", "calendar", "db_log"],
        ))
        # Cualquier persona dentro de la zona peligrosa (rocas / fuera de banderas).
        self.add_rule(Rule(
            id=0, name="zona_peligrosa_ocupada",
            condition_type="surfer_count_gt", threshold=0, zone="zona_peligrosa",
            cooldown_seconds=120, actions=["telegram", "csv", "screenshot", "calendar", "db_log"],
        ))
        # Oleaje presente (señal del detector de olas / flujo óptico). Ajusta el umbral.
        self.add_rule(Rule(
            id=0, name="oleaje_peligroso",
            condition_type="wave_count_gt", threshold=2,
            cooldown_seconds=300, actions=["csv", "screenshot", "db_log"],
        ))
