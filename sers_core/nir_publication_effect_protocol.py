"""Parse the frozen null and known-change voltage-effect protocol cases."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Final, assert_never

from .nir_publication_corpus_types import (
    FrozenCorpusProtocol,
    finite_numbers,
    load_frozen_corpus_protocol,
    positive_integer,
)
from .nir_publication_effect_types import (
    EffectCase,
    EffectKind,
    EffectMetricSpec,
    MetricDirection,
    MetricId,
    ValidatedEffectProtocol,
)
from .nir_publication_protocol_fields import PublicationProtocolError, mapping, required, text

_METRICS: Final[tuple[MetricId, ...]] = (
    "null_effect_upper_max",
    "null_sign_symmetry_p",
    "known_change_recovery_lower_min",
)
_DIRECTIONS: Final[tuple[MetricDirection, ...]] = ("minimum", "maximum")
_FAMILY_ALPHA: Final = 0.05
_FAMILY_QUANTITIES: Final = 4
_CASE_KINDS: Final[dict[str, EffectKind]] = {
    "null_voltage_effect": "null_voltage_effect",
    "known_voltage_change_recovery": "known_voltage_change_recovery",
}


def _effect_case(protocol: FrozenCorpusProtocol, case_id: str) -> EffectCase:
    raw = protocol.case(case_id)
    kind = text(required(raw, "kind", case_id), f"{case_id}.kind")
    parsed_kind = _CASE_KINDS.get(kind)
    if parsed_kind is None:
        raise PublicationProtocolError(f"{case_id}.kind is not a voltage-effect case.")
    return EffectCase(
        case_id,
        parsed_kind,
        positive_integer(raw, "cohorts"),
        positive_integer(raw, "physical_spots"),
        positive_integer(raw, "scans_per_spot"),
        finite_numbers(raw, "voltage_grid_v"),
    )


def load_effect_protocol(path: Path) -> ValidatedEffectProtocol:
    """Load effect levels and thresholds from a self-hash-validated protocol."""
    frozen = load_frozen_corpus_protocol(path)
    definitions = mapping(
        required(frozen.payload, "metric_definitions", "frozen protocol"),
        "metric_definitions",
    )
    thresholds = mapping(
        required(frozen.payload, "concrete_thresholds", "frozen protocol"),
        "concrete_thresholds",
    )
    synthetic = frozen.case("synthetic-spectrum-grid-v1")
    interval_rules = mapping(
        required(synthetic, "interval_rules", synthetic["case_id"]),
        "synthetic-spectrum-grid-v1.interval_rules",
    )
    wilson = required(interval_rules, "wilson_level", "interval_rules")
    if isinstance(wilson, bool) or not isinstance(wilson, (int, float)) or not 0.0 < wilson < 1.0:
        raise PublicationProtocolError("interval_rules.wilson_level must be between zero and one.")
    specs: list[EffectMetricSpec] = []
    for metric_id in _METRICS:
        definition = mapping(required(definitions, metric_id, "metric_definitions"), metric_id)
        direction = text(required(definition, "acceptance_direction", metric_id), f"{metric_id}.direction")
        if direction not in _DIRECTIONS:
            raise PublicationProtocolError(f"{metric_id}.direction is invalid.")
        threshold = required(thresholds, metric_id, "concrete_thresholds")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise PublicationProtocolError(f"{metric_id}.threshold must be finite.")
        match direction:
            case "minimum" | "maximum":
                specs.append(EffectMetricSpec(metric_id, float(threshold), direction))
            case unreachable:
                assert_never(unreachable)
    null_case = _effect_case(frozen, "null-voltage-cohorts-v1")
    known_case = _effect_case(frozen, "known-changing-cohorts-v1")
    if null_case.voltage_grid_v != known_case.voltage_grid_v:
        raise PublicationProtocolError("Voltage-effect cases require the same declared grid.")
    return ValidatedEffectProtocol(
        text(required(frozen.payload, "protocol_id", "frozen protocol"), "protocol_id"),
        frozen.protocol_sha256,
        1.0 - _FAMILY_ALPHA / _FAMILY_QUANTITIES,
        float(wilson),
        null_case,
        known_case,
        tuple(specs),
    )
