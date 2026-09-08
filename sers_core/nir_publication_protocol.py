"""Validate and immutably publish a diagnostic-bound numerical protocol."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Final, NoReturn

from .nir_publication_protocol_evidence import validate_diagnostic
from .nir_publication_protocol_fields import (
    DIAGNOSTIC_STATES, PublicationProtocolError, array, integer, mapping, required, text,
)
from .nir_publication_types import JsonObject, JsonValue


_REQUIRED_FIELDS: Final = frozenset({
    "schema_version", "protocol_id", "diagnostic_sha256", "metric_definitions",
    "concrete_thresholds", "validation_cases", "comparison_rules", "exclusion_rules",
})


@dataclass(frozen=True, slots=True)
class FrozenProtocolResult:
    output_path: Path
    payload: JsonObject


def _reject_constant(value: str) -> NoReturn:
    raise PublicationProtocolError(f"JSON contains non-finite number {value}.")


def _pairs(items: list[tuple[str, JsonValue]]) -> JsonObject:
    result: JsonObject = {}
    for key, value in items:
        if key in result:
            raise PublicationProtocolError(f"JSON contains duplicate key {key!r}.")
        result[key] = value
    return result


def read_protocol_json(path: Path, label: str) -> tuple[JsonObject, bytes]:
    """Read strict JSON while retaining exact bytes for its evidence identity."""
    try:
        encoded = path.read_bytes()
        value: JsonValue = json.loads(
            encoded.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_reject_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PublicationProtocolError(f"Could not read {label} {path}: {exc}") from exc
    return mapping(value, label), encoded


def _validate_candidate(candidate: JsonObject, diagnostic_sha256: str) -> None:
    missing = sorted(_REQUIRED_FIELDS - set(candidate))
    if missing:
        raise PublicationProtocolError(f"Protocol is missing fields: {', '.join(missing)}.")
    if "frozen_at" in candidate or "protocol_sha256" in candidate:
        raise PublicationProtocolError("Protocol input cannot contain publication metadata.")
    if integer(required(candidate, "schema_version", "protocol"), "schema_version") != 1:
        raise PublicationProtocolError("Unsupported protocol schema_version.")
    text(required(candidate, "protocol_id", "protocol"), "protocol_id")
    if required(candidate, "diagnostic_sha256", "protocol") != diagnostic_sha256:
        raise PublicationProtocolError("Protocol diagnostic_sha256 does not match exact evidence bytes.")
    definitions = mapping(required(candidate, "metric_definitions", "protocol"), "metric_definitions")
    thresholds = mapping(required(candidate, "concrete_thresholds", "protocol"), "concrete_thresholds")
    if not definitions or set(definitions) != set(thresholds):
        raise PublicationProtocolError("Every defined metric needs exactly one threshold.")
    for metric_id, value in definitions.items():
        definition = mapping(value, f"metric_definitions.{metric_id}")
        text(metric_id, "metric identifier")
        text(required(definition, "unit", "metric definition"), f"{metric_id}.unit")
        direction = text(required(definition, "acceptance_direction", "metric definition"), "direction")
        if direction not in {"minimum", "maximum"}:
            raise PublicationProtocolError(f"{metric_id}.acceptance_direction is invalid.")
        threshold = thresholds[metric_id]
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise PublicationProtocolError(f"Threshold {metric_id!r} must be numeric.")
        if not math.isfinite(threshold):
            raise PublicationProtocolError(f"Threshold {metric_id!r} must be finite.")
    cases = array(required(candidate, "validation_cases", "protocol"), "validation_cases")
    if not cases:
        raise PublicationProtocolError("validation_cases must be nonempty.")
    case_ids: set[str] = set()
    referenced: set[str] = set()
    for index, value in enumerate(cases):
        case = mapping(value, f"validation_cases[{index}]")
        case_id = text(required(case, "case_id", "validation case"), "case_id")
        metric_ids = [
            text(item, f"validation_cases[{index}].metric_ids")
            for item in array(required(case, "metric_ids", "validation case"), "metric_ids")
        ]
        if case_id in case_ids or not metric_ids or len(metric_ids) != len(set(metric_ids)):
            raise PublicationProtocolError("Validation case identifiers and metric references must be unique.")
        if not set(metric_ids) <= set(definitions):
            raise PublicationProtocolError(f"Validation case {case_id!r} references an undefined metric.")
        case_ids.add(case_id)
        referenced.update(metric_ids)
    if referenced != set(definitions):
        raise PublicationProtocolError("Every defined metric must be covered by a validation case.")
    comparison = mapping(required(candidate, "comparison_rules", "protocol"), "comparison_rules")
    if not comparison or required(comparison, "reference_method", "comparison_rules") != "ORIGINAL":
        raise PublicationProtocolError("comparison_rules must use the ORIGINAL reference method.")
    text(required(comparison, "decision", "comparison_rules"), "comparison_rules.decision")
    exclusions = array(required(candidate, "exclusion_rules", "protocol"), "exclusion_rules")
    if not exclusions:
        raise PublicationProtocolError("exclusion_rules must be nonempty.")
    rule_ids: set[str] = set()
    for index, value in enumerate(exclusions):
        rule = mapping(value, f"exclusion_rules[{index}]")
        rule_id = text(required(rule, "rule_id", "exclusion rule"), "rule_id")
        state = text(required(rule, "diagnostic_state", "exclusion rule"), "diagnostic_state")
        if rule_id in rule_ids or state not in DIAGNOSTIC_STATES:
            raise PublicationProtocolError("Exclusion rules contain an invalid or duplicate rule.")
        rule_ids.add(rule_id)


def freeze_publication_protocol(output_dir: Path, protocol_input: Path) -> FrozenProtocolResult:
    """Validate evidence and publish frozen-protocol.json without replacement."""
    destination = output_dir.expanduser().resolve()
    output_path = destination / "frozen-protocol.json"
    if os.path.lexists(output_path):
        raise PublicationProtocolError(f"Frozen protocol already exists: {output_path}")
    diagnostic, diagnostic_bytes = read_protocol_json(destination / "diagnostic.json", "diagnostic")
    candidate, _ = read_protocol_json(protocol_input.expanduser().resolve(), "protocol input")
    validate_diagnostic(diagnostic)
    _validate_candidate(candidate, sha256(diagnostic_bytes).hexdigest())
    projection: JsonObject = {**candidate, "frozen_at": datetime.now(timezone.utc).isoformat()}
    canonical = json.dumps(
        projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    payload: JsonObject = {**projection, "protocol_sha256": sha256(canonical).hexdigest()}
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".frozen-protocol.", suffix=".tmp", dir=destination,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_path, output_path)
    except FileExistsError as exc:
        raise PublicationProtocolError(f"Frozen protocol already exists: {output_path}") from exc
    except OSError as exc:
        raise PublicationProtocolError(f"Could not publish frozen protocol: {exc}") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return FrozenProtocolResult(output_path, payload)
