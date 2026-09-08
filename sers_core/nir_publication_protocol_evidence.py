"""Reconcile completed original-method evidence before protocol freezing."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path

from .nir_publication_diagnostics import _NUMERICAL_SOURCES
from .nir_publication_protocol_fields import (
    DIAGNOSTIC_STATES, PublicationProtocolError, array, integer, mapping, required, text,
)
from .nir_publication_types import JsonObject, JsonValue


def _count_mapping(value: JsonValue, expected: Counter[str], field: str) -> None:
    data = mapping(value, field)
    parsed = {
        text(key, f"{field} key"): integer(item, f"{field}.{key}")
        for key, item in data.items()
    }
    if parsed != dict(expected):
        raise PublicationProtocolError(f"{field} does not reconcile with its items.")


def _validate_inventory(diagnostic: JsonObject) -> set[str]:
    inventory = mapping(required(diagnostic, "inventory", "diagnostic"), "inventory")
    denominator = mapping(required(inventory, "denominator", "inventory"), "inventory.denominator")
    files = array(required(inventory, "files", "inventory"), "inventory.files")
    total = integer(required(denominator, "total_files", "inventory.denominator"), "total_files")
    classified = integer(required(denominator, "classified_files", "inventory.denominator"), "classified_files")
    paths: set[str] = set()
    analysis_paths: set[str] = set()
    classifications: Counter[str] = Counter()
    for index, value in enumerate(files):
        item = mapping(value, f"inventory.files[{index}]")
        path = text(required(item, "path", "inventory file"), f"inventory.files[{index}].path")
        classification = text(required(item, "classification", "inventory file"), "classification")
        if path in paths:
            raise PublicationProtocolError(f"Inventory path is duplicated: {path!r}.")
        paths.add(path)
        classifications[classification] += 1
        if classification == "analysis_asc":
            analysis_paths.add(path)
    if total != len(files) or classified != len(files):
        raise PublicationProtocolError("Inventory denominator does not reconcile.")
    _count_mapping(
        required(inventory, "counts_by_classification", "inventory"),
        classifications, "inventory.counts_by_classification",
    )
    if not analysis_paths:
        raise PublicationProtocolError("Diagnosis contains no analysis sources.")
    return analysis_paths


def _validate_records(diagnostic: JsonObject, analysis_paths: set[str]) -> None:
    records = mapping(required(diagnostic, "records", "diagnostic"), "records")
    denominator = mapping(required(records, "denominator", "records"), "records.denominator")
    items = array(required(records, "items", "records"), "records.items")
    paths: set[str] = set()
    states: Counter[str] = Counter()
    malformed = 0
    for index, value in enumerate(items):
        item = mapping(value, f"records.items[{index}]")
        path = text(required(item, "path", "record"), "record.path")
        state = text(required(item, "diagnostic_state", "record"), "record.diagnostic_state")
        if path in paths or state not in DIAGNOSTIC_STATES:
            raise PublicationProtocolError(f"Invalid or duplicate diagnostic record {path!r}.")
        paths.add(path)
        states[state] += 1
        malformed += int(state == "malformed")
        fits = array(required(item, "fits", "record"), "record.fits")
        successes: list[bool] = []
        for fit_value in fits:
            fit = mapping(fit_value, "diagnostic fit")
            success = required(fit, "success", "fit")
            if not isinstance(success, bool):
                raise PublicationProtocolError("Every diagnostic fit needs boolean success.")
            successes.append(success)
        if state == "fit_evidence" and not any(successes):
            raise PublicationProtocolError(f"fit_evidence record {path!r} has no successful fit.")
        if state == "fit_failed" and (not successes or any(successes)):
            raise PublicationProtocolError(f"fit_failed record {path!r} is inconsistent.")
        if state not in {"fit_evidence", "fit_failed"} and fits:
            raise PublicationProtocolError(f"Non-fit record {path!r} contains fit evidence.")
        if state != "fit_evidence":
            text(required(item, "reason", "failed/unsupported record"), "record.reason")
    source_count = len(analysis_paths)
    expected = {
        "analysis_sources": source_count,
        "loaded": source_count - malformed,
        "malformed": malformed,
        "accounted": len(items),
    }
    actual = {
        key: integer(required(denominator, key, "records.denominator"), key)
        for key in expected
    }
    if paths != analysis_paths or actual != expected:
        raise PublicationProtocolError("Record admission and accounting do not reconcile.")
    _count_mapping(required(records, "counts_by_state", "records"), states, "records.counts_by_state")


def validate_diagnostic(diagnostic: JsonObject) -> None:
    """Validate completeness and source identity, not scientific fit success."""
    if integer(required(diagnostic, "schema_version", "diagnostic"), "schema_version") != 1:
        raise PublicationProtocolError("Unsupported diagnostic schema_version.")
    if required(diagnostic, "phase", "diagnostic") != "diagnose":
        raise PublicationProtocolError("Evidence is not a diagnosis artifact.")
    if required(diagnostic, "method", "diagnostic") != "ORIGINAL":
        raise PublicationProtocolError("Diagnosis did not use the ORIGINAL method.")
    if required(diagnostic, "status", "diagnostic") != "complete":
        raise PublicationProtocolError("Diagnosis is not complete.")
    _validate_records(diagnostic, _validate_inventory(diagnostic))
    provenance = mapping(required(diagnostic, "provenance", "diagnostic"), "provenance")
    before = mapping(required(provenance, "numerical_source_sha256_before", "provenance"), "before hashes")
    after = mapping(required(provenance, "numerical_source_sha256_after", "provenance"), "after hashes")
    root = Path(__file__).resolve().parents[1]
    try:
        current = {
            relative: sha256((root / relative).read_bytes()).hexdigest()
            for relative in _NUMERICAL_SOURCES
        }
    except OSError as exc:
        raise PublicationProtocolError(f"Could not hash protected numerical sources: {exc}") from exc
    if before != after or before != current:
        raise PublicationProtocolError("Diagnostic numerical hashes do not match current protected sources.")
    if required(provenance, "numerical_sources_unchanged", "provenance") is not True:
        raise PublicationProtocolError("Diagnosis reports changed numerical sources.")
