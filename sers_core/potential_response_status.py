"""Map reviewed fit outcomes to CLI exit codes and finite status summaries."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .potential_response_review import POTENTIAL_RESPONSE_CALIBRATION_STATUS, _candidate_ids, _review_hash

POTENTIAL_RESPONSE_EXIT_CODES = {
    "complete": 0,
    "converged": 0,
    "reviewed": 0,
    "partial": 4,
    "partial_failure": 4,
    "failed": 1,
    "fit_failed": 1,
    "cancelled": 130,
    "canceled": 130,
}


def potential_response_exit_code(result_or_status: Any) -> int:
    """Map review/run status to a stable process exit code."""
    if isinstance(result_or_status, str):
        status = result_or_status
    else:
        payload = (
            result_or_status.to_payload()
            if hasattr(result_or_status, "to_payload")
            else result_or_status
        )
        status = payload.get("status") if isinstance(payload, Mapping) else None
    return POTENTIAL_RESPONSE_EXIT_CODES.get(str(status).casefold(), 1)


def potential_response_summary(
    *,
    status: str,
    review: Mapping[str, Any] | None = None,
    result: Any = None,
    review_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return finite scalar fields suitable for one-line CLI output."""
    payload: Mapping[str, Any] = {}
    if result is not None:
        payload = result.to_payload() if hasattr(result, "to_payload") else result
        if not isinstance(payload, Mapping):
            payload = {}
    source_review = (
        review.get("source_review", {}) if isinstance(review, Mapping) else {}
    )
    if not isinstance(source_review, Mapping):
        source_review = {}
    candidate_count = len(_candidate_ids(review)) if isinstance(review, Mapping) else 0
    ancillary_bindings = (
        review.get("ancillary_bindings", ()) if isinstance(review, Mapping) else ()
    )
    records = source_review.get("records", ())
    exclusions = source_review.get("exclusions", ())
    groups = payload.get("groups", ()) if isinstance(payload, Mapping) else ()
    metadata_conflicts = 0
    unverified_metadata = 0
    metadata_seen = False
    if isinstance(records, (tuple, list)):
        for record in records:
            evidence = (
                record.get("metadata_evidence") if isinstance(record, Mapping) else None
            )
            if not isinstance(evidence, Mapping):
                continue
            metadata_seen = True
            conflicts = evidence.get("conflicts", ())
            unverified = evidence.get("unverified", ())
            metadata_conflicts += (
                len(conflicts) if isinstance(conflicts, (tuple, list)) else 0
            )
            unverified_metadata += (
                len(unverified) if isinstance(unverified, (tuple, list)) else 0
            )
    provenance = payload.get("provenance", {})
    if not isinstance(provenance, Mapping):
        provenance = {}
    summary: dict[str, Any] = {
        "status": str(status),
        "exit_code": potential_response_exit_code(status),
        "calibration_status": POTENTIAL_RESPONSE_CALIBRATION_STATUS,
        "record_count": len(records) if isinstance(records, (tuple, list)) else 0,
        "candidate_count": candidate_count,
        "ancillary_binding_count": (
            len(ancillary_bindings)
            if isinstance(ancillary_bindings, (tuple, list))
            else 0
        ),
        "excluded_count": (
            len(exclusions) if isinstance(exclusions, (tuple, list)) else 0
        ),
        "group_count": len(groups) if isinstance(groups, (tuple, list)) else 0,
        "metadata_conflict_count": metadata_conflicts if metadata_seen else None,
        "unverified_metadata_count": unverified_metadata if metadata_seen else None,
        "input_sha256": (
            _review_hash(review)
            if isinstance(review, Mapping)
            else provenance.get("input_sha256")
        ),
        "settings_sha256": payload.get("settings_sha256"),
        "validation_status": (
            payload.get("validation", {}).get("status")
            if isinstance(payload.get("validation"), Mapping)
            else None
        ),
        "bootstrap_replicates": (
            payload.get("validation", {}).get("configuration", {}).get("n_replicates")
            if isinstance(payload.get("validation"), Mapping)
            and isinstance(payload.get("validation", {}).get("configuration"), Mapping)
            else 0
        ),
        "review_output": (
            str(Path(review_path).expanduser().resolve()) if review_path else None
        ),
        "report_output": (
            str(Path(report_path).expanduser().resolve()) if report_path else None
        ),
    }
    # Keep only JSON scalar values and reject accidental NaN/Infinity before a
    # caller prints them.  Counts are derived from concrete sequence lengths.
    json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return summary
