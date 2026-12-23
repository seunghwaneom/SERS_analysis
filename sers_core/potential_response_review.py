"""Check reviewed candidates, role settings and the current source identity."""
from __future__ import annotations

import math
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence

from .potential_response_bindings import (
    _binding_dict,
    _cancel,
    verify_potential_response_ancillary_bindings,
)
from .potential_response_types import PotentialResponseSettings, canonical_role

POTENTIAL_RESPONSE_SCHEMA = "sers-potential-response/v1"
POTENTIAL_RESPONSE_REVIEW_SCHEMA = "sers-potential-response-review/v1"
POTENTIAL_RESPONSE_CALIBRATION_STATUS = "observed_profile_uncalibrated"


def _candidate_ids(review: Mapping[str, Any]) -> set[str]:
    candidate_set = review.get("candidate_set", {})
    if not isinstance(candidate_set, Mapping):
        return set()
    candidates = candidate_set.get("candidates", ())
    if not isinstance(candidates, (tuple, list)):
        return set()
    return {
        str(item.get("candidate_id"))
        for item in candidates
        if isinstance(item, Mapping) and item.get("candidate_id") is not None
    }


def _review_hash(review: Mapping[str, Any]) -> str | None:
    value = review.get("input_sha256")
    if value is None and isinstance(review.get("source_review"), Mapping):
        value = review["source_review"].get("input_sha256")
    return value if isinstance(value, str) else None


def validate_potential_response_review(
    review: Mapping[str, Any],
    *,
    require_discovery: bool = True,
) -> Mapping[str, Any]:
    """Validate the immutable shape of a potential source/candidate review."""
    if not isinstance(review, Mapping):
        raise ValueError("Potential-response review must be a JSON object")
    schema = review.get("schema_version")
    if require_discovery and schema != POTENTIAL_RESPONSE_REVIEW_SCHEMA:
        raise ValueError("Unsupported potential-response review schema")
    digest = _review_hash(review)
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError(
            "Potential-response review is missing a lowercase input_sha256"
        )
    source_review = review.get("source_review")
    if source_review is not None and not isinstance(source_review, Mapping):
        raise ValueError("Potential-response source_review must be an object")
    ancillary = review.get("ancillary_bindings")
    if ancillary is not None:
        if not isinstance(ancillary, (tuple, list)):
            raise ValueError("Potential-response ancillary_bindings must be an array")
        for binding in ancillary:
            _binding_dict(binding)
    return review


def review_potential_response_records(
    records: Sequence[Any],
    *,
    window_cm1: Sequence[float] = (1700.0, 2400.0),
    cancel_check: Any = None,
) -> dict[str, Any]:
    """Run source review and existing candidate discovery without fitting."""
    _cancel(cancel_check)
    try:
        low, high = (float(value) for value in window_cm1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Potential-response window must contain two finite numbers"
        ) from exc
    if not math.isfinite(low) or not math.isfinite(high) or not low < high:
        raise ValueError(
            "Potential-response window must be finite and strictly increasing"
        )
    from .potential_response_inputs import discover_potential_response_candidates

    review = discover_potential_response_candidates(
        tuple(records), (low, high), cancel_check=cancel_check
    )
    _cancel(cancel_check)
    validate_potential_response_review(review)
    # Detach the payload before it reaches a UI state object.  This prevents a
    # caller from changing candidate/source evidence after its hash is bound.
    return deepcopy(dict(review))


def validate_potential_response_settings(
    settings: PotentialResponseSettings,
    review: Mapping[str, Any],
    *,
    require_confirmation: bool = True,
) -> None:
    """Require explicit role/candidate confirmation against one review hash."""
    if not isinstance(settings, PotentialResponseSettings):
        raise TypeError("settings must be PotentialResponseSettings")
    validate_potential_response_review(review)
    digest = _review_hash(review)
    bound = getattr(settings, "review_input_sha256", None)
    if require_confirmation and not bound:
        raise ValueError(
            "Potential-response run requires settings.review_input_sha256 from an explicit review"
        )
    if bound != digest:
        raise ValueError("source/metadata changed since role review; result is stale")
    reviewed_window = review.get("window_cm1")
    if isinstance(reviewed_window, (tuple, list)):
        try:
            reviewed_window = tuple(float(value) for value in reviewed_window)
        except (TypeError, ValueError) as exc:
            raise ValueError("Potential-response review window is invalid") from exc
        if reviewed_window != tuple(settings.window_cm1):
            raise ValueError(
                "Potential-response settings window differs from the reviewed window"
            )
    bands = tuple(getattr(settings, "bands", ()))
    if require_confirmation and not bands:
        raise ValueError(
            "Potential-response run requires at least one explicitly confirmed band"
        )
    candidates = _candidate_ids(review)
    for band in bands:
        candidate_id = getattr(band, "candidate_id", None)
        confirmed_by = getattr(band, "confirmed_by", None)
        origin = str(getattr(band, "origin", "automatic")).strip().casefold()
        rationale = getattr(band, "rationale", "")
        role = canonical_role(getattr(band, "role", ""))
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("Every potential-response band requires a candidate_id")
        if not isinstance(confirmed_by, str) or not confirmed_by.strip():
            raise ValueError(f"Band {role} requires an explicit confirmed_by value")
        if origin == "manual":
            if not isinstance(rationale, str) or not rationale.strip():
                raise ValueError(f"Manual band {role} requires a nonblank rationale")
        elif candidate_id not in candidates:
            raise ValueError(
                f"Band {role} references candidate not present in the reviewed candidate set: {candidate_id}"
            )
    source_review = review.get("source_review", {})
    if isinstance(source_review, Mapping):
        status = source_review.get("calibration_status")
        if status not in {None, POTENTIAL_RESPONSE_CALIBRATION_STATUS}:
            raise ValueError(
                "Potential-response input review has an unsupported calibration status"
            )


def verify_potential_response_source_current(
    review: Mapping[str, Any],
    *,
    cancel_check: Any = None,
) -> None:
    """Re-hash every file-backed source in a review before publishing results."""
    validate_potential_response_review(review)
    source_review = review.get("source_review", {})
    rows = (
        source_review.get("records", ()) if isinstance(source_review, Mapping) else ()
    )
    for row in rows:
        _cancel(cancel_check)
        if not isinstance(row, Mapping):
            continue
        expected = row.get("raw_file_sha256")
        if expected is None:
            # Explicit in-memory raw records have no file bytes to attest.
            continue
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(character not in "0123456789abcdef" for character in expected)
        ):
            raise ValueError(
                "Potential-response source review contains an invalid raw file hash"
            )
        source_id = row.get("source_id", row.get("record_id"))
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(
                "Potential-response source review is missing a file identity"
            )
        path = Path(source_id)
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"Potential-response source is missing or became a symlink: {source_id}"
            )
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"Potential-response source changed since review: {source_id}"
            )
    ancillary = review.get("ancillary_bindings", ())
    if ancillary:
        if not isinstance(ancillary, (tuple, list)):
            raise ValueError("Potential-response ancillary_bindings must be an array")
        verify_potential_response_ancillary_bindings(
            ancillary, cancel_check=cancel_check
        )
    _cancel(cancel_check)
