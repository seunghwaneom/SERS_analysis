"""Shared review/run/export seams for the opt-in potential-response task.

This module is intentionally independent of the staged NIR analysis plan.  It
contains the small amount of adapter logic shared by the command line and
browser surfaces: strict JSON loading, candidate-review binding, cancellation-
safe review publication, and finite scalar status summaries.  Numerical work
is delegated to :mod:`sers_core.potential_response`; report generation is
performed by :mod:`sers_core.potential_response_reporting`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .potential_response_types import (
    PotentialResponseResult,
    PotentialResponseSettings,
    canonical_role,
)

POTENTIAL_RESPONSE_SCHEMA = "sers-potential-response/v1"
POTENTIAL_RESPONSE_REVIEW_SCHEMA = "sers-potential-response-review/v1"
POTENTIAL_RESPONSE_CALIBRATION_STATUS = "observed_profile_uncalibrated"


# A task status is deliberately mapped to process codes here, rather than
# borrowing staged lifecycle codes.  This keeps partial/failed/cancelled runs
# visible to shell callers and makes the mapping testable without fitting.
@dataclass(frozen=True, slots=True)
class PotentialJSONFileBinding:
    """Immutable byte identity for a settings/metadata JSON source file."""

    field: str
    path: str
    sha256: str
    byte_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field.strip():
            raise ValueError("Potential JSON binding field must be non-empty")
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("Potential JSON binding path must be non-empty")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
        ):
            raise ValueError("Potential JSON binding sha256 must be lowercase SHA-256")
        if type(self.byte_size) is not int or self.byte_size < 0:
            raise ValueError("Potential JSON binding byte_size must be non-negative")
        object.__setattr__(self, "field", self.field.strip())
        object.__setattr__(
            self, "path", str(Path(self.path).expanduser().resolve(strict=False))
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "path": self.path,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
        }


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


def _cancel(cancel_check: Any) -> None:
    if cancel_check is not None:
        cancel_check()


def _normalise_json_object(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must contain a JSON object")
    try:
        encoded = json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        parsed = json.loads(encoded)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{field_name} must contain finite JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must contain a JSON object")
    return parsed


def _read_json_argument_with_binding(
    value: Any,
    field_name: str,
) -> tuple[dict[str, Any], PotentialJSONFileBinding | None]:
    """Read one JSON object and retain byte identity for file-backed input."""
    if isinstance(value, Mapping):
        return _normalise_json_object(value, field_name), None
    if value is None:
        raise ValueError(f"{field_name} is required")
    if isinstance(value, Path):
        candidate = value.expanduser()
        is_inline = False
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} must not be empty")
        # Prefer inline JSON, but preserve valid relative paths whose names
        # happen to begin with a JSON delimiter.
        is_inline = text.startswith("{") or text.startswith("[")
        candidate = None
        if is_inline:
            try:
                probe = Path(text).expanduser()
                if probe.is_file():
                    candidate, is_inline = probe, False
            except OSError:
                pass
        else:
            candidate = Path(text).expanduser()
    else:
        raise ValueError(f"{field_name} must be a JSON object, path, or JSON text")

    if candidate is not None:
        try:
            if candidate.is_symlink():
                raise ValueError(
                    f"{field_name} source symlink must be resolved explicitly"
                )
            if candidate.is_file():
                path = candidate.resolve(strict=True)
                raw = path.read_bytes()
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"{field_name} must be a readable JSON object"
                    ) from exc
                payload = _normalise_json_object(parsed, field_name)
                return payload, PotentialJSONFileBinding(
                    field=field_name,
                    path=str(path),
                    sha256=sha256(raw).hexdigest(),
                    byte_size=len(raw),
                )
        except OSError as exc:
            raise ValueError(f"{field_name} must be a readable JSON object") from exc

    # Non-file strings are accepted only when they themselves contain JSON.
    text = str(value).strip()
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a readable JSON object or file path"
        ) from exc
    return _normalise_json_object(parsed, field_name), None


def _read_json_argument(value: Any, field_name: str) -> Mapping[str, Any]:
    payload, _binding = _read_json_argument_with_binding(value, field_name)
    return payload


def load_potential_response_settings_with_provenance(
    value: Any,
) -> tuple[PotentialResponseSettings, PotentialJSONFileBinding | None]:
    """Load settings and retain a binding when the input is a JSON file."""
    if isinstance(value, PotentialResponseSettings):
        return value, None
    payload, binding = _read_json_argument_with_binding(value, "settings")
    return PotentialResponseSettings.from_dict(payload), binding


def load_potential_response_settings(value: Any) -> PotentialResponseSettings:
    """Load and validate a frozen potential-response settings object."""
    settings, _binding = load_potential_response_settings_with_provenance(value)
    return settings


def load_potential_response_metadata_with_provenance(
    value: Any,
) -> tuple[dict[str, Any], PotentialJSONFileBinding | None]:
    """Load metadata overrides and retain a binding for file-backed JSON."""
    if value is None:
        return {}, None
    payload, binding = _read_json_argument_with_binding(value, "metadata")
    return payload, binding


def load_potential_response_metadata(value: Any) -> dict[str, Any]:
    """Load optional metadata overrides as a detached finite JSON object."""
    payload, _binding = load_potential_response_metadata_with_provenance(value)
    return payload


def _binding_dict(
    value: PotentialJSONFileBinding | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(value, PotentialJSONFileBinding):
        return value.to_dict()
    if not isinstance(value, Mapping):
        raise ValueError("Potential ancillary binding must be an object")
    required = {"field", "path", "sha256", "byte_size"}
    missing = required - set(value)
    if missing:
        raise ValueError(f"Potential ancillary binding is missing {sorted(missing)[0]}")
    binding = PotentialJSONFileBinding(
        field=str(value["field"]),
        path=str(value["path"]),
        sha256=str(value["sha256"]),
        byte_size=value["byte_size"],
    )
    return binding.to_dict()


def verify_potential_response_ancillary_bindings(
    bindings: Sequence[PotentialJSONFileBinding | Mapping[str, Any]],
    *,
    cancel_check: Any = None,
) -> None:
    """Recheck settings/metadata JSON bytes before each lifecycle boundary."""
    for value in bindings:
        _cancel(cancel_check)
        binding = _binding_dict(value)
        path = Path(binding["path"])
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"Potential ancillary file changed since capture: {binding['field']} is missing or symlinked"
            )
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(
                f"Potential ancillary file changed since capture: {binding['field']} is unreadable"
            ) from exc
        actual = sha256(raw).hexdigest()
        if len(raw) != binding["byte_size"] or actual != binding["sha256"]:
            raise ValueError(
                f"Potential ancillary file changed since capture: {binding['field']} ({path})"
            )
    _cancel(cancel_check)


def attach_potential_response_ancillary_bindings(
    review: Mapping[str, Any],
    bindings: Sequence[PotentialJSONFileBinding | Mapping[str, Any]],
) -> dict[str, Any]:
    """Attach detached ancillary identities without changing input_sha256."""
    output = deepcopy(dict(review))
    values = [_binding_dict(value) for value in bindings]
    if values:
        output["ancillary_bindings"] = values
    else:
        output.pop("ancillary_bindings", None)
    return output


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


def run_reviewed_potential_response(
    records: Sequence[Any],
    settings: PotentialResponseSettings,
    review: Mapping[str, Any],
    *,
    cancel_check: Any = None,
) -> PotentialResponseResult:
    """Run the solver from a reviewed immutable input snapshot, never discovery."""
    validate_potential_response_settings(settings, review)
    verify_potential_response_source_current(review, cancel_check=cancel_check)
    _cancel(cancel_check)
    from .potential_response import run_potential_response

    result = run_potential_response(tuple(records), settings, cancel_check=cancel_check)
    if not isinstance(result, PotentialResponseResult):
        raise TypeError("run_potential_response returned an invalid immutable result")
    _cancel(cancel_check)
    verify_potential_response_source_current(review, cancel_check=cancel_check)
    ancillary = review.get("ancillary_bindings", ())
    if ancillary:
        payload = result.to_payload()
        payload["ancillary_bindings"] = deepcopy(list(ancillary))
        provenance = payload.get("provenance", {})
        if not isinstance(provenance, Mapping):
            provenance = {}
        provenance = deepcopy(dict(provenance))
        provenance["ancillary_bindings"] = deepcopy(list(ancillary))
        payload["provenance"] = provenance
        result = PotentialResponseResult(payload)
    _cancel(cancel_check)
    return result


def validate_potential_response_result(
    result: PotentialResponseResult,
    settings: PotentialResponseSettings,
    *,
    n_replicates: int = 0,
    block_size: int = 8,
    seed: int | None = None,
    shared_across_voltages: bool = False,
    model_id: str | None = None,
    cancel_check: Any = None,
) -> PotentialResponseResult:
    """Attach an explicit optional bootstrap ledger to a detached result.

    ``n_replicates=0`` is the default and records that validation was not
    requested.  Positive replicates use the residual moving-block protocol;
    every returned payload retains the original fitting provenance and remains
    an observed-profile, conditional result.
    """
    if not isinstance(result, PotentialResponseResult):
        raise TypeError("result must be PotentialResponseResult")
    if not isinstance(settings, PotentialResponseSettings):
        raise TypeError("settings must be PotentialResponseSettings")
    if type(n_replicates) is not int or n_replicates < 0:
        raise ValueError("n_replicates must be a non-negative integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed must be a non-negative integer or None")
    if type(shared_across_voltages) is not bool:
        raise TypeError("shared_across_voltages must be boolean")
    if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
        raise ValueError("model_id must be a non-empty string or None")
    _cancel(cancel_check)
    payload = result.to_payload()
    payload_settings = payload.get("settings")
    if not isinstance(payload_settings, Mapping):
        raise ValueError("Potential-response result is missing frozen settings")
    payload_settings_hash = payload.get("settings_sha256")
    if payload_settings_hash != settings.settings_hash:
        raise ValueError(
            "Potential-response validation settings do not match the fitted result"
        )
    provenance = payload.get("provenance", {})
    if not isinstance(provenance, Mapping):
        raise ValueError("Potential-response result is missing provenance")
    input_sha256 = provenance.get("input_sha256", payload.get("input_sha256"))
    if (
        not isinstance(input_sha256, str)
        or len(input_sha256) != 64
        or any(character not in "0123456789abcdef" for character in input_sha256)
    ):
        raise ValueError("Potential-response result is missing a valid input_sha256")
    bound = getattr(settings, "review_input_sha256", None)
    if bound is not None and bound != input_sha256:
        raise ValueError(
            "Potential-response validation input hash does not match settings"
        )
    audit = payload.get("audit", payload.get("input_audit"))
    source_review = (
        {
            "schema_version": POTENTIAL_RESPONSE_REVIEW_SCHEMA,
            "input_sha256": input_sha256,
            "source_review": audit,
        }
        if isinstance(audit, Mapping)
        else None
    )
    if source_review is not None:
        verify_potential_response_source_current(
            source_review, cancel_check=cancel_check
        )
    ancillary = payload.get(
        "ancillary_bindings", provenance.get("ancillary_bindings", ())
    )
    if ancillary:
        if not isinstance(ancillary, (tuple, list)):
            raise ValueError("Potential-response ancillary_bindings must be an array")
        verify_potential_response_ancillary_bindings(
            ancillary, cancel_check=cancel_check
        )

    groups = payload.get("groups", [])
    if model_id is not None and isinstance(groups, list):
        missing_model = [
            str(group.get("group_id", "unknown"))
            for group in groups
            if isinstance(group, Mapping)
            and (
                not isinstance(group.get("models"), Mapping)
                or model_id not in group.get("models", {})
            )
        ]
        if missing_model:
            raise ValueError(
                f"Bootstrap model {model_id!r} is unavailable in groups: {missing_model}"
            )
    configuration: dict[str, Any] = {
        "method": "moving_block_residual_bootstrap",
        "n_replicates": n_replicates,
        "block_size": block_size,
        "seed": seed,
        "shared_across_voltages": shared_across_voltages,
        "model_id": model_id,
        "input_sha256": input_sha256,
        "settings_sha256": settings.settings_hash,
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
    }
    if n_replicates == 0:
        ledger: dict[str, Any] = {
            "status": "not_requested",
            "reason": "n_replicates_zero",
            "n_requested": 0,
            "replicates": [],
            "input_sha256": input_sha256,
            "settings_sha256": settings.settings_hash,
        }
    else:
        if shared_across_voltages and isinstance(groups, list):
            # Shared residual blocks only make sense when the selected model
            # sees the same native coordinate grid at every voltage.
            for group in groups:
                if not isinstance(group, Mapping):
                    continue
                models = group.get("models", {})
                if not isinstance(models, Mapping) or not models:
                    continue
                selected = (
                    models.get(model_id)
                    if model_id is not None
                    else next(iter(models.values()))
                )
                selected_records = (
                    selected.get("records", []) if isinstance(selected, Mapping) else []
                )
                reference_x: np.ndarray | None = None
                reference_indices: np.ndarray | None = None
                for record in (
                    selected_records if isinstance(selected_records, list) else []
                ):
                    if not isinstance(record, Mapping):
                        continue
                    x = np.asarray(record.get("x", ()), dtype=float)
                    indices = np.asarray(record.get("native_indices", ()), dtype=int)
                    if reference_x is None:
                        reference_x, reference_indices = x, indices
                    elif (
                        x.shape != reference_x.shape
                        or not np.array_equal(x, reference_x)
                        or indices.shape != reference_indices.shape
                        or not np.array_equal(indices, reference_indices)
                    ):
                        raise ValueError(
                            "shared_across_voltages requires compatible native grids"
                        )
        from .potential_response_uncertainty import moving_block_bootstrap

        _cancel(cancel_check)
        ledger = moving_block_bootstrap(
            payload,
            settings,
            n_replicates=n_replicates,
            block_size=block_size,
            seed=seed,
            shared_across_voltages=shared_across_voltages,
            model_id=model_id,
            cancel_check=cancel_check,
        )
        if not isinstance(ledger, Mapping):
            raise TypeError("moving_block_bootstrap returned an invalid ledger")
        ledger = dict(ledger)
    configuration["seed"] = ledger.get("seed", seed)
    configuration["model_id"] = ledger.get("model_id", model_id)
    validation = {
        "schema_version": "sers-potential-response-validation/v1",
        "status": (
            "not_requested"
            if n_replicates == 0
            else str(ledger.get("status", "available"))
        ),
        "configuration": configuration,
        "input_sha256": input_sha256,
        "settings_sha256": settings.settings_hash,
        "bootstrap_ledger": deepcopy(dict(ledger)),
        "calibration_status": "observed_profile_uncalibrated",
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
        "interval_claim": "none",
    }
    payload["validation"] = validation
    if source_review is not None:
        verify_potential_response_source_current(
            source_review, cancel_check=cancel_check
        )
    _cancel(cancel_check)
    return PotentialResponseResult(payload)


def write_potential_response_review(
    review: Mapping[str, Any],
    destination: str | Path,
    *,
    cancel_check: Any = None,
) -> Path:
    """Atomically write one new review file; existing paths are never replaced."""
    validate_potential_response_review(review)
    output = Path(destination).expanduser().resolve()
    if os.path.lexists(str(output)):
        raise FileExistsError(
            f"Potential-response review output already exists: {output}"
        )
    if output.name in {"", ".", ".."}:
        raise ValueError("Potential-response review output must be a file")
    for parent in output.parents:
        if parent.exists() and not parent.is_dir():
            raise OSError(
                f"Potential-response review output parent is not a directory: {parent}"
            )
    _cancel(cancel_check)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        deepcopy(dict(review)),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=str(output.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _cancel(cancel_check)
        try:
            os.link(temporary, output)
        except FileExistsError as error:
            raise FileExistsError(
                f"Potential-response review output already exists: {output}"
            ) from error
        if os.name != "nt":
            directory_fd = os.open(output.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return output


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


__all__ = [
    "POTENTIAL_RESPONSE_CALIBRATION_STATUS",
    "POTENTIAL_RESPONSE_EXIT_CODES",
    "POTENTIAL_RESPONSE_REVIEW_SCHEMA",
    "POTENTIAL_RESPONSE_SCHEMA",
    "load_potential_response_metadata",
    "load_potential_response_metadata_with_provenance",
    "load_potential_response_settings",
    "load_potential_response_settings_with_provenance",
    "potential_response_exit_code",
    "potential_response_summary",
    "review_potential_response_records",
    "run_reviewed_potential_response",
    "validate_potential_response_review",
    "validate_potential_response_result",
    "verify_potential_response_ancillary_bindings",
    "verify_potential_response_source_current",
    "attach_potential_response_ancillary_bindings",
    "PotentialJSONFileBinding",
    "validate_potential_response_settings",
    "write_potential_response_review",
]
