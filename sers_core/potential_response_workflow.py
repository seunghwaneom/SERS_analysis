"""Run reviewed potential-response fits and publish their review files."""
from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

from .potential_response_bindings import (
    PotentialJSONFileBinding,
    _cancel,
    attach_potential_response_ancillary_bindings,
    load_potential_response_metadata,
    load_potential_response_metadata_with_provenance,
    load_potential_response_settings,
    load_potential_response_settings_with_provenance,
    verify_potential_response_ancillary_bindings,
)
from .potential_response_result_checks import validate_potential_response_result
from .potential_response_review import (
    POTENTIAL_RESPONSE_CALIBRATION_STATUS,
    POTENTIAL_RESPONSE_REVIEW_SCHEMA,
    POTENTIAL_RESPONSE_SCHEMA,
    review_potential_response_records,
    validate_potential_response_review,
    validate_potential_response_settings,
    verify_potential_response_source_current,
)
from .potential_response_status import (
    POTENTIAL_RESPONSE_EXIT_CODES,
    potential_response_exit_code,
    potential_response_summary,
)
from .potential_response_types import PotentialResponseResult, PotentialResponseSettings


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
            # Windows rename refuses an existing destination and needs no hard-link
            # support. POSIX rename would overwrite a file created after preflight.
            if os.name == "nt":
                os.rename(temporary, output)
            else:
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
