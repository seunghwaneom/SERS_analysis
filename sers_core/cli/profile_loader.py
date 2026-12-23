"""Resolve built-in and external acquisition profiles."""
from __future__ import annotations

import json
from pathlib import Path

from sers_core.types import AcquisitionProfile, AcquisitionProfileSourceKind

from .contracts import CLIUsageError
from .profile_json import _staged_json_object
from .profile_schema import _profile_from_staged_json


def _load_staged_acquisition_profile(
    source: str,
) -> tuple[AcquisitionProfile, AcquisitionProfileSourceKind]:
    from sers_core.config import (
        BUILT_IN_ACQUISITION_PROFILE_ID,
        RECOMMENDED_ACQUISITION_PROFILE_ID,
        STABLE_ACQUISITION_PROFILE_ID,
        built_in_acquisition_profile,
    )

    source_text = str(source).strip()
    if source_text in {
        BUILT_IN_ACQUISITION_PROFILE_ID,
        STABLE_ACQUISITION_PROFILE_ID,
        RECOMMENDED_ACQUISITION_PROFILE_ID,
    }:
        return built_in_acquisition_profile(source_text), "built_in"
    path = Path(source_text).expanduser()
    if not path.is_file():
        raise CLIUsageError(
            f"Unknown acquisition profile ID or JSON path: {source_text!r}."
        )

    def reject_duplicate_keys(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in items:
            if key in result:
                raise CLIUsageError(
                    f"Acquisition profile JSON contains duplicate key {key!r}."
                )
            result[key] = item
        return result

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CLIUsageError(
            f"Could not read acquisition profile JSON {path}: {exc}"
        ) from exc
    data = _staged_json_object(payload, "acquisition profile")
    if "artifact_type" in data:
        if data["artifact_type"] != "acquisition_profile":
            raise CLIUsageError(
                f"Unsupported acquisition profile artifact_type: {data['artifact_type']!r}."
            )
        data = {key: item for key, item in data.items() if key != "artifact_type"}
    return _profile_from_staged_json(data), "file"


def load_staged_acquisition_profile(source: str | Path):
    """Return the validated acquisition profile named by an ID or JSON path.

    The desktop console calls this on its injected core module so profile
    parsing is never duplicated.  It preserves the parser's own error detail and
    reports it as ``ValueError`` for GUI use.
    """
    try:
        profile, _source_kind = _load_staged_acquisition_profile(str(source))
    except CLIUsageError as exc:
        raise ValueError(str(exc)) from exc
    return profile


def _thaw_staged_json(value: object) -> object:
    if isinstance(value, tuple):
        if all(
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            for item in value
        ):
            return {item[0]: _thaw_staged_json(item[1]) for item in value}
        return [_thaw_staged_json(item) for item in value]
    return value
