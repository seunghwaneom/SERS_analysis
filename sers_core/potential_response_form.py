"""Lossless form adapter for the guided potential-response controls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields
from typing import Any

from .potential_response_types import (
    BandRole,
    PotentialResponseSettings,
    _json_safe as _settings_json_safe,
)

POTENTIAL_RESPONSE_FORM_SCHEMA = "sers-potential-response-form/v1"

_WRAPPER_FIELDS = frozenset({"schema_version", "settings", "bands"})
_BAND_FIELDS = frozenset(item.name for item in fields(BandRole))
_SETTINGS_FIELDS = frozenset(
    item.name for item in fields(PotentialResponseSettings) if item.name != "bands"
)


def _require_exact_fields(
    value: Mapping[str, Any], expected: frozenset[str], label: str
) -> None:
    unknown = set(value) - expected
    if unknown:
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")
    missing = expected - set(value)
    if missing:
        raise ValueError(f"Missing {label} fields: {sorted(missing)}")


def _validate_review_input_sha256(value: str | None) -> None:
    if value is not None and (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(
            "review_input_sha256 must be a lowercase SHA-256 digest or None"
        )


def new_potential_response_form(
    *, review_input_sha256: str | None = None
) -> dict[str, Any]:
    """Return a complete bandless form populated from dataclass defaults."""
    _validate_review_input_sha256(review_input_sha256)
    settings: dict[str, Any] = {}
    for item in fields(PotentialResponseSettings):
        if item.name == "bands":
            continue
        if item.default is not MISSING:
            default = item.default
        elif item.default_factory is not MISSING:
            default = item.default_factory()
        else:
            raise TypeError(
                f"PotentialResponseSettings.{item.name} has no form default"
            )
        settings[item.name] = default
    settings["review_input_sha256"] = review_input_sha256
    return {
        "schema_version": POTENTIAL_RESPONSE_FORM_SCHEMA,
        "settings": _settings_json_safe(settings),
        "bands": [],
    }


def potential_response_form_from_settings(
    settings: PotentialResponseSettings,
) -> dict[str, Any]:
    """Serialize complete typed settings into the versioned form wrapper."""
    if not isinstance(settings, PotentialResponseSettings):
        raise TypeError("settings must be PotentialResponseSettings")
    payload = settings.to_dict()
    bands = payload.pop("bands")
    return {
        "schema_version": POTENTIAL_RESPONSE_FORM_SCHEMA,
        "settings": payload,
        "bands": bands,
    }


def parse_potential_response_form(
    value: Mapping[str, Any],
    *,
    review_input_sha256: str | None = None,
) -> PotentialResponseSettings:
    """Parse a complete form through the authoritative typed validators."""
    if not isinstance(value, Mapping):
        raise TypeError("Potential-response form must be a mapping")
    _require_exact_fields(value, _WRAPPER_FIELDS, "form wrapper")
    if value["schema_version"] != POTENTIAL_RESPONSE_FORM_SCHEMA:
        raise ValueError(
            f"Unsupported potential-response form schema: {value['schema_version']!r}"
        )

    settings = value["settings"]
    if not isinstance(settings, Mapping):
        raise TypeError("Form settings must be a mapping")
    _require_exact_fields(settings, _SETTINGS_FIELDS, "form settings")

    bands = value["bands"]
    if isinstance(bands, (str, bytes, bytearray)) or not isinstance(bands, Sequence):
        raise TypeError("Form bands must be a sequence")
    typed_bands: list[BandRole] = []
    for index, row in enumerate(bands):
        if not isinstance(row, Mapping):
            raise TypeError(f"Form bands[{index}] must be a mapping")
        _require_exact_fields(row, _BAND_FIELDS, f"form bands[{index}]")
        typed_bands.append(BandRole.from_dict(row))

    _validate_review_input_sha256(review_input_sha256)
    payload = dict(settings)
    payload_review_sha256 = payload["review_input_sha256"]
    if (
        review_input_sha256 is not None
        and payload_review_sha256 is not None
        and payload_review_sha256 != review_input_sha256
    ):
        raise ValueError(
            "Form review_input_sha256 conflicts with the current review hash"
        )
    if review_input_sha256 is not None:
        payload["review_input_sha256"] = review_input_sha256
    payload["bands"] = tuple(typed_bands)
    return PotentialResponseSettings.from_dict(payload)


__all__ = [
    "POTENTIAL_RESPONSE_FORM_SCHEMA",
    "new_potential_response_form",
    "potential_response_form_from_settings",
    "parse_potential_response_form",
]
