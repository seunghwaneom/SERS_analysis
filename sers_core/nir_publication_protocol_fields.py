"""Typed JSON field boundaries shared by publication protocol checks."""
from __future__ import annotations

from typing import Final

from .nir_publication_types import JsonObject, JsonValue


DIAGNOSTIC_STATES: Final = frozenset(
    {"fit_evidence", "fit_failed", "malformed", "no_candidate", "numerical_failure"}
)


class PublicationProtocolError(ValueError):
    """A protocol input or publication failure with a concrete diagnostic."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def mapping(value: JsonValue, field: str) -> JsonObject:
    if not isinstance(value, dict):
        raise PublicationProtocolError(f"{field} must be a JSON object.")
    return value


def array(value: JsonValue, field: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise PublicationProtocolError(f"{field} must be a JSON array.")
    return value


def required(data: JsonObject, key: str, field: str) -> JsonValue:
    if key not in data:
        raise PublicationProtocolError(f"{field} is missing required field {key!r}.")
    return data[key]


def text(value: JsonValue, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PublicationProtocolError(f"{field} must be a nonempty string.")
    return value


def integer(value: JsonValue, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PublicationProtocolError(f"{field} must be a nonnegative integer.")
    return value
