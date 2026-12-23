"""Validate JSON field types and required acquisition settings."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .contracts import CLIUsageError


def _staged_json_object(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CLIUsageError(f"{field_name} must be a JSON object.")
    return value


def _staged_closed_object(
    value: object,
    field_name: str,
    allowed_keys: set[str],
) -> Mapping[str, object]:
    data = _staged_json_object(value, field_name)
    unknown = sorted(set(data) - allowed_keys)
    if unknown:
        raise CLIUsageError(
            f"{field_name} contains unknown fields: {', '.join(unknown)}."
        )
    return data


def _staged_required(data: Mapping[str, object], key: str, field_name: str) -> object:
    if key not in data:
        raise CLIUsageError(f"{field_name} is missing required field {key!r}.")
    return data[key]


def _staged_sequence(value: object, field_name: str) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise CLIUsageError(f"{field_name} must be a JSON array.")
    return value


def _staged_number(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
    ):
        raise CLIUsageError(f"{field_name} must be a finite real number.")
    return float(value)


def _staged_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CLIUsageError(f"{field_name} must be an integer.")
    return value


def _staged_string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise CLIUsageError(f"{field_name} must be a string.")
    return value


def _staged_boolean(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise CLIUsageError(f"{field_name} must be boolean.")
    return value


def _staged_optional_number(value: object, field_name: str) -> float | None:
    return None if value is None else _staged_number(value, field_name)


def _staged_pair(value: object, field_name: str) -> tuple[float, float]:
    items = _staged_sequence(value, field_name)
    if len(items) != 2:
        raise CLIUsageError(f"{field_name} must contain exactly two values.")
    return (
        _staged_number(items[0], f"{field_name}[0]"),
        _staged_number(items[1], f"{field_name}[1]"),
    )
