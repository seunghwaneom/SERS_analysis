"""Closed JSON schema primitives for CPA numerical evidence."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import json
import math
import re
from typing import Never, assert_never

from .types import FrozenJsonMap, canonical_json_bytes, freeze_json_mapping

type JsonValue = (
    None | bool | int | float | str
    | list[JsonValue]
    | tuple[JsonValue, ...]
    | Mapping[str, JsonValue]
)

_CC_SCHEMA = "sers-cpa-cc-evidence/v1"
_CN_SCHEMA = "sers-cpa-cn-evidence/v1"
_EXECUTION_SCHEMA = "sers-cpa-execution-spec/v1"
_IDENTITY_SCHEMA = "sers-cpa-unit-identity/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

class _Availability(StrEnum):
    UNAVAILABLE = "unavailable"
    FINITE = "finite"
    NONFINITE = "nonfinite"

class _Nonfinite(StrEnum):
    NAN = "nan"
    POSITIVE_INFINITY = "positive_infinity"
    NEGATIVE_INFINITY = "negative_infinity"

class _ValueKind(StrEnum):
    NULL = "null"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    TUPLE = "tuple"
    LIST = "list"
    MAPPING = "mapping"

@dataclass(frozen=True, slots=True)
class _CodecError(ValueError):
    location: str
    reason: str

    def __str__(self) -> str:
        return f"{self.location}: {self.reason}"

def _fail(location: str, reason: str) -> Never:
    raise _CodecError(location, reason)

def _sha(value: str, location: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        _fail(location, "must be a full lowercase SHA-256 digest")

def _frozen_map(value: FrozenJsonMap | Mapping[str, JsonValue], location: str) -> FrozenJsonMap:
    if isinstance(value, Mapping):
        try:
            return freeze_json_mapping(value)
        except (TypeError, ValueError) as exc:
            _fail(location, str(exc))
    if not isinstance(value, tuple) or any(
        not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str)
        for item in value
    ):
        _fail(location, "must be a canonical FrozenJsonMap or mapping")
    if tuple(sorted(value, key=lambda item: item[0])) != value:
        _fail(location, "FrozenJsonMap keys must use canonical order")
    if not value:
        return value
    try:
        plain = json.loads(canonical_json_bytes(value))
        if not isinstance(plain, Mapping):
            _fail(location, "canonical form must be an object")
        return freeze_json_mapping(plain)
    except (TypeError, ValueError) as exc:
        _fail(location, str(exc))

def _plain_frozen(value: FrozenJsonMap) -> dict[str, JsonValue]:
    parsed = json.loads(canonical_json_bytes(value))
    if not isinstance(parsed, dict):
        _fail("FrozenJsonMap", "canonical form must be an object")
    return parsed

def _pairs(items: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in items:
        if key in result:
            _fail("JSON", f"duplicate key {key!r}")
        result[key] = value
    return result

def _parse_canonical_json(payload: bytes, location: str) -> Mapping[str, JsonValue]:
    if type(payload) is not bytes or not payload:
        _fail(location, "must be nonempty immutable bytes")
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=lambda token: _fail(location, f"invalid numeric constant {token}"),
        )
    except UnicodeDecodeError as exc:
        _fail(location, f"must be UTF-8: {exc}")
    if not isinstance(value, Mapping):
        _fail(location, "must contain a JSON object")
    if canonical_json_bytes(value) != payload:
        _fail(location, "must contain canonical sorted compact JSON bytes")
    return value

def _closed(value: JsonValue, location: str, names: set[str]) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        _fail(location, "must be an object")
    unknown = sorted(set(value) - names)
    missing = sorted(names - set(value))
    if unknown:
        _fail(location, f"contains unknown field {unknown[0]!r}")
    if missing:
        _fail(location, f"is missing field {missing[0]!r}")
    if any(not isinstance(key, str) for key in value):
        _fail(location, "contains a non-string key")
    return value

def _sequence(value: JsonValue, location: str) -> tuple[JsonValue, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Sequence):
        _fail(location, "must be an array")
    return tuple(value)

def _string(value: JsonValue, location: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str):
        _fail(location, "must be a string")
    return value

def _bool(value: JsonValue, location: str) -> bool:
    if type(value) is not bool:
        _fail(location, "must be boolean")
    return value

def _int(value: JsonValue, location: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        _fail(location, "must be an integer")
    if minimum is not None and value < minimum:
        _fail(location, f"must be at least {minimum}")
    return value

def _finite(value: JsonValue, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(location, "must be a finite number")
    return float(value)

def _encode_relaxed(value: float | None) -> dict[str, JsonValue]:
    if value is None:
        return {"availability": "unavailable", "nonfinite": None, "value": None}
    number = float(value)
    if math.isfinite(number):
        return {"availability": "finite", "nonfinite": None, "value": number}
    if math.isnan(number):
        code = "nan"
    elif number > 0:
        code = "positive_infinity"
    else:
        code = "negative_infinity"
    return {"availability": "nonfinite", "nonfinite": code, "value": None}

def _decode_relaxed(value: JsonValue, location: str) -> float | None:
    data = _closed(value, location, {"availability", "nonfinite", "value"})
    try:
        availability = _Availability(data["availability"])
    except (TypeError, ValueError):
        _fail(location, "has an unknown availability tag")
    match availability:
        case _Availability.UNAVAILABLE:
            if data["value"] is None and data["nonfinite"] is None:
                return None
            _fail(location, "has inconsistent unavailable evidence")
        case _Availability.FINITE:
            if data["nonfinite"] is not None:
                _fail(location, "finite evidence cannot carry a nonfinite tag")
            return _finite(data["value"], f"{location}.value")
        case _Availability.NONFINITE:
            if data["value"] is not None:
                _fail(location, "nonfinite evidence must carry a null value")
            try:
                nonfinite = _Nonfinite(data["nonfinite"])
            except (TypeError, ValueError):
                _fail(location, "has an unknown nonfinite tag")
            match nonfinite:
                case _Nonfinite.NAN:
                    return float("nan")
                case _Nonfinite.POSITIVE_INFINITY:
                    return float("inf")
                case _Nonfinite.NEGATIVE_INFINITY:
                    return float("-inf")
                case unreachable:
                    assert_never(unreachable)
        case unreachable:
            assert_never(unreachable)

def _required_relaxed(value: JsonValue, location: str) -> float:
    result = _decode_relaxed(value, location)
    if result is None:
        _fail(location, "cannot be unavailable")
    return result

def _pair_payload(value: tuple[float, float] | None) -> JsonValue:
    return None if value is None else [_encode_relaxed(value[0]), _encode_relaxed(value[1])]

def _pair_from_payload(value: JsonValue, location: str) -> tuple[float, float] | None:
    if value is None:
        return None
    items = _sequence(value, location)
    if len(items) != 2:
        _fail(location, "must contain two values")
    return (
        _required_relaxed(items[0], f"{location}[0]"),
        _required_relaxed(items[1], f"{location}[1]"),
    )
