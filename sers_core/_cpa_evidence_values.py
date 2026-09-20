"""Array and recursive value evidence for the closed CPA schemas."""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Literal, assert_never

import numpy as np

from ._cpa_evidence_schema import (
    JsonValue,
    _ValueKind, _bool, _closed, _decode_relaxed, _encode_relaxed, _fail,
    _finite, _int, _sequence, _string,
)

type ArrayInput = JsonValue | np.ndarray
type JsonInput = JsonValue | np.generic

def _encode_array(value: ArrayInput, dtype: Literal["float64", "bool"] = "float64") -> dict[str, JsonValue]:
    match dtype:
        case "float64":
            array = np.array(value, dtype=np.float64, copy=True, order="C")
            if not np.all(np.isfinite(array)):
                _fail("array", "active numerical arrays must be finite")
            values = [float(item) for item in array.ravel()]
        case "bool":
            array = np.array(value, dtype=np.bool_, copy=True, order="C")
            values = [bool(item) for item in array.ravel()]
        case unreachable:
            assert_never(unreachable)
    return {"dtype": dtype, "shape": list(array.shape), "values": values}

def _decode_array(value: JsonValue, location: str, dtype: Literal["float64", "bool"] = "float64") -> np.ndarray:
    data = _closed(value, location, {"dtype", "shape", "values"})
    if data["dtype"] != dtype:
        _fail(f"{location}.dtype", f"must be {dtype}")
    shape = tuple(_int(item, f"{location}.shape[{index}]", minimum=0)
                  for index, item in enumerate(_sequence(data["shape"], f"{location}.shape")))
    values = _sequence(data["values"], f"{location}.values")
    expected = math.prod(shape)
    if len(values) != expected:
        _fail(location, f"shape requires {expected} values but found {len(values)}")
    match dtype:
        case "bool":
            if any(type(item) is not bool for item in values):
                _fail(f"{location}.values", "must contain booleans")
            array = np.array(values, dtype=np.bool_, copy=True)
        case "float64":
            array = np.array([
                _finite(item, f"{location}.values[{index}]")
                for index, item in enumerate(values)
            ], dtype=np.float64)
        case unreachable:
            assert_never(unreachable)
    return array.reshape(shape).copy()

def _encode_optional_array(value: ArrayInput | None, dtype: Literal["float64", "bool"] = "float64") -> JsonValue:
    return None if value is None else _encode_array(value, dtype)

def _decode_optional_array(value: JsonValue, location: str, dtype: Literal["float64", "bool"] = "float64") -> np.ndarray | None:
    return None if value is None else _decode_array(value, location, dtype)

def _encode_value(value: JsonInput) -> dict[str, JsonValue]:
    if isinstance(value, np.generic):
        value = value.item()
    match value:
        case None:
            return {"kind": "null"}
        case bool() as item:
            return {"kind": "bool", "value": item}
        case int() as item:
            return {"kind": "int", "value": item}
        case float() as item:
            return {"kind": "float", "evidence": _encode_relaxed(item)}
        case str() as item:
            return {"kind": "string", "value": item}
        case Mapping() as items:
            if any(not isinstance(key, str) for key in items):
                _fail("value", "mapping keys must be strings")
            return {
                "kind": "mapping",
                "items": [[key, _encode_value(items[key])] for key in sorted(items)],
            }
        case tuple() as items:
            return {"kind": "tuple", "items": [_encode_value(item) for item in items]}
        case list() as items:
            return {"kind": "list", "items": [_encode_value(item) for item in items]}
        case unreachable:
            assert_never(unreachable)

def _decode_value(value: JsonValue, location: str) -> JsonValue:
    if not isinstance(value, Mapping) or "kind" not in value:
        _fail(location, "must be a typed closed value")
    try:
        kind = _ValueKind(value["kind"])
    except (TypeError, ValueError):
        _fail(location, "has an unknown typed value kind")
    match kind:
        case _ValueKind.NULL:
            _closed(value, location, {"kind"})
            return None
        case _ValueKind.BOOL:
            data = _closed(value, location, {"kind", "value"})
            return _bool(data["value"], f"{location}.value")
        case _ValueKind.INT:
            data = _closed(value, location, {"kind", "value"})
            return _int(data["value"], f"{location}.value")
        case _ValueKind.FLOAT:
            data = _closed(value, location, {"kind", "evidence"})
            result = _decode_relaxed(data["evidence"], f"{location}.evidence")
            if result is None:
                _fail(location, "float evidence cannot be unavailable")
            return result
        case _ValueKind.STRING:
            data = _closed(value, location, {"kind", "value"})
            return _string(data["value"], f"{location}.value")
        case _ValueKind.TUPLE | _ValueKind.LIST:
            data = _closed(value, location, {"kind", "items"})
            items = tuple(
                _decode_value(item, f"{location}.items[{index}]")
                for index, item in enumerate(_sequence(data["items"], f"{location}.items"))
            )
            return items if kind is _ValueKind.TUPLE else list(items)
        case _ValueKind.MAPPING:
            data = _closed(value, location, {"kind", "items"})
            result: dict[str, JsonValue] = {}
            for index, item in enumerate(_sequence(data["items"], f"{location}.items")):
                pair = _sequence(item, f"{location}.items[{index}]")
                if len(pair) != 2:
                    _fail(f"{location}.items[{index}]", "must contain key and value")
                key = _string(pair[0], f"{location}.items[{index}][0]")
                assert key is not None
                if key in result:
                    _fail(location, f"contains duplicate key {key!r}")
                result[key] = _decode_value(pair[1], f"{location}.{key}")
            if tuple(result) != tuple(sorted(result)):
                _fail(location, "mapping entries must use canonical key order")
            return result
        case unreachable:
            assert_never(unreachable)
