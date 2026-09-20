"""Strict reconstruction of frozen band-result projections."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

from ._cpa_evidence_schema import JsonValue, _closed, _fail, _finite, _sequence, _string
from .frozen_export import BandResultPayload

type JsonInput = JsonValue | np.generic

def _clone_output(value: JsonInput, location: str) -> JsonValue:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or type(value) in (bool, int, str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(location, "contains a non-finite number")
        return float(value)
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                _fail(location, "contains a non-string key")
            if key in result:
                _fail(location, f"contains duplicate key {key!r}")
            result[key] = _clone_output(item, f"{location}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_clone_output(item, f"{location}[{index}]") for index, item in enumerate(value)]
    _fail(location, f"contains unsupported type {type(value).__name__}")

def _payload_vector(value: JsonValue, location: str) -> tuple[float | None, ...]:
    result: list[float | None] = []
    for index, item in enumerate(_sequence(value, location)):
        if item is None:
            result.append(None)
        else:
            result.append(_finite(item, f"{location}[{index}]"))
    return tuple(result)

def band_payload_from_dict(payload: Mapping[str, JsonValue]) -> BandResultPayload:
    """Parse the existing frozen-output projection without permissive coercion."""
    names = {
        "components", "fitted_y", "flags", "metadata", "model_evidence", "provenance",
        "raw_y", "residuals", "review_state", "scores", "x",
    }
    data = _closed(payload, "BandResultPayload", names)
    components = tuple(
        _payload_vector(item, f"BandResultPayload.components[{index}]")
        for index, item in enumerate(_sequence(data["components"], "BandResultPayload.components"))
    )
    scores_data = data["scores"]
    if not isinstance(scores_data, Mapping) or any(not isinstance(key, str) for key in scores_data):
        _fail("BandResultPayload.scores", "must be an object with string keys")
    flags = tuple(
        _string(item, f"BandResultPayload.flags[{index}]") or ""
        for index, item in enumerate(_sequence(data["flags"], "BandResultPayload.flags"))
    )
    mappings: dict[str, Mapping[str, JsonValue]] = {}
    for name in ("model_evidence", "review_state", "metadata", "provenance"):
        cloned = _clone_output(data[name], f"BandResultPayload.{name}")
        if not isinstance(cloned, Mapping):
            _fail(f"BandResultPayload.{name}", "must be an object")
        mappings[name] = cloned
    score_pairs = tuple(
        (key, _clone_output(value, f"BandResultPayload.scores.{key}"))
        for key, value in scores_data.items()
    )
    return BandResultPayload(
        x=_payload_vector(data["x"], "BandResultPayload.x"),
        raw_y=_payload_vector(data["raw_y"], "BandResultPayload.raw_y"),
        fitted_y=_payload_vector(data["fitted_y"], "BandResultPayload.fitted_y"),
        components=components,
        residuals=_payload_vector(data["residuals"], "BandResultPayload.residuals"),
        scores=score_pairs,
        flags=flags,
        model_evidence=mappings["model_evidence"],
        review_state=mappings["review_state"],
        metadata=mappings["metadata"],
        provenance=mappings["provenance"],
    )
