"""Immutable annotations for observed-slope aggregation, without refitting data."""
from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
import re

import numpy as np


FullSlopeIdentity = tuple[str, str, str, str, str, str]
_SCHEMA = "sers-observed-aggregate/v1"
_METHODS = {
    "native_weight_gls": "correlated_gls_spot_slopes",
    "equal_weight_observed": "arithmetic_mean_spot_slopes",
    "single_observed": "single_spot",
    "unavailable": "none",
}


def _digest(domain: str, payload: dict) -> str:
    data = json.dumps([domain, payload], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def _sha(value: object, name: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a full lowercase SHA256 digest.")


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("Aggregate numeric values must be finite numbers.")
    return float(value) if value != 0 else 0.0


def _members(values: object) -> tuple[FullSlopeIdentity, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("ordered_member_ids must be an ordered sequence.")
    result = []
    for value in values:
        if not isinstance(value, (list, tuple)) or len(value) != 6:
            raise ValueError("Each member requires a full six-part slope identity.")
        if any(not isinstance(part, str) or not part.strip() for part in value):
            raise ValueError("Slope identity parts must be nonempty strings.")
        _sha(value[1], "member matrix_id")
        result.append(tuple(value))
    if len(set(result)) != len(result):
        raise ValueError("Duplicate slope identities cannot enter an aggregate.")
    return tuple(result)


def _matrix(values: object, count: int) -> tuple[tuple[float, ...], ...]:
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError("effective_covariance must be a matrix.")
    if len(values) != count or any(not isinstance(row, (list, tuple, np.ndarray)) or len(row) != count for row in values):
        raise ValueError("Covariance dimensions must match the ordered member basis.")
    normalized = tuple(tuple(_number(value) for value in row) for row in values)
    matrix = np.asarray(normalized, dtype=float)
    if count == 0 or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-14):
        raise ValueError("Covariance must be nonempty and symmetric.")
    scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
    if float(np.min(np.linalg.eigvalsh(matrix))) < -1e-12 * scale:
        raise ValueError("Covariance must be positive semidefinite.")
    return normalized


def covariance_identity(values: object, ordered_member_ids: object, source: str) -> str:
    """Hash covariance numbers, their full ordered basis, and the producer source."""
    members = _members(ordered_member_ids)
    matrix = _matrix(values, len(members))
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Covariance source must be nonempty text.")
    return _digest("sers-slope-covariance/v1", {
        "values": matrix, "ordered_member_ids": members, "source": source,
    })


@dataclass(frozen=True, slots=True)
class AggregateProvenance:
    aggregate_kind: str
    ordered_member_ids: tuple[FullSlopeIdentity, ...]
    actual_weights: tuple[float, ...]
    effective_covariance: tuple[tuple[float, ...], ...] | None = None
    covariance_source: str | None = None
    source_covariance_id: str | None = None
    fallback_reason: str | None = None
    target_id: str | None = None
    ordered_estimate_ids: tuple[str, ...] = ()
    aggregate_target: str = "observed_spot_slopes"
    regularization: str = "none"

    def __post_init__(self) -> None:
        if self.aggregate_kind not in _METHODS:
            raise ValueError("Unsupported aggregate_kind.")
        if self.aggregate_target != "observed_spot_slopes" or self.regularization != "none":
            raise ValueError("This contract supports observed slopes with no regularization.")
        members = _members(self.ordered_member_ids)
        if not isinstance(self.actual_weights, (list, tuple)):
            raise ValueError("actual_weights must be an ordered sequence.")
        weights = tuple(_number(value) for value in self.actual_weights)
        if len(weights) != len(members):
            raise ValueError("Weights must match the ordered member basis.")
        for name in ("source_covariance_id", "target_id"):
            value = getattr(self, name)
            if value is not None:
                _sha(value, name)
        if not isinstance(self.ordered_estimate_ids, (list, tuple)):
            raise ValueError("ordered_estimate_ids must be an ordered sequence.")
        estimate_ids = tuple(self.ordered_estimate_ids)
        if estimate_ids and len(estimate_ids) != len(members):
            raise ValueError("Estimate IDs must match the ordered member basis.")
        for value in estimate_ids:
            _sha(value, "estimate_id")
        if len(set(estimate_ids)) != len(estimate_ids):
            raise ValueError("Estimate IDs must be unique.")
        if self.fallback_reason is not None and (not isinstance(self.fallback_reason, str) or not self.fallback_reason.strip()):
            raise ValueError("fallback_reason must be nonempty text or None.")
        object.__setattr__(self, "ordered_member_ids", members)
        object.__setattr__(self, "actual_weights", weights)
        object.__setattr__(self, "ordered_estimate_ids", estimate_ids)
        if self.effective_covariance is None:
            if self.covariance_source is not None or self.fallback_reason is None:
                raise ValueError("Missing covariance requires a fallback reason and no covariance source.")
        else:
            matrix = _matrix(self.effective_covariance, len(members))
            object.__setattr__(self, "effective_covariance", matrix)
            covariance_identity(matrix, members, self.covariance_source)
            if self.fallback_reason is not None:
                raise ValueError("Available effective covariance cannot carry a fallback reason.")
            if self.covariance_source == "spot_interval_variance" and (
                self.aggregate_kind != "single_observed" or self.source_covariance_id is not None
            ):
                raise ValueError("Spot interval variance is a single observed result, not global covariance.")
        self.validate_weights()

    def validate_weights(self) -> None:
        """Check the declared algebra without clipping negative GLS weights."""
        count = len(self.ordered_member_ids)
        if self.aggregate_kind == "unavailable":
            if count or self.effective_covariance is not None:
                raise ValueError("Unavailable aggregates must have no members or effective covariance.")
            return
        if count == 0 or not np.isclose(sum(self.actual_weights), 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError("Available aggregate weights must sum to one.")
        if self.aggregate_kind == "single_observed":
            if count != 1:
                raise ValueError("Single observed aggregation requires exactly one member.")
            expected = np.ones(1)
        elif self.aggregate_kind == "equal_weight_observed":
            if count < 2:
                raise ValueError("Equal observed aggregation requires multiple members.")
            expected = np.full(count, 1.0 / count)
        else:
            if count < 2 or self.effective_covariance is None:
                raise ValueError("Native GLS requires multiple members and effective covariance.")
            matrix = np.asarray(self.effective_covariance)
            if np.linalg.eigvalsh(matrix)[0] <= 0:
                raise ValueError("Native GLS covariance must be positive definite.")
            try:
                solved = np.linalg.solve(matrix, np.ones(count))
            except np.linalg.LinAlgError as exc:
                raise ValueError("Native GLS covariance cannot be solved.") from exc
            denominator = float(np.sum(solved))
            if not np.isfinite(denominator) or denominator <= 0:
                raise ValueError("Native GLS precision must be positive and finite.")
            expected = solved / denominator
        if not np.allclose(self.actual_weights, expected, rtol=1e-10, atol=1e-12):
            raise ValueError("Actual weights do not match the declared aggregate algebra.")

    def validate_result(self, mean, standard_error, member_values, method) -> None:
        """Check annotation against a produced point estimate and conditional SE."""
        if method != _METHODS[self.aggregate_kind]:
            raise ValueError("Result method does not match aggregate provenance.")
        values = tuple(_number(value) for value in member_values)
        if len(values) != len(self.ordered_member_ids):
            raise ValueError("Member values must match the ordered basis.")
        if self.aggregate_kind == "unavailable":
            if mean is not None or standard_error is not None:
                raise ValueError("Unavailable aggregates cannot contain an estimate or interval.")
            return
        actual_mean = _number(mean)
        expected_mean = float(np.asarray(self.actual_weights) @ np.asarray(values))
        if not np.isclose(actual_mean, expected_mean, rtol=1e-10, atol=1e-12):
            raise ValueError("Result mean differs from the weighted member values.")
        if self.effective_covariance is None:
            if standard_error is not None:
                raise ValueError("Missing covariance cannot be represented by a zero or other standard error.")
            return
        actual_se = _number(standard_error)
        weights = np.asarray(self.actual_weights)
        expected_se = float(np.sqrt(weights @ np.asarray(self.effective_covariance) @ weights))
        if actual_se < 0 or not np.isclose(actual_se, expected_se, rtol=1e-10, atol=1e-12):
            raise ValueError("Result standard error differs from the effective covariance propagation.")

    @property
    def covariance_id(self) -> str | None:
        if self.effective_covariance is None:
            return None
        return covariance_identity(self.effective_covariance, self.ordered_member_ids, self.covariance_source)

    def _payload(self) -> dict:
        result = {item.name: getattr(self, item.name) for item in fields(self)}
        result["ordered_member_ids"] = [list(row) for row in self.ordered_member_ids]
        result["actual_weights"] = list(self.actual_weights)
        result["ordered_estimate_ids"] = list(self.ordered_estimate_ids)
        result["effective_covariance"] = None if self.effective_covariance is None else [list(row) for row in self.effective_covariance]
        return {"schema": _SCHEMA, **result, "covariance_id": self.covariance_id}

    @property
    def provenance_id(self) -> str:
        return _digest(_SCHEMA, self._payload())

    def to_dict(self) -> dict:
        return {**self._payload(), "provenance_id": self.provenance_id}

    @classmethod
    def from_dict(cls, value: object) -> AggregateProvenance:
        expected = {item.name for item in fields(cls)} | {"schema", "covariance_id", "provenance_id"}
        if not isinstance(value, dict) or set(value) != expected or value["schema"] != _SCHEMA:
            raise ValueError("Aggregate JSON must match the versioned contract exactly.")
        for name in ("ordered_member_ids", "actual_weights", "ordered_estimate_ids"):
            if not isinstance(value[name], list):
                raise ValueError(f"Serialized {name} must be a JSON array.")
        if any(not isinstance(row, list) for row in value["ordered_member_ids"]):
            raise ValueError("Serialized member identities must be JSON arrays.")
        matrix = value["effective_covariance"]
        if matrix is not None and (not isinstance(matrix, list) or any(not isinstance(row, list) for row in matrix)):
            raise ValueError("Serialized covariance must be a JSON matrix.")
        result = cls(**{item.name: value[item.name] for item in fields(cls)})
        _sha(value["provenance_id"], "provenance_id")
        if value["covariance_id"] != result.covariance_id or value["provenance_id"] != result.provenance_id:
            raise ValueError("Aggregate hash differs from its content or ordered covariance basis.")
        return result
