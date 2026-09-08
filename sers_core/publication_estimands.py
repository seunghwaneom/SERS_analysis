from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from math import isfinite
import re

import numpy as np


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
FullSlopeRowIdentity = tuple[str, str, str, str, str, str]


def _text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _sha(name: str, value: object) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA256 digest.")


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be finite numeric data.")
    return float(value) if value != 0 else 0.0


def _sequence(name: str, value: object) -> tuple:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple.")
    return tuple(value)


def _strings(name: str, value: object, *, unique: bool = True) -> tuple[str, ...]:
    result = _sequence(name, value)
    for item in result:
        _text(name, item)
    if unique and len(set(result)) != len(result):
        raise ValueError(f"{name} cannot contain duplicate members.")
    return result


def _row(value: object) -> FullSlopeRowIdentity:
    row = _strings("full row identity", value, unique=False)
    if len(row) != 6:
        raise ValueError("Full row identity requires region, matrix, choice, candidate, component, spot.")
    _sha("row matrix_id", row[1])
    return row


def _digest(domain: str, payload: dict) -> str:
    encoded = json.dumps([domain, payload], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def _document(cls: type, value: object, derived: tuple[str, ...]) -> dict:
    if not isinstance(value, dict) or set(value) != {item.name for item in fields(cls)} | set(derived):
        raise ValueError(f"{cls.__name__} JSON fields must match the contract exactly.")
    return dict(value)


def _verify_id(name: str, supplied: object, actual: str) -> None:
    _sha(name, supplied)
    if supplied != actual:
        raise ValueError(f"{name} does not match semantic content or member order.")


@dataclass(frozen=True, slots=True)
class ProjectionDesign:
    record_ids: tuple[str, ...]
    potentials_v: tuple[float, ...]
    mask: tuple[bool, ...]
    matrix_members: tuple[FullSlopeRowIdentity, ...]
    shape_sharing_scope_id: str
    planned_potentials_v: tuple[float, ...] | None = None
    planned_potentials_unavailable_reason: str | None = None
    repeated_potential_groups: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        records = _strings("record_ids", self.record_ids)
        potentials = tuple(_number("potentials_v", value) for value in _sequence("potentials_v", self.potentials_v))
        mask = _sequence("mask", self.mask)
        members = tuple(_row(value) for value in _sequence("matrix_members", self.matrix_members))
        if not records or len(records) != len(potentials) or len(records) != len(mask):
            raise ValueError("record_ids, potentials_v and mask require the same nonzero length.")
        if any(type(value) is not bool for value in mask):
            raise TypeError("mask values must be booleans.")
        if not members or len(set(members)) != len(members):
            raise ValueError("matrix_members require unique full row identities.")
        _sha("shape_sharing_scope_id", self.shape_sharing_scope_id)
        if self.planned_potentials_v is None:
            _text("planned_potentials_unavailable_reason", self.planned_potentials_unavailable_reason)
        else:
            planned = tuple(_number("planned_potentials_v", value) for value in _sequence("planned_potentials_v", self.planned_potentials_v))
            if not planned or self.planned_potentials_unavailable_reason is not None:
                raise ValueError("Known planned potentials require values and no unavailable reason.")
            object.__setattr__(self, "planned_potentials_v", planned)
        groups = tuple(_strings("repeated_potential_groups", group) for group in _sequence("repeated_potential_groups", self.repeated_potential_groups))
        expected: dict[float, list[str]] = {}
        for record, potential, active in zip(records, potentials, mask, strict=True):
            if active:
                expected.setdefault(potential, []).append(record)
        expected_groups = tuple(tuple(group) for group in expected.values())
        if groups and (len(groups) != len(expected_groups) or set(groups) != set(expected_groups)):
            raise ValueError("repeated_potential_groups must contain complete same-potential groups in original within-group record order.")
        object.__setattr__(self, "record_ids", records)
        object.__setattr__(self, "potentials_v", potentials)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "matrix_members", members)
        object.__setattr__(self, "repeated_potential_groups", groups or expected_groups)

    def scientific_design(self) -> dict:
        return {"potentials_v": list(self.potentials_v), "mask": list(self.mask)}

    def _payload(self) -> dict:
        return {
            "record_ids": list(self.record_ids), **self.scientific_design(),
            "matrix_members": [list(member) for member in self.matrix_members],
            "shape_sharing_scope_id": self.shape_sharing_scope_id,
            "planned_potentials_v": None if self.planned_potentials_v is None else list(self.planned_potentials_v),
            "planned_potentials_unavailable_reason": self.planned_potentials_unavailable_reason,
            "repeated_potential_groups": [list(group) for group in self.repeated_potential_groups],
        }

    @property
    def design_id(self) -> str:
        return _digest("sers-projection-design-v1", self._payload())

    def to_dict(self) -> dict:
        return {**self._payload(), "design_id": self.design_id}

    @classmethod
    def from_dict(cls, value: object) -> ProjectionDesign:
        data = _document(cls, value, ("design_id",))
        supplied = data.pop("design_id")
        result = cls(**data)
        _verify_id("design_id", supplied, result.design_id)
        return result


@dataclass(frozen=True, slots=True)
class WeightDefinition:
    kind: str
    rule: str
    record_ids: tuple[str, ...]
    values: tuple[tuple[float, ...], ...] | None = None
    unavailable_reason: str | None = None
    declaration_id: str | None = None
    reference_estimate_id: str | None = None
    matrix_kind: str = "precision"

    def __post_init__(self) -> None:
        if self.kind not in ("native_estimated", "fixed_predeclared", "fixed_reference"):
            raise ValueError("Unsupported weight kind.")
        if self.matrix_kind != "precision":
            raise ValueError("Projection weights must declare precision, not covariance, matrices.")
        _text("weight rule", self.rule)
        records = _strings("weight record_ids", self.record_ids)
        if not records:
            raise ValueError("Weights require their ordered record basis.")
        object.__setattr__(self, "record_ids", records)
        if self.values is None:
            _text("weight unavailable_reason", self.unavailable_reason)
            if self.kind != "native_estimated":
                raise ValueError("Fixed weights require their actual matrix.")
        else:
            values = tuple(tuple(_number("weight values", value) for value in _sequence("weight row", row)) for row in _sequence("weight values", self.values))
            if len(values) != len(records) or any(len(row) != len(records) for row in values):
                raise ValueError("Weight matrix dimensions must match record order.")
            if self.unavailable_reason is not None:
                raise ValueError("Available weights cannot have an unavailable reason.")
            object.__setattr__(self, "values", values)
        if self.kind == "fixed_predeclared":
            _sha("fixed weight declaration_id", self.declaration_id)
        elif self.declaration_id is not None:
            raise ValueError("Only predeclared fixed weights can carry a declaration_id.")
        if self.kind == "fixed_reference":
            _sha("reference_estimate_id", self.reference_estimate_id)
        elif self.reference_estimate_id is not None:
            raise ValueError("Only reference sensitivity weights can carry a reference_estimate_id.")

    def rule_projection(self) -> dict:
        return {"kind": self.kind, "rule": self.rule, "declaration_id": self.declaration_id, "matrix_kind": self.matrix_kind}

    def scientific_weight(self) -> dict:
        return {**self.rule_projection(), "values": None if self.values is None else [list(row) for row in self.values]}

    def _payload(self) -> dict:
        return {
            **self.scientific_weight(), "record_ids": list(self.record_ids),
            "unavailable_reason": self.unavailable_reason,
            "reference_estimate_id": self.reference_estimate_id,
        }

    @property
    def weight_digest(self) -> str:
        return _digest("sers-projection-weight-v1", self._payload())

    def to_dict(self) -> dict:
        return {**self._payload(), "weight_digest": self.weight_digest}

    @classmethod
    def from_dict(cls, value: object) -> WeightDefinition:
        data = _document(cls, value, ("weight_digest",))
        supplied = data.pop("weight_digest")
        result = cls(**data)
        _verify_id("weight_digest", supplied, result.weight_digest)
        return result


@dataclass(frozen=True, slots=True)
class SlopeTarget:
    target_kind: str
    target_population: str | None
    center_definition: str
    component_id: str
    design: ProjectionDesign
    reference_scale: str | None
    ir_convention: str | None
    potential_range_v: tuple[float, float] | None
    reference_potential_v: float | None
    fixed_weight: WeightDefinition | None = None
    unknown_reasons: tuple[tuple[str, str], ...] = ()
    row_unit: str = "observed_spot_slope"

    def __post_init__(self) -> None:
        if self.target_kind != "design_projection":
            raise ValueError("Only design_projection targets are supported by this contract.")
        if self.row_unit != "observed_spot_slope":
            raise ValueError("Slope targets preserve the observed_spot_slope row unit.")
        for name in ("center_definition", "component_id"):
            _text(name, getattr(self, name))
        if not isinstance(self.design, ProjectionDesign):
            raise TypeError("design must be a ProjectionDesign.")
        nullable = ("target_population", "reference_scale", "ir_convention", "potential_range_v", "reference_potential_v", "fixed_weight")
        reasons = tuple(_strings("unknown_reasons", entry, unique=False) for entry in _sequence("unknown_reasons", self.unknown_reasons))
        if any(len(entry) != 2 for entry in reasons) or len({entry[0] for entry in reasons}) != len(reasons):
            raise ValueError("unknown_reasons require unique field and reason pairs.")
        missing = {name for name in nullable if getattr(self, name) is None}
        if {entry[0] for entry in reasons} != missing:
            raise ValueError("unknown_reasons must explain exactly the unknown target fields.")
        object.__setattr__(self, "unknown_reasons", tuple(sorted(reasons)))
        for name in ("target_population", "reference_scale", "ir_convention"):
            if getattr(self, name) is not None:
                _text(name, getattr(self, name))
        if self.reference_potential_v is not None:
            object.__setattr__(self, "reference_potential_v", _number("reference_potential_v", self.reference_potential_v))
        if self.potential_range_v is not None:
            bounds = tuple(_number("potential_range_v", value) for value in _sequence("potential_range_v", self.potential_range_v))
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError("potential_range_v requires ordered bounds.")
            if any(not bounds[0] <= potential <= bounds[1] for potential, active in zip(self.design.potentials_v, self.design.mask, strict=True) if active):
                raise ValueError("Active design potentials must lie within the declared range.")
            object.__setattr__(self, "potential_range_v", bounds)
        if self.fixed_weight is not None:
            if not isinstance(self.fixed_weight, WeightDefinition) or self.fixed_weight.kind != "fixed_predeclared":
                raise ValueError("A target fixed weight must be predeclared.")
            if self.fixed_weight.record_ids != self.design.record_ids:
                raise ValueError("Target fixed weight record order must match the design.")

    def _payload(self, *, scientific: bool) -> dict:
        return {
            "target_kind": self.target_kind, "target_population": self.target_population,
            "center_definition": self.center_definition, "component_id": self.component_id,
            "design": self.design.scientific_design() if scientific else self.design.to_dict(),
            "reference_scale": self.reference_scale, "ir_convention": self.ir_convention,
            "potential_range_v": None if self.potential_range_v is None else list(self.potential_range_v),
            "reference_potential_v": self.reference_potential_v,
            "fixed_weight": None if self.fixed_weight is None else (self.fixed_weight.scientific_weight() if scientific else self.fixed_weight.to_dict()),
            "unknown_reasons": [list(entry) for entry in self.unknown_reasons], "row_unit": self.row_unit,
        }

    @property
    def target_id(self) -> str:
        return _digest("sers-slope-target-v1", self._payload(scientific=True))

    def to_dict(self) -> dict:
        return {**self._payload(scientific=False), "target_id": self.target_id}

    @classmethod
    def from_dict(cls, value: object) -> SlopeTarget:
        data = _document(cls, value, ("target_id",))
        supplied = data.pop("target_id")
        data["design"] = ProjectionDesign.from_dict(data["design"])
        if data["fixed_weight"] is not None:
            data["fixed_weight"] = WeightDefinition.from_dict(data["fixed_weight"])
        result = cls(**data)
        _verify_id("target_id", supplied, result.target_id)
        return result


@dataclass(frozen=True, slots=True)
class SlopeEstimator:
    kind: str
    target: SlopeTarget
    weight: WeightDefinition
    alignment_justification: str

    def __post_init__(self) -> None:
        required_weight = {"native_weight_gls": "native_estimated", "fixed_target_projection": "fixed_predeclared", "fixed_reference_sensitivity": "fixed_reference"}
        if self.kind not in required_weight:
            raise ValueError("Unsupported slope estimator kind.")
        if not isinstance(self.target, SlopeTarget) or not isinstance(self.weight, WeightDefinition):
            raise TypeError("Estimator requires typed target and weight definitions.")
        if self.weight.kind != required_weight[self.kind]:
            raise ValueError("Estimator kind and weight kind do not match.")
        if self.weight.record_ids != self.target.design.record_ids:
            raise ValueError("Estimator weight record order must match its target design.")
        _text("alignment_justification", self.alignment_justification)
        if self.kind == "fixed_target_projection":
            if self.target.fixed_weight is None or self.weight != self.target.fixed_weight:
                raise ValueError("Fixed target estimator requires the exact target fixed weight.")
            if self.target.reference_potential_v is None or self.target.potential_range_v is None:
                raise ValueError("Fixed target projection requires declared U0 and potential range.")
            self.fixed_projection_map()

    def fixed_projection_map(self) -> tuple[float, ...]:
        if self.kind != "fixed_target_projection":
            raise ValueError("A fixed projection map requires a fixed target estimator.")
        design = self.target.design
        active = np.asarray(design.mask, dtype=bool)
        potentials = np.asarray(design.potentials_v, dtype=float)[active]
        if len(set(potentials)) < 2:
            raise ValueError("A fixed projection map requires at least two distinct active potentials.")
        weight = np.asarray(self.weight.values, dtype=float)[np.ix_(active, active)]
        if not np.allclose(weight, weight.T, rtol=1e-12, atol=0.0):
            raise ValueError("A fixed projection precision matrix must be symmetric.")
        offsets = potentials - potentials[0]
        scale = float(np.max(np.abs(offsets)))
        if not np.isfinite(scale) or scale == 0.0:
            raise ValueError("Fixed projection potential span must be finite and nonzero.")
        scaled_potentials = offsets / scale
        x = np.column_stack((np.ones(len(potentials)), scaled_potentials - np.mean(scaled_potentials)))
        try:
            weight_scale = float(np.max(np.abs(weight)))
            if weight_scale == 0.0:
                raise ValueError("Fixed projection precision must be positive definite.")
            whitening = np.linalg.cholesky(weight / weight_scale).T
            fit_map, _, rank, _ = np.linalg.lstsq(whitening @ x, whitening, rcond=None)
            if rank != 2:
                raise ValueError("Fixed projection requires a full rank weighted design.")
            scaled_coefficients = fit_map[1]
            coefficients = scaled_coefficients / scale
        except np.linalg.LinAlgError as exc:
            raise ValueError("Fixed projection requires positive definite precision and a full rank design.") from exc
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("Fixed projection map must be finite.")
        if not np.isclose(np.sum(scaled_coefficients), 0.0, rtol=0.0, atol=1e-10) or not np.isclose(scaled_coefficients @ scaled_potentials, 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError("Fixed projection map fails intercept or slope reproduction.")
        result = np.zeros(len(design.record_ids), dtype=float)
        result[active] = coefficients
        return tuple(float(value) for value in result)

    @property
    def alignment_state(self) -> str:
        return "aligned" if self.kind == "fixed_target_projection" else "unresolved"

    @property
    def alignment_basis(self) -> str:
        return "identical_declared_weight_and_design" if self.kind == "fixed_target_projection" else "no_validated_common_target_mapping"

    @property
    def estimator_id(self) -> str:
        return _digest("sers-slope-estimator-v1", {"kind": self.kind, "target_id": self.target.target_id, "weight_rule": self.weight.rule_projection()})

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "target": self.target.to_dict(), "weight": self.weight.to_dict(),
            "alignment_justification": self.alignment_justification,
            "alignment_state": self.alignment_state, "alignment_basis": self.alignment_basis,
            "estimator_id": self.estimator_id,
        }

    @classmethod
    def from_dict(cls, value: object) -> SlopeEstimator:
        data = _document(cls, value, ("alignment_state", "alignment_basis", "estimator_id"))
        supplied, alignment = data.pop("estimator_id"), data.pop("alignment_state")
        basis = data.pop("alignment_basis")
        data["target"] = SlopeTarget.from_dict(data["target"])
        data["weight"] = WeightDefinition.from_dict(data["weight"])
        result = cls(**data)
        _verify_id("estimator_id", supplied, result.estimator_id)
        if alignment != result.alignment_state or basis != result.alignment_basis:
            raise ValueError("alignment_state is not supported by this estimator's evidence.")
        return result


@dataclass(frozen=True, slots=True)
class SlopeEstimateIdentity:
    estimator: SlopeEstimator
    row_identity: FullSlopeRowIdentity
    run_id: str
    source_input_sha256: str
    record_sha256s: tuple[str, ...]
    linear_map: tuple[float, ...]
    covariance_id: str | None
    covariance_record_ids: tuple[str, ...]
    covariance_unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.estimator, SlopeEstimator):
            raise TypeError("estimator must be a SlopeEstimator.")
        row = _row(self.row_identity)
        design = self.estimator.target.design
        if row not in design.matrix_members:
            raise ValueError("Estimate row must be a full member of the fitted matrix scope.")
        if row[4] != self.estimator.target.component_id:
            raise ValueError("Estimate component must match the scientific target.")
        _text("run_id", self.run_id)
        _sha("source_input_sha256", self.source_input_sha256)
        raw_shas = _strings("record_sha256s", self.record_sha256s, unique=False)
        for raw_sha in raw_shas:
            _sha("record_sha256s", raw_sha)
        if len(raw_shas) != len(design.record_ids):
            raise ValueError("Raw SHA membership must match design record order.")
        linear_map = tuple(_number("linear_map", value) for value in _sequence("linear_map", self.linear_map))
        if len(linear_map) != len(design.record_ids):
            raise ValueError("linear_map must correspond to original center record order.")
        if any(value != 0.0 for value, active in zip(linear_map, design.mask, strict=True) if not active):
            raise ValueError("The original-center linear_map must be zero for masked records.")
        if self.estimator.kind == "fixed_target_projection":
            active_potentials = np.asarray(design.potentials_v)[np.asarray(design.mask)]
            scale = float(np.max(np.abs(active_potentials - active_potentials[0])))
            realized = np.asarray(linear_map) * scale
            expected = np.asarray(self.estimator.fixed_projection_map()) * scale
            if not np.allclose(realized, expected, rtol=1e-10, atol=1e-12):
                raise ValueError("linear_map does not equal the declared fixed projection on the active design.")
        covariance_records = _strings("covariance_record_ids", self.covariance_record_ids)
        if self.covariance_id is None:
            _text("covariance_unavailable_reason", self.covariance_unavailable_reason)
            if covariance_records:
                raise ValueError("Unavailable covariance cannot claim a member basis.")
        else:
            _sha("covariance_id", self.covariance_id)
            if covariance_records != design.record_ids:
                raise ValueError("Covariance record order must match the original center order.")
            if self.covariance_unavailable_reason is not None:
                raise ValueError("Available covariance cannot have an unavailable reason.")
        object.__setattr__(self, "row_identity", row)
        object.__setattr__(self, "record_sha256s", raw_shas)
        object.__setattr__(self, "linear_map", linear_map)
        object.__setattr__(self, "covariance_record_ids", covariance_records)

    def _payload(self) -> dict:
        return {
            "estimator": self.estimator.to_dict(), "row_identity": list(self.row_identity),
            "run_id": self.run_id, "source_input_sha256": self.source_input_sha256,
            "record_sha256s": list(self.record_sha256s), "linear_map": list(self.linear_map),
            "covariance_id": self.covariance_id, "covariance_record_ids": list(self.covariance_record_ids),
            "covariance_unavailable_reason": self.covariance_unavailable_reason,
        }

    @property
    def estimate_id(self) -> str:
        return _digest("sers-slope-estimate-v1", self._payload())

    def to_dict(self) -> dict:
        return {**self._payload(), "estimate_id": self.estimate_id}

    @classmethod
    def from_dict(cls, value: object) -> SlopeEstimateIdentity:
        data = _document(cls, value, ("estimate_id",))
        supplied = data.pop("estimate_id")
        data["estimator"] = SlopeEstimator.from_dict(data["estimator"])
        result = cls(**data)
        _verify_id("estimate_id", supplied, result.estimate_id)
        return result
