from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json

import pytest

from sers_core.publication_estimands import (
    ProjectionDesign, SlopeEstimateIdentity, SlopeEstimator, SlopeTarget,
    WeightDefinition,
)


def _sha(text: str) -> str:
    return sha256(text.encode()).hexdigest()


ROW = ("region-a", _sha("matrix"), "choice-a", "candidate-a", "component-a", "spot-a")


def _design(**changes) -> ProjectionDesign:
    values = dict(
        record_ids=("r2", "r0", "r1", "r3"),
        potentials_v=(0.2, -0.7, 0.2, 0.9),
        mask=(True, True, True, False), matrix_members=(ROW,),
        shape_sharing_scope_id=_sha("shape-scope"),
        planned_potentials_v=None,
        planned_potentials_unavailable_reason="No acquisition schedule was supplied.",
        repeated_potential_groups=(("r2", "r1"), ("r0",)),
    )
    values.update(changes)
    return ProjectionDesign(**values)


def _weight(design=None, *, kind="fixed_predeclared", scale=1.0) -> WeightDefinition:
    design = design or _design()
    return WeightDefinition(
        kind=kind, rule="identity matrix on original center order" if kind == "fixed_predeclared" else "inverse fitted center covariance",
        record_ids=design.record_ids,
        values=tuple(tuple(scale if i == j else 0.0 for j in range(len(design.record_ids))) for i in range(len(design.record_ids))),
        declaration_id=_sha("declaration-before-centers") if kind == "fixed_predeclared" else None,
        reference_estimate_id=_sha("reference-estimate") if kind == "fixed_reference" else None,
    )


def _target(**changes) -> SlopeTarget:
    design = changes.get("design", _design())
    values = dict(
        target_kind="design_projection", target_population="specified observed spots",
        row_unit="observed_spot_slope", center_definition="fitted component location parameter",
        component_id="component-a", design=design,
        reference_scale=None, ir_convention=None, potential_range_v=(-0.7, 0.9),
        reference_potential_v=0.0, fixed_weight=_weight(design),
        unknown_reasons=(("reference_scale", "Not supplied."), ("ir_convention", "Not supplied.")),
    )
    values.update(changes)
    return SlopeTarget(**values)


def _estimate(*, target=None, kind="native_weight_gls", scale=1.0, **changes) -> SlopeEstimateIdentity:
    target = target or _target()
    weight_kind = {"native_weight_gls": "native_estimated", "fixed_target_projection": "fixed_predeclared", "fixed_reference_sensitivity": "fixed_reference"}[kind]
    estimator = SlopeEstimator(
        kind=kind, target=target, weight=_weight(target.design, kind=weight_kind, scale=scale),
        alignment_justification="Native estimated weights do not establish a common curved response target." if kind == "native_weight_gls" else "The weight definition is saved explicitly.",
    )
    values = dict(
        estimator=estimator, row_identity=ROW, run_id="run-a",
        source_input_sha256=_sha("actual fitted input"),
        record_sha256s=tuple(_sha(record) for record in target.design.record_ids),
        linear_map=(5 / 9, -10 / 9, 5 / 9, 0.0) if kind == "fixed_target_projection" else (0.5, -1.0, 0.5, 0.0), covariance_id=_sha("center covariance"),
        covariance_record_ids=target.design.record_ids,
    )
    values.update(changes)
    return SlopeEstimateIdentity(**values)


def test_roundtrip_preserves_exact_order_mask_unknowns_and_original_row_identity():
    estimate = _estimate()
    projected = estimate.to_dict()
    restored = SlopeEstimateIdentity.from_dict(json.loads(json.dumps(projected)))
    assert restored == estimate
    assert restored.row_identity == ROW
    assert restored.estimator.target.design.record_ids == ("r2", "r0", "r1", "r3")
    assert restored.estimator.target.design.potentials_v == (0.2, -0.7, 0.2, 0.9)
    assert restored.estimator.target.design.mask == (True, True, True, False)
    assert restored.estimator.target.design.planned_potentials_v is None
    assert restored.estimator.target.reference_scale is None
    assert len({estimate.estimate_id, estimate.estimator.estimator_id, estimate.estimator.target.target_id}) == 3
    assert all(len(value) == 64 for value in (estimate.estimate_id, estimate.estimator.estimator_id, estimate.estimator.target.target_id))


@pytest.mark.parametrize("change", [
    {"center_definition": "intensity-weighted centroid"},
    {"component_id": "component-b"},
    {"target_population": "independent electrode population"},
    {"reference_potential_v": 0.1},
    {"fixed_weight": _weight(scale=2.0)},
    {"design": _design(potentials_v=(0.3, -0.7, 0.3, 0.9))},
    {"design": _design(mask=(True, True, False, False), repeated_potential_groups=(("r2",), ("r0",)))},
])
def test_scientific_semantics_change_target_identity(change):
    assert _target().target_id != _target(**change).target_id


def test_native_realization_changes_estimate_but_not_rule_or_fixed_target():
    first, second = _estimate(), _estimate(scale=4.0)
    assert first.estimator.target.target_id == second.estimator.target.target_id
    assert first.estimator.estimator_id == second.estimator.estimator_id
    assert first.estimator.weight.weight_digest != second.estimator.weight.weight_digest
    assert first.estimate_id != second.estimate_id
    assert first.estimator.alignment_state == second.estimator.alignment_state == "unresolved"


def test_fixed_target_and_reference_sensitivity_are_separate_rules():
    fixed = _estimate(kind="fixed_target_projection")
    native = _estimate()
    reference = _estimate(kind="fixed_reference_sensitivity")
    assert fixed.estimator.alignment_state == "aligned"
    assert reference.estimator.alignment_state == "unresolved"
    assert len({item.estimator.estimator_id for item in (fixed, native, reference)}) == 3
    with pytest.raises(ValueError, match="fixed weight"):
        _estimate(kind="fixed_target_projection", scale=2.0)
    with pytest.raises(ValueError, match="declaration"):
        replace(_weight(), declaration_id=None)


def test_design_observation_identity_is_distinct_from_scientific_schedule():
    first = _design()
    second = replace(first, record_ids=("copy2", "copy0", "copy1", "copy3"), repeated_potential_groups=(("copy2", "copy1"), ("copy0",)))
    assert first.design_id != second.design_id
    assert _target(design=first).target_id == _target(design=second).target_id
    changed_scope = replace(first, shape_sharing_scope_id=_sha("other shape scope"))
    assert first.design_id != changed_scope.design_id
    assert _target(design=first).target_id == _target(design=changed_scope).target_id


@pytest.mark.parametrize("changes", [
    {"run_id": "run-b"}, {"source_input_sha256": _sha("other fitted input")},
    {"record_sha256s": tuple(_sha(f"other {i}") for i in range(4))},
    {"linear_map": (0.4, -1.0, 0.6, 0.0)},
    {"covariance_id": _sha("other covariance")},
])
def test_actual_source_and_computation_membership_changes_estimate_identity(changes):
    assert _estimate().estimate_id != _estimate(**changes).estimate_id


@pytest.mark.parametrize("changes", [
    {"potentials_v": (0.2,)}, {"mask": (True,)},
    {"record_ids": ("r2", "r2", "r1", "r3")},
    {"potentials_v": (float("nan"), -0.7, 0.2, 0.9)},
    {"mask": (1, True, True, False)}, {"matrix_members": (ROW, ROW)},
    {"planned_potentials_v": (0.2, float("inf"))},
    {"planned_potentials_v": (0.2,), "planned_potentials_unavailable_reason": "Still unknown"},
    {"repeated_potential_groups": (("r2", "r0", "r1"),)},
    {"repeated_potential_groups": (("r2",), ("r0",), ("r1",))},
    {"shape_sharing_scope_id": "not-sha256"},
])
def test_design_rejects_malformed_or_ambiguous_membership(changes):
    with pytest.raises((TypeError, ValueError)):
        _design(**changes)


def test_covariance_and_map_order_cannot_silently_detach_from_centers():
    with pytest.raises(ValueError, match="order"):
        _estimate(covariance_record_ids=("r0", "r2", "r1", "r3"))
    with pytest.raises(ValueError, match="linear_map"):
        _estimate(linear_map=(1.0, 0.0))
    with pytest.raises(ValueError, match="masked"):
        _estimate(linear_map=(0.5, -1.0, 0.5, 0.1))
    with pytest.raises(ValueError, match="member"):
        _estimate(row_identity=(*ROW[:-1], "unfitted-spot"))


def test_unavailable_values_require_reasons_and_never_become_zero():
    with pytest.raises(ValueError, match="unknown"):
        _target(unknown_reasons=())
    unknown = _target(target_population=None, unknown_reasons=(*_target().unknown_reasons, ("target_population", "Not supplied.")))
    assert SlopeTarget.from_dict(unknown.to_dict()).target_population is None
    without_covariance = _estimate(covariance_id=None, covariance_record_ids=(), covariance_unavailable_reason="Fit covariance unavailable.")
    assert without_covariance.to_dict()["covariance_id"] is None
    native_weight = replace(_weight(kind="native_estimated"), values=None, unavailable_reason="No center covariance.")
    assert native_weight.to_dict()["values"] is None


def test_frozen_objects_own_nested_sequences_and_projection_has_no_aliases():
    potentials = [0.2, -0.7, 0.2, 0.9]
    design = _design(potentials_v=potentials)
    identity = design.design_id
    potentials[0] = 99.0
    assert design.potentials_v[0] == 0.2 and design.design_id == identity
    projected = design.to_dict()
    projected["matrix_members"][0][0] = "changed"
    assert design.matrix_members[0] == ROW
    with pytest.raises(FrozenInstanceError):
        design.shape_sharing_scope_id = _sha("replacement")


@pytest.mark.parametrize("path,value", [
    (("estimate_id",), "0" * 64),
    (("linear_map", 0), 0.1),
    (("record_sha256s", 0), "f" * 64),
    (("estimator", "alignment_state"), "aligned"),
    (("estimator", "target", "center_definition"), "centroid"),
    (("estimator", "target", "design", "record_ids", 0), "swapped"),
    (("estimator", "weight", "values", 0, 0), 20.0),
])
def test_roundtrip_rejects_tampered_semantic_content(path, value):
    document = deepcopy(_estimate().to_dict())
    node = document
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises((TypeError, ValueError)):
        SlopeEstimateIdentity.from_dict(document)


def test_strict_json_boundary_rejects_missing_and_unknown_fields():
    for mutate in (lambda d: d.pop("run_id"), lambda d: d.update(independent_electrode_n=4)):
        document = _estimate().to_dict()
        mutate(document)
        with pytest.raises(ValueError, match="fields"):
            SlopeEstimateIdentity.from_dict(document)


def test_fixed_alignment_checks_realized_map_algebra_with_two_potential_identity_math():
    estimate = _estimate(kind="fixed_target_projection")
    assert sum(estimate.linear_map) == pytest.approx(0.0)
    assert sum(coefficient * potential for coefficient, potential in zip(estimate.linear_map, estimate.estimator.target.design.potentials_v, strict=True)) == pytest.approx(1.0)
    assert estimate.estimator.alignment_basis == "identical_declared_weight_and_design"
    with pytest.raises(ValueError, match="fixed projection"):
        replace(estimate, linear_map=(0.5, -1.0, 0.5, 0.0))


@pytest.mark.parametrize("values", [
    ((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    ((1, 2, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    ((0, 0, 0, 0),) * 4,
])
def test_fixed_alignment_rejects_invalid_precision(values):
    weight = replace(_weight(), values=values)
    target = _target(fixed_weight=weight)
    with pytest.raises(ValueError, match="precision"):
        SlopeEstimator("fixed_target_projection", target, weight, "Explicit fixed definition.")


def test_arbitrary_size_irregular_design_multiple_full_rows_and_nondiagonal_precision():
    row_b = (*ROW[:2], "choice-b", "candidate-b", *ROW[4:])
    records = ("source-9", "source-2", "source-4", "source-7", "source-0", "source-5")
    design = ProjectionDesign(
        record_ids=records, potentials_v=(-0.82, 0.11, 0.11, 0.55, 1.03, 1.4),
        mask=(True, True, True, True, True, False), matrix_members=(ROW, row_b),
        shape_sharing_scope_id=_sha("irregular observed matrix"),
        planned_potentials_v=(-0.82, 0.11, 0.55, 1.03, 1.4, 1.75),
    )
    weight = WeightDefinition(
        kind="fixed_predeclared", rule="declared symmetric correlated precision",
        record_ids=records, values=tuple(tuple(2.0 if i == j else 0.1 for j in range(6)) for i in range(6)),
        declaration_id=_sha("six-record predeclaration"),
    )
    target = _target(design=design, fixed_weight=weight, potential_range_v=(-0.82, 1.4))
    estimator = SlopeEstimator("fixed_target_projection", target, weight, "Exact declared fixed projection.")
    estimate = SlopeEstimateIdentity(
        estimator=estimator, row_identity=ROW, run_id="six-record-run",
        source_input_sha256=_sha("irregular observed input"),
        record_sha256s=tuple(_sha(record) for record in records),
        linear_map=estimator.fixed_projection_map(), covariance_id=_sha("six-record covariance"),
        covariance_record_ids=records,
    )
    assert SlopeEstimateIdentity.from_dict(estimate.to_dict()) == estimate
    assert estimate.estimate_id != replace(estimate, row_identity=row_b).estimate_id
    assert design.matrix_members[1] == row_b
    assert design.planned_potentials_v[-1] == 1.75
    assert design.repeated_potential_groups[1] == ("source-2", "source-4")
    assert sum(estimate.linear_map) == pytest.approx(0.0, abs=1e-14)
    assert sum(a * u for a, u in zip(estimate.linear_map, design.potentials_v, strict=True)) == pytest.approx(1.0)


def test_native_rule_and_reference_realization_change_the_correct_identity():
    estimate = _estimate()
    weight = replace(estimate.estimator.weight, values=((1.0, 0.2, 0.0, 0.0), (0.2, 2.0, 0.1, 0.0), (0.0, 0.1, 3.0, 0.0), (0.0, 0.0, 0.0, 4.0)))
    other = replace(estimate, estimator=replace(estimate.estimator, weight=weight))
    assert other.estimator.estimator_id == estimate.estimator.estimator_id
    assert other.estimate_id != estimate.estimate_id
    changed_rule = replace(estimate.estimator, weight=replace(weight, rule="separately declared covariance weighting"))
    assert changed_rule.estimator_id != estimate.estimator.estimator_id
    reference = _estimate(kind="fixed_reference_sensitivity")
    other_reference = replace(reference, estimator=replace(reference.estimator, weight=replace(reference.estimator.weight, reference_estimate_id=_sha("another reference realization"))))
    assert other_reference.estimator.estimator_id == reference.estimator.estimator_id
    assert other_reference.estimate_id != reference.estimate_id
    with pytest.raises(ValueError, match="predeclared"):
        _target(fixed_weight=reference.estimator.weight)


@pytest.mark.parametrize("path", [("estimator",), ("estimator", "target"), ("estimator", "target", "design"), ("estimator", "weight")])
def test_nested_json_boundaries_reject_unknown_fields(path):
    document = _estimate().to_dict()
    node = document
    for key in path:
        node = node[key]
    node["unrecognized"] = "not part of this scientific contract"
    with pytest.raises(ValueError, match="fields"):
        SlopeEstimateIdentity.from_dict(document)


@pytest.mark.parametrize("path,value", [
    (("estimator", "target", "reference_potential_v"), True),
    (("estimator", "target", "design", "potentials_v", 0), "0.2"),
    (("estimator", "weight", "values", 0, 0), True),
    (("estimator", "weight", "matrix_kind"), "covariance"),
    (("estimator", "weight", "weight_digest"), "not-sha256"),
])
def test_nested_json_rejects_ambiguous_numeric_and_digest_types(path, value):
    document = _estimate().to_dict()
    node = document
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises((TypeError, ValueError)):
        SlopeEstimateIdentity.from_dict(document)


@pytest.mark.parametrize("reference,weight_values", [
    (1e8, ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))),
    (0.0, ((1e16, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))),
])
def test_fixed_map_preserves_slope_and_intercept_under_numerical_scaling(reference, weight_values):
    weight = replace(_weight(), values=weight_values)
    target = _target(reference_potential_v=reference, fixed_weight=weight)
    estimator = SlopeEstimator("fixed_target_projection", target, weight, "Fixed map with numerically demanding inputs.")
    coefficients = estimator.fixed_projection_map()
    assert sum(coefficients) == pytest.approx(0.0, abs=1e-10)
    assert sum(coefficient * potential for coefficient, potential in zip(coefficients, target.design.potentials_v, strict=True)) == pytest.approx(1.0, rel=1e-10)


def test_fixed_map_comparison_does_not_accept_zero_after_potential_rescaling():
    design = _design(potentials_v=(2e15, -7e15, 2e15, 9e15))
    target = _target(design=design, potential_range_v=(-7e15, 9e15))
    estimator = SlopeEstimator("fixed_target_projection", target, target.fixed_weight, "Rescaled design uses the same fixed definition.")
    estimate = _estimate(target=target, kind="fixed_target_projection", linear_map=estimator.fixed_projection_map())
    with pytest.raises(ValueError, match="fixed projection"):
        replace(estimate, linear_map=(0.0, 0.0, 0.0, 0.0))


def test_actual_sorted_potential_group_order_is_preserved_independently_of_original_records():
    original = _design()
    sorted_groups = replace(original, repeated_potential_groups=(("r0",), ("r2", "r1")))
    restored = ProjectionDesign.from_dict(sorted_groups.to_dict())
    assert restored.repeated_potential_groups == (("r0",), ("r2", "r1"))
    assert restored.record_ids == original.record_ids
    assert restored.design_id != original.design_id
    assert _target(design=restored).target_id == _target(design=original).target_id
