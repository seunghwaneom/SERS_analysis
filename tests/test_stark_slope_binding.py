from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sers_core._covariance_math import covariance_bilinear
from sers_core.analysis import aggregate_spot_slopes, compute_correlated_slope_inference
from sers_core.publication_estimands import SlopeEstimateIdentity
from sers_core.publication_metadata import ExperimentalMetadata
from sers_core.stark_slope_binding import bind_slope_results
from tests.test_analysis import _correlated_slope_fixture


def _inputs(**kwargs):
    fits, provenances, _ = _correlated_slope_fixture(**kwargs)
    bases = {}
    output = compute_correlated_slope_inference(
        fits[0].region_id, "pseudo_voigt_1", fits, provenances, basis_collector=bases,
    )
    raw = {fit.filepath: sha256(fit.filepath.encode()).hexdigest() for fit in fits}
    metadata = {fit.filepath: ExperimentalMetadata(observed_potential_v=fit.voltage) for fit in fits}
    return fits, provenances, output, bases, raw, metadata


def _bind(output, bases, raw, metadata, run_id="actual-test-run"):
    return bind_slope_results(output[0], bases, run_id=run_id,
                              raw_sha256_by_record=raw, metadata_by_record=metadata)


def test_optional_collector_keeps_default_numerical_outputs_exact():
    fits, provenances, captured, bases, _, _ = _inputs()
    default = compute_correlated_slope_inference(fits[0].region_id, "pseudo_voigt_1", fits, provenances)
    assert default[0] == captured[0]
    assert np.array_equal(default[1].values, captured[1].values)
    assert default[1].order == captured[1].order
    assert default[2] == captured[2]
    assert set(bases) == {row.identity for row in default[0]}


def test_repeated_potentials_keep_actual_two_stage_map_and_cross_spot_covariance():
    _, _, output, bases, raw, metadata = _inputs()
    batch = _bind(output, bases, raw, metadata)
    assert len(batch.compatible_groups) == 1
    assert len(batch.compatible_groups[0]) == 2
    full_maps = []
    for row, binding in zip(batch.spot_slopes, batch.bindings, strict=True):
        estimate = SlopeEstimateIdentity.from_dict(binding["estimate"])
        basis = bases[row.identity]
        indices = basis["member_axis_indices"]
        original_y = basis["original_centers_cm1"][indices]
        covariance = basis["matrix_covariance_cm2"][np.ix_(indices, indices)]
        actual_map = np.asarray(estimate.linear_map)
        assert actual_map @ original_y == pytest.approx(row.slope, abs=1e-12)
        assert np.sqrt(actual_map @ covariance @ actual_map) == pytest.approx(row.standard_error)
        assert np.array_equal(actual_map, basis["full_slope_map"][indices])
        u = np.asarray(estimate.estimator.target.design.potentials_v)
        design = np.column_stack((np.ones(len(u)), u))
        direct_gls = np.linalg.solve(design.T @ np.linalg.solve(covariance, design),
                                     np.linalg.solve(covariance, design).T)[1]
        assert not np.allclose(actual_map, direct_gls, atol=1e-6, rtol=1e-6)
        precision = np.asarray(estimate.estimator.weight.values)
        assert np.linalg.matrix_rank(precision) == 3
        assert estimate.estimator.alignment_state == "unresolved"
        assert row.inference.target_id == estimate.estimator.target.target_id
        full_maps.append(basis["full_slope_map"])
    covariance = next(iter(bases.values()))["matrix_covariance_cm2"]
    propagated = np.asarray([[covariance_bilinear(left, covariance, right) for right in full_maps]
                             for left in full_maps])
    assert np.array_equal(propagated, output[1].values)
    json.dumps(batch.bindings, allow_nan=False)
    groups = [aggregate_spot_slopes(group, output[1]) for group in batch.compatible_groups]
    assert groups[0][0].mean_slope == output[2][0].mean_slope
    assert groups[0][0].standard_error == output[2][0].standard_error


def test_equal_ranges_but_different_ordered_designs_are_separate_groups():
    _, _, first, first_bases, first_raw, first_metadata = _inputs(spots=("A",), voltages=(0.0, 1.0, 2.0))
    _, _, second, second_bases, second_raw, second_metadata = _inputs(spots=("B",), voltages=(0.0, 0.5, 2.0))
    rows = first[0] + second[0]
    batch = bind_slope_results(rows, first_bases | second_bases, run_id="mixed-design-run",
                              raw_sha256_by_record=first_raw | second_raw,
                              metadata_by_record=first_metadata | second_metadata)
    assert len(batch.compatible_groups) == 2
    assert batch.spot_slopes[0].inference.voltage_range_v == batch.spot_slopes[1].inference.voltage_range_v
    assert batch.spot_slopes[0].inference.target_id != batch.spot_slopes[1].inference.target_id
    with pytest.raises(ValueError, match="target mappings"):
        aggregate_spot_slopes(batch.spot_slopes, None)


@pytest.mark.parametrize("kind", ["missing", "rank_deficient", "ill_conditioned"])
def test_unavailable_covariance_stays_descriptive_with_explicit_unknowns(kind):
    _, _, output, bases, raw, metadata = _inputs(covariance_kind=kind)
    batch = _bind(output, bases, raw, metadata)
    for row, binding in zip(batch.spot_slopes, batch.bindings, strict=True):
        assert row.interval_95 is None and row.standard_error is None
        assert binding["estimate"] is None and binding["native_weight"] is None
        assert binding["target"]["reference_scale"] is None
        assert binding["target"]["ir_convention"] is None
        assert binding["target"]["reference_potential_v"] is None
        assert binding["target"]["fixed_weight"] is None
        assert row.inference.estimate_id is None
        assert row.inference.independent_unit_count is None
        indices = bases[row.identity]["member_axis_indices"]
        original_y = bases[row.identity]["original_centers_cm1"][indices]
        assert np.asarray(binding["descriptive_original_center_map"]) @ original_y == pytest.approx(row.slope)


@pytest.mark.parametrize("kwargs", [{"voltages": (0.0, 1.0)}, {"break_identity_for_spot": "A"}])
def test_ineligible_rows_keep_collected_failure_and_mask(kwargs):
    _, _, output, bases, raw, metadata = _inputs(**kwargs)
    batch = _bind(output, bases, raw, metadata)
    for row, binding in zip(batch.spot_slopes, batch.bindings, strict=True):
        if row.method == "none":
            assert binding["estimate"] is None
            assert binding["estimate_unavailable_reason"] == row.uncertainty_unavailable_reason
            assert binding["basis"]["full_slope_map"] is None
    json.dumps(batch.bindings, allow_nan=False)


@pytest.mark.parametrize("mutation", ["missing_raw", "invalid_raw", "duplicate_raw_alias", "missing_metadata", "metadata_potential", "member_order", "map", "collapse"])
def test_binding_rejects_unverifiable_or_ambiguous_basis(mutation):
    _, _, output, bases, raw, metadata = _inputs()
    first = next(iter(raw))
    basis = next(iter(bases.values()))
    if mutation == "missing_raw":
        raw.pop(first)
    elif mutation == "invalid_raw":
        raw[first] = "unknown"
    elif mutation == "duplicate_raw_alias":
        raw[first.upper()] = raw[first]
    elif mutation == "missing_metadata":
        metadata.pop(first)
    elif mutation == "metadata_potential":
        metadata[first] = replace(metadata[first], observed_potential_v=123.0)
    elif mutation == "member_order":
        basis["member_axis_indices"] = basis["member_axis_indices"][::-1]
    elif mutation == "map":
        basis["full_slope_map"][0] += 0.1
    else:
        basis["collapse_transform"][0, 0] += 0.1
    with pytest.raises(ValueError):
        _bind(output, bases, raw, metadata)


def test_windows_path_alias_lookup_keeps_original_raw_keys_and_axis_ids():
    fits, provenances, _, _, raw, metadata = _inputs(spots=("A",))
    rename = {fit.filepath: "D:\\raw\\" + fit.filepath for fit in fits}
    old = provenances[0]
    order = tuple(replace(entry, record_id=rename[entry.record_id]) for entry in old.center_covariance.order)
    covariance = replace(old.center_covariance, order=order)
    provenance = replace(old, objective_row_ids=tuple((entry.matrix_id, entry.spot_id, entry.voltage_hex, entry.record_id) for entry in order),
                         center_covariance=covariance, center_covariance_axis_ids=covariance.scalar_identity)
    fits = [replace(fit, filepath=rename[fit.filepath]) for fit in fits]
    bases = {}
    output = compute_correlated_slope_inference(fits[0].region_id, "pseudo_voigt_1", fits, (provenance,), basis_collector=bases)
    raw_aliases = {rename[key].replace("\\", "\\\\"): value for key, value in raw.items()}
    metadata = {rename[key]: value for key, value in metadata.items()}
    batch = _bind(output, bases, raw_aliases, metadata)
    binding = batch.bindings[0]
    assert binding["ordered_full_raw_source_keys"] == list(raw_aliases)
    assert binding["estimate"]["estimator"]["target"]["design"]["record_ids"] == list(rename.values())


def test_shared_raw_change_changes_estimate_identity_even_for_other_spot():
    _, _, output, bases, raw, metadata = _inputs()
    before = _bind(output, bases, raw, metadata)
    changed = dict(raw)
    changed[next(record for record in raw if record.startswith("B-"))] = "e" * 64
    after = _bind(output, bases, changed, metadata)
    assert before.spot_slopes[0].inference.target_id == after.spot_slopes[0].inference.target_id
    assert before.spot_slopes[0].inference.estimate_id != after.spot_slopes[0].inference.estimate_id
    changed_run = _bind(output, bases, raw, metadata, run_id="another-actual-run")
    assert changed_run.spot_slopes[0].inference.estimate_id != before.spot_slopes[0].inference.estimate_id


def test_same_raw_record_cannot_claim_two_spots_in_shared_matrix():
    _, _, output, bases, raw, metadata = _inputs()
    for basis in bases.values():
        order = list(basis["center_axis_order"])
        first_a = next(axis for axis in order if axis[1] == "A")
        b_index = next(index for index, axis in enumerate(order) if axis[1] == "B")
        axis = order[b_index]
        order[b_index] = (*axis[:3], first_a[3], *axis[4:])
        basis["center_axis_order"] = tuple(order)
    with pytest.raises(ValueError, match="raw record.*spot|acquisition identity"):
        _bind(output, bases, raw, metadata)


def test_multiple_components_per_raw_spectrum_keep_shared_covariance_basis():
    fits, provenances, _, _, raw, metadata = _inputs()
    provenance = provenances[0]
    order = tuple(axis for original in provenance.center_covariance.order
                  for axis in (original, replace(original, candidate_id="candidate-2", component_id="component-2")))
    values = np.kron(provenance.center_covariance.values, np.array([[1.0, 0.2], [0.2, 2.0]]))
    covariance = replace(provenance.center_covariance, values=values, order=order,
                         condition_number=float(np.linalg.cond(values)))
    provenance = replace(provenance, center_covariance=covariance,
                         center_covariance_axis_ids=covariance.scalar_identity)
    fits = [replace(fit, components=(*fit.components, replace(fit.components[0], candidate_id="candidate-2",
                                                             component_id="component-2", center_cm1=fit.components[0].center_cm1 + 10))) for fit in fits]
    bases = {}
    output = compute_correlated_slope_inference("region-1", "pseudo_voigt_1", fits, (provenance,), basis_collector=bases)
    batch = _bind(output, bases, raw, metadata)
    assert len(batch.spot_slopes) == 4
    assert len(batch.compatible_groups) == 2
    assert all(len(binding["basis"]["center_axis_order"]) == 24 for binding in batch.bindings)
    assert all(binding["estimate"] is not None for binding in batch.bindings)


@pytest.mark.parametrize("field,value", [
    ("matrix_input_sha256", "unknown"),
    ("assessment_input_sha256", "not-a-digest"),
    ("matrix_input_sha256", "d" * 64),
    ("assessment_input_sha256", "e" * 64),
    ("center_covariance_source", "fabricated_source"),
    ("center_covariance_source", None),
    ("center_covariance_method", "different_method"),
    ("center_covariance_method", None),
])
def test_collected_provenance_mutation_is_rejected(field, value):
    _, _, output, bases, raw, metadata = _inputs()
    next(iter(bases.values()))[field] = value
    with pytest.raises(ValueError, match="provenance|SHA256|basis"):
        _bind(output, bases, raw, metadata)
