import copy
from dataclasses import replace

import numpy as np
import pytest

from sers_core.analysis import aggregate_spot_slopes, compute_correlated_slope_inference
from sers_core.reporting import (
    AReference,
    a_reference_sha256,
    build_a_result_reference,
    load_report_manifest,
    write_report_manifest,
)
from tests.test_analysis import _correlated_slope_fixture
from tests.test_reporting import _a_reference_result, _global_reporting_result


def _different_range_inference(covariance_kind="missing"):
    fits, provenance, _ = _correlated_slope_fixture(covariance_kind=covariance_kind)
    fits = [
        replace(fit, voltage=fit.voltage - 1.0)
        if fit.spot_letter == "B" else fit
        for fit in fits
    ]
    provenance = tuple(
        replace(item, objective_row_ids=tuple(
            (matrix, spot, (float.fromhex(voltage) - 1.0).hex(), record)
            if spot == "B" else (matrix, spot, voltage, record)
            for matrix, spot, voltage, record in item.objective_row_ids
        ), center_covariance=(
            None if item.center_covariance is None else replace(
                item.center_covariance, order=tuple(
                    replace(entry, voltage_hex=(float.fromhex(entry.voltage_hex) - 1.0).hex())
                    if entry.spot_id == "B" else entry
                    for entry in item.center_covariance.order
                ),
            )
        ), center_covariance_axis_ids=tuple(
            (matrix, spot, (float.fromhex(voltage) - 1.0).hex(), record, candidate, component)
            if spot == "B" else (matrix, spot, voltage, record, candidate, component)
            for matrix, spot, voltage, record, candidate, component in item.center_covariance_axis_ids
        ))
        for item in provenance
    )
    return compute_correlated_slope_inference(
        fits[0].region_id, "pseudo_voigt_1", fits, provenance
    )


@pytest.mark.parametrize("covariance_kind", ["missing", "valid"])
def test_compute_withholds_different_range_aggregate(covariance_kind):
    slopes, covariance, aggregates = _different_range_inference(covariance_kind)
    assert len(slopes) == 2
    assert all(row.slope is not None and row.voltage_count == 3 for row in slopes)
    fits, provenance, _ = _correlated_slope_fixture(covariance_kind=covariance_kind)
    original_slopes, original_covariance, _ = compute_correlated_slope_inference(
        fits[0].region_id, "pseudo_voigt_1", fits, provenance
    )
    assert [row.slope for row in slopes] == pytest.approx([row.slope for row in original_slopes])
    if covariance_kind == "missing":
        assert covariance is None
    else:
        assert covariance.scalar_identity == original_covariance.scalar_identity
        np.testing.assert_allclose(covariance.values, original_covariance.values)
        assert all(row.interval_95 is not None for row in slopes)
    aggregate, = aggregates
    assert aggregate.status == "aggregate_slope_unavailable_incompatible_targets"
    assert aggregate.valid_spot_count == aggregate.total_spot_count == 2
    assert aggregate.method == "none"
    assert aggregate.uncertainty_unavailable_reason == "incompatible_target_mappings"
    assert all(value is None for value in (
        aggregate.mean_slope, aggregate.standard_error, aggregate.interval_95,
        aggregate.interval_type, aggregate.between_spot_sd,
        aggregate.inference, aggregate.aggregation,
    ))
    with pytest.raises(ValueError, match="different or unknown target mappings"):
        aggregate_spot_slopes(slopes, covariance)


def test_compatible_output_is_unchanged():
    fits, provenance, _ = _correlated_slope_fixture()
    slopes, covariance, aggregate = compute_correlated_slope_inference(
        fits[0].region_id, "pseudo_voigt_1", fits, provenance
    )
    assert aggregate == aggregate_spot_slopes(slopes, covariance)


def test_unknown_member_context_is_explicitly_withheld():
    fits, provenance, _ = _correlated_slope_fixture()
    slopes, covariance, _ = compute_correlated_slope_inference(
        fits[0].region_id, "pseudo_voigt_1", fits, provenance
    )
    slopes = (slopes[0], replace(slopes[1], inference=None))
    with pytest.raises(ValueError, match="target mappings"):
        aggregate_spot_slopes(slopes, covariance)
    aggregate, = aggregate_spot_slopes(slopes, covariance, withhold_incompatible_targets=True)
    assert aggregate.status == "aggregate_slope_unavailable_incompatible_targets"
    assert aggregate.valid_spot_count == 2


@pytest.mark.parametrize("changes", [
    {"mean_slope": 0.0}, {"standard_error": 0.0}, {"interval_95": (0.0, 1.0)},
    {"interval_type": "local-linear correlated-covariance 95% interval"},
    {"between_spot_sd": 0.0}, {"method": "arithmetic_mean_spot_slopes"},
    {"uncertainty_unavailable_reason": "no_valid_spot_slopes"},
    {"valid_spot_count": 0},
])
def test_withheld_result_rejects_fabricated_estimates(changes):
    _, _, aggregates = _different_range_inference()
    with pytest.raises(ValueError):
        replace(aggregates[0], **changes)


def _withheld_manifest(tmp_path):
    result = _global_reporting_result(str(tmp_path / "source.asc"))
    region = result.region_results[0]
    slopes, _, _ = _different_range_inference()
    template = region.spot_slopes[0]
    slopes = tuple(replace(
        row, region_id=template.region_id, matrix_id=template.matrix_id,
        selected_choice_id=template.selected_choice_id,
        candidate_id=template.candidate_id, component_id=template.component_id,
    ) for row in slopes)
    region = replace(
        region, spot_slopes=slopes, slope_covariance=None,
        aggregate_slopes=aggregate_spot_slopes(slopes, None, withhold_incompatible_targets=True),
    )
    return write_report_manifest(replace(result, region_results=(region,)), tmp_path / "report")


def test_withheld_report_roundtrip(tmp_path):
    manifest = _withheld_manifest(tmp_path)
    loaded = load_report_manifest(manifest)
    assert loaded["regions"][0]["aggregate_slopes"][0]["valid_spot_count"] == 2


def test_withheld_a_reference_roundtrip_and_forgery_rejection(tmp_path):
    result = _a_reference_result(str(tmp_path / "source.asc"))
    region = result.region_results[0]
    slopes, _, _ = _different_range_inference()
    slopes = tuple(replace(
        row, region_id=region.region.region_id, selected_choice_id="pseudo_voigt_2",
        candidate_id=region.region.candidate_ids[0],
    ) for row in slopes)
    region = replace(
        region, spot_slopes=slopes, slope_covariance=None,
        aggregate_slopes=aggregate_spot_slopes(slopes, None, withhold_incompatible_targets=True),
    )
    reference = build_a_result_reference(replace(result, region_results=(region,)))
    assert AReference(**reference.to_dict()) == reference
    projection = reference.to_dict()["projection"]
    projection["regions"][0]["aggregate_slopes"][0]["mean_slope"] = 0.0
    with pytest.raises(ValueError, match="withheld aggregate"):
        AReference(reference.schema_version, a_reference_sha256(reference.schema_version, projection), projection)


@pytest.mark.parametrize("mutation", ["counts", "total", "compatible_members", "unknown_group", "reason", "mean", "method"])
def test_report_rejects_forged_withholding(tmp_path, mutation):
    manifest = copy.deepcopy(_withheld_manifest(tmp_path))
    region = manifest["regions"][0]
    row = region["aggregate_slopes"][0]
    if mutation == "counts":
        row["valid_spot_count"] = 1
    elif mutation == "total":
        row["total_spot_count"] = 3
    elif mutation == "compatible_members":
        region["spot_slopes"][1]["inference"] = copy.deepcopy(region["spot_slopes"][0]["inference"])
    elif mutation == "unknown_group":
        row["component_id"] = "other-component"
    elif mutation == "reason":
        row["uncertainty_unavailable_reason"] = "no_valid_spot_slopes"
    elif mutation == "mean":
        row["mean_slope"] = 0.0
    else:
        row["method"] = "arithmetic_mean_spot_slopes"
    with pytest.raises(ValueError):
        load_report_manifest(manifest)
