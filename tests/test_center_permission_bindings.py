"""Permissions must use the selected final model and complete matrix membership."""

from dataclasses import replace

import pytest

from sers_core.center_permissions import region_center_permissions
from test_center_permissions import _region


def test_individual_fallback_remains_descriptive_beside_a_global_matrix():
    region = _region()
    fallback = _region(voltages=(-2.0, -1.0, 0.0, 1.0), spots=("SPOTB1",))
    matrix, = fallback.voltage_matrices
    matrix_id = "d" * 64
    matrix = replace(
        matrix, matrix_id=matrix_id, status="global_ineligible_insufficient_voltage",
        rows=tuple(replace(row, matrix_id=matrix_id) for row in matrix.rows),
    )
    region.voltage_matrices += (matrix,)
    region.fits += tuple(
        replace(fit, global_fit_id=None, fit_strategy="individual")
        for fit in fallback.fits
    )

    permissions = region_center_permissions(region)

    assert {(item.spot_id, item.center_quantification, item.trend_quantification)
            for item in permissions} == {
        ("SPOTA1", "allowed", "allowed"),
        ("SPOTB1", "allowed", "not_assessed"),
    }


def test_changing_an_objective_record_to_ocv_cannot_remove_a_residual():
    region = _region(voltages=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0))
    region.fits[0].is_voltage_applied = False

    permission, = region_center_permissions(region)

    assert permission.distinct_voltage_count == 5
    assert permission.center_quantification == "withheld"
    assert "input_integrity_mismatch" in permission.reasons


@pytest.mark.parametrize("mismatch", ["family", "count"])
def test_actual_model_must_match_the_selected_model(mismatch):
    region = _region()
    fit = region.fits[0]
    if mismatch == "family":
        fit.model_family = "asymmetric_pseudo_voigt"
    else:
        fit.components += (replace(
            fit.components[0], component_id="extra", candidate_id="extra",
        ),)

    permissions = region_center_permissions(region)

    assert all(item.center_quantification == "withheld" for item in permissions)
    assert all("input_integrity_mismatch" in item.reasons for item in permissions)


@pytest.mark.parametrize("retain_provenance", [True, False])
def test_matrix_row_cannot_disappear_from_both_result_and_provenance(retain_provenance):
    region = _region(covariance=None)
    missing = region.fits[0].filepath
    region.fits = region.fits[1:]
    provenance, = region.final_fit_provenance
    region.final_fit_provenance = (
        (replace(provenance, objective_row_ids=tuple(
            row for row in provenance.objective_row_ids if row[3] != missing
        )),) if retain_provenance else ()
    )

    permissions = region_center_permissions(region)

    assert any(missing in item.record_ids for item in permissions)
    assert all(item.trend_quantification == "withheld" for item in permissions)
    assert all("input_integrity_mismatch" in item.reasons for item in permissions)
