from dataclasses import replace
from unittest.mock import patch

import pytest

import sers_core.fitters as fitters
from sers_core.config import built_in_acquisition_profile
from sers_core.types import ModelChoice
from test_fitters import _global_voltage_input


@pytest.fixture
def validation_spy():
    owner = fitters._validated_voltage_matrix_input_indices
    returned = []

    def validate(*args):
        indices = owner(*args)
        returned.append(indices)
        return indices

    with patch.object(
        fitters, "_validated_voltage_matrix_input_indices", side_effect=validate
    ) as spy:
        yield spy, returned


def _two_matrix_input():
    region, inputs, originals = _global_voltage_input()
    record_ids = []
    records = {}
    for spot in "AB":
        for record_id, record in originals.items():
            copied_id = record_id.replace("global-voltage/", f"global-voltage/{spot}/")
            record_ids.append(copied_id)
            records[copied_id] = replace(
                record, filepath=copied_id, spot_folder=spot, spot_letter=spot
            )
    inputs = replace(
        inputs,
        record_ids=tuple(record_ids),
        filepaths=tuple(record_ids),
        x_values=inputs.x_values * 2,
        corrected_y_values=inputs.corrected_y_values * 2,
        fit_masks=inputs.fit_masks * 2,
        sigma_values=inputs.sigma_values * 2,
        baseline_values=inputs.baseline_values * 2,
    )
    return region, inputs, records


def test_voltage_validation_reuses_direct_same_object_indices(validation_spy):
    region, inputs, records = _global_voltage_input()
    matrix = fitters.build_voltage_matrices(region, inputs, records)[0]
    fitter = fitters.StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1
    )
    validator, returned = validation_spy
    with patch.object(fitter, "_fit_voltage_set", wraps=fitter._fit_voltage_set) as solve:
        results, provenance = fitter.fit_voltage_matrix(
            matrix, inputs, ModelChoice("pseudo_voigt", 2)
        )
    assert all(result.success for result in results)
    assert provenance.matrix_id == matrix.matrix_id
    assert validator.call_count == 1
    assert returned == [(0, 1, 2)]
    assert solve.call_args.args[2] is returned[0]


@pytest.mark.parametrize("current_index", (0, 1))
def test_voltage_validation_reuses_only_current_object_in_full_scope(
    current_index, validation_spy
):
    region, inputs, records = _two_matrix_input()
    matrices = fitters.build_voltage_matrices(region, inputs, records)
    assert len(matrices) == 2
    matrix = matrices[current_index]
    fitter = fitters.StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1
    )
    validator, returned = validation_spy
    with patch.object(fitter, "_fit_voltage_set", wraps=fitter._fit_voltage_set) as solve:
        results, provenance = fitter.fit_voltage_matrix(
            matrix, inputs, ModelChoice("pseudo_voigt", 2),
            assessment_matrices=matrices,
        )
    assert all(result.success for result in results)
    assert provenance.matrix_id == matrix.matrix_id
    assert [call.args[0] for call in validator.call_args_list] == list(matrices)
    assert returned == [(0, 1, 2), (3, 4, 5)]
    assert solve.call_args.args[2] is returned[current_index]


@pytest.mark.parametrize("route", ("final", "screening"))
def test_voltage_validation_reuse_reaches_final_and_screening_routes(
    route, validation_spy
):
    region, inputs, records = _two_matrix_input()
    profile = built_in_acquisition_profile()
    if route == "final":
        fitter = fitters.StagedRegionFitter(region, profile, fit_attempts=1)
        results = fitter.fit_voltage_sets(
            inputs, ModelChoice("pseudo_voigt", 2), records
        )
        assert len(results) == 6 and all(result.success for result in results)
        solve_count = 2
    else:
        recommendation = fitters.assess_region_models(
            inputs, region, profile, fit_attempts=1,
            legacy_component_count=2, records_by_id=records,
        )
        assert recommendation.assessments
        assert all(
            assessment.fit_status == "fit_success"
            for assessment in recommendation.assessments
        )
        solve_count = 2 * len(recommendation.assessments)
    validator, returned = validation_spy
    assert validator.call_count == 2 * solve_count
    assert returned == [(0, 1, 2), (3, 4, 5)] * solve_count


def test_voltage_validation_checks_distinct_valid_current_with_equal_refs(validation_spy):
    region, inputs, records = _global_voltage_input()
    scoped = fitters.build_voltage_matrices(region, inputs, records)[0]
    current = replace(scoped)
    assert current is not scoped and current.scalar_identity == scoped.scalar_identity
    fitter = fitters.StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1
    )
    validator, returned = validation_spy
    with patch.object(fitter, "_fit_voltage_set", wraps=fitter._fit_voltage_set) as solve:
        results, _ = fitter.fit_voltage_matrix(
            current, inputs, ModelChoice("pseudo_voigt", 2),
            assessment_matrices=(scoped,),
        )
    assert all(result.success for result in results)
    assert [call.args[0] for call in validator.call_args_list] == [scoped, current]
    assert returned == [(0, 1, 2), (0, 1, 2)]
    assert returned[0] is not returned[1]
    assert solve.call_args.args[2] is returned[1]


@pytest.mark.parametrize("field", ("x", "y", "sigma"))
@pytest.mark.parametrize("invalid_digest", (False, True))
def test_voltage_validation_rejects_distinct_tampered_current_after_digest(
    field, invalid_digest, validation_spy
):
    region, inputs, records = _global_voltage_input()
    scoped = fitters.build_voltage_matrices(region, inputs, records)[0]
    changed = getattr(scoped, field).copy()
    changed[0, 0] += 0.25
    current = replace(scoped, **{field: changed})
    assert current is not scoped and current.scalar_identity == scoped.scalar_identity
    fitter = fitters.StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1
    )
    validator, _ = validation_spy
    expected_error = (
        "assessment input integrity mismatch: digest"
        if invalid_digest else "matrix input integrity mismatch: matrix numerical digest"
    )
    with patch.object(
        fitter, "_fit_voltage_set", side_effect=AssertionError("fit must not run")
    ) as solve, patch.object(
        fitters, "estimated_noise_information_criteria",
        side_effect=AssertionError("evidence must not run"),
    ) as evidence, patch.object(
        fitters, "_region_assessment_input_digest",
        wraps=fitters._region_assessment_input_digest,
    ) as digest:
        with pytest.raises(ValueError, match=expected_error):
            fitter.fit_voltage_matrix(
                current, inputs, ModelChoice("pseudo_voigt", 2),
                assessment_matrices=(scoped,),
                **({"assessment_input_sha256": "0" * 64} if invalid_digest else {}),
            )
    assert digest.call_count == 1
    expected_calls = [scoped] if invalid_digest else [scoped, current]
    assert [call.args[0] for call in validator.call_args_list] == expected_calls
    solve.assert_not_called()
    evidence.assert_not_called()


@pytest.mark.parametrize(
    ("field", "reason"),
    (
        ("x_values", "x array drift"),
        ("corrected_y_values", "y array drift"),
        ("sigma_values", "sigma array drift"),
        ("fit_masks", "active mask drift"),
    ),
)
def test_voltage_validation_rejects_companion_mutation_on_later_invocation(
    field, reason, validation_spy
):
    region, inputs, records = _global_voltage_input()
    matrix = fitters.build_voltage_matrices(region, inputs, records)[0]
    fitter = fitters.StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1
    )
    validator, _ = validation_spy
    results, _ = fitter.fit_voltage_matrix(
        matrix, inputs, ModelChoice("pseudo_voigt", 2)
    )
    assert all(result.success for result in results)
    validator.reset_mock()
    values = getattr(inputs, field)[0]
    if field == "fit_masks":
        values[0] = False
    else:
        values[0] += 0.25
    with patch.object(
        fitter, "_fit_voltage_set", side_effect=AssertionError("fit must not run")
    ) as solve, patch.object(
        fitters, "_region_assessment_input_digest",
        side_effect=AssertionError("digest must not run"),
    ) as digest:
        with pytest.raises(ValueError, match=f"matrix input integrity mismatch: {reason}"):
            fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))
    assert validator.call_count == 1
    solve.assert_not_called()
    digest.assert_not_called()
