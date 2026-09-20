from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sers_core.cpa_band import compare_cpa_band
from sers_core.cpa_batch_evidence import decode_cc_result, encode_cc_result
from tests.p1_support import actual_cc_fixture

def test_real_cc_round_trip_is_typed_complete_pre_assignment_and_owned(tmp_path: Path) -> None:
    # Given: three real parsed CC records fitted by the actual numerical engine.
    fixture = actual_cc_fixture(tmp_path)
    original = compare_cpa_band(
        fixture.records[0],
        replace(fixture.results[0].settings, check_sensitivity=True),
    )

    # When: the pre-assignment result is encoded and decoded twice.
    payload = encode_cc_result(original)
    first = decode_cc_result(payload)
    second = decode_cc_result(payload)

    # Then: canonical re-encoding and every primary/sensitivity numerical field agree.
    assert encode_cc_result(first) == payload
    assert type(first) is type(original)
    assert first.settings == original.settings
    assert first.center_drifts_cm1 == original.center_drifts_cm1
    assert len(first.fits) == len(original.fits) == 5
    for actual, expected in zip(first.fits, original.fits, strict=True):
        assert actual.choice == expected.choice
        assert actual.flags == expected.flags
        assert actual.centers_cm1 == expected.centers_cm1
        assert actual.center_standard_errors_cm1 == expected.center_standard_errors_cm1
        assert actual.optimization_rounds == expected.optimization_rounds
        assert actual.optimization_termination == expected.optimization_termination
        np.testing.assert_array_equal(actual.parameters, expected.parameters)
        np.testing.assert_array_equal(actual.baseline_coefficients, expected.baseline_coefficients)
        np.testing.assert_array_equal(actual.x, expected.x)
        np.testing.assert_array_equal(actual.raw_y, expected.raw_y)
        np.testing.assert_array_equal(actual.baseline, expected.baseline)
        np.testing.assert_array_equal(actual.components, expected.components)
        np.testing.assert_array_equal(actual.fitted_y, expected.fitted_y)
        assert actual.component_labels == ()
        assert actual.component_identity_status == "not_assessed"
    assert len(first.sensitivity_fits) == len(original.sensitivity_fits) == 10
    for actual, expected in zip(first.sensitivity_fits, original.sensitivity_fits, strict=True):
        assert actual.choice == expected.choice
        assert actual.bounds_cm1 == expected.bounds_cm1
        assert actual.center_standard_errors_cm1 == expected.center_standard_errors_cm1
        np.testing.assert_array_equal(actual.parameters, expected.parameters)
        np.testing.assert_array_equal(actual.x, expected.x)
        np.testing.assert_array_equal(actual.raw_y, expected.raw_y)
        np.testing.assert_array_equal(actual.components, expected.components)
        np.testing.assert_array_equal(actual.fitted_y, expected.fitted_y)
    first.fits[0].fitted_y[0] += 1.0
    first.notes = ("changed",)
    assert first.fits[0].fitted_y[0] != second.fits[0].fitted_y[0]
    assert second.notes == original.notes

def test_cc_nonfinite_tags_round_trip_and_assigned_evidence_is_rejected(tmp_path: Path) -> None:
    # Given: a real pre-assignment fit with whitelisted unavailable/non-finite diagnostics.
    original = actual_cc_fixture(tmp_path).results[0]
    original.fits[0].aicc = np.inf
    original.fits[0].residual_lag1 = np.nan
    original.fits[0].center_start_spans_cm1 = (np.inf,)

    # When: it crosses the codec seam.
    restored = decode_cc_result(encode_cc_result(original))

    # Then: distinctions are restored exactly, while cohort labels cannot cross the seam.
    assert np.isposinf(restored.fits[0].aicc)
    assert np.isnan(restored.fits[0].residual_lag1)
    assert np.isposinf(restored.fits[0].center_start_spans_cm1[0])
    original.fits[0].component_labels = ("branch-1",)
    original.fits[0].component_identity_status = "tracked_post_fit"
    with pytest.raises(ValueError, match="pre-assignment"):
        encode_cc_result(original)

@pytest.mark.parametrize(
    "field",
    ("assignment_rms_cm1", "assignment_runner_up_rms_cm1"),
)
def test_cc_decoder_rejects_assignment_scalar_in_pre_assignment_evidence(
    tmp_path: Path,
    field: str,
) -> None:
    # Given: a genuine canonical CC payload carrying assignment state at the declared scalar.
    unavailable = (
        f'"{field}":{{"availability":"unavailable","nonfinite":null,"value":null}}'
    ).encode()
    finite = (
        f'"{field}":{{"availability":"finite","nonfinite":null,"value":1.0}}'
    ).encode()
    payload = encode_cc_result(actual_cc_fixture(tmp_path).results[0]).replace(
        unavailable,
        finite,
        1,
    )

    # When / Then: the decoder refuses post-assignment state at the pre-assignment seam.
    with pytest.raises(ValueError, match="pre-assignment"):
        decode_cc_result(payload)
