from __future__ import annotations

from concurrent.futures import CancelledError
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import curve_fit
from scipy.optimize._numdiff import approx_derivative

from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    StagedRegionFitter,
    _alternative_evidence,
    assess_model_eligibility,
)
from sers_core.types import ModelChoice
from tests.test_fit_performance_accuracy import _fixture


@pytest.mark.parametrize("count", (1, 2, 3, 5))
@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
def test_record_fit_jacobian_matches_model_and_parameter_order(count, family):
    region, inputs, _, _ = _fixture(count, family, points=67, variable_grids=True)
    checked = []

    def inspect_jacobian(model, x, y, **options):
        jacobian = options.get("jac")
        assert callable(jacobian)
        parameters = options["p0"]
        observed = jacobian(x, *parameters)
        expected = approx_derivative(
            lambda values: model(x, *values), parameters, method="3-point",
            bounds=options["bounds"],
        )
        assert isinstance(observed, np.ndarray)
        assert isinstance(expected, np.ndarray)
        assert observed.shape == (x.size, parameters.size)
        np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-5)
        checked.append(x.size)
        return curve_fit(model, x, y, **options)

    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=1)
    with patch("sers_core.fitters.curve_fit", inspect_jacobian):
        result = fitter.fit(inputs, ModelChoice(family, count))
    assert all(item.success for item in result)
    assert checked == [int(mask.sum()) for mask in inputs.fit_masks]


def _assert_reference_preserved(family, count, **fixture_options):
    region, inputs, _, _ = _fixture(count, family, variable_grids=True, **fixture_options)
    profile = built_in_acquisition_profile()
    choice = ModelChoice(family, count)
    snapshots = tuple(
        tuple(value.copy() for value in values)
        for values in (inputs.x_values, inputs.corrected_y_values, inputs.fit_masks, inputs.sigma_values)
    )
    results = {}
    counts = {}
    for mode in ("analytic", "numerical"):
        count_calls = {"model": 0, "optimizer": 0}

        def run(model, *args, **kwargs):
            count_calls["optimizer"] += 1
            if mode == "numerical":
                kwargs.pop("jac", None)
            def counted(*values):
                count_calls["model"] += 1
                return model(*values)
            return curve_fit(counted, *args, **kwargs)

        fitter = StagedRegionFitter(
            region, profile, fit_attempts=2, fit_maxfev=1200,
            fit_tolerance=1e-10, random_seed=7,
        )
        with patch("sers_core.fitters.curve_fit", run):
            results[mode] = fitter._fit_choice(inputs, choice, cancel_check=None)
        counts[mode] = count_calls
    observed, actual_details = results["analytic"]
    expected, reference_details = results["numerical"]
    assert counts["analytic"]["optimizer"] == counts["numerical"]["optimizer"] == 2 * len(inputs.record_ids)
    assert counts["analytic"]["model"] < counts["numerical"]["model"] / 2
    assert all(item.success for item in observed + expected)
    for actual, reference in zip(observed, expected, strict=True):
        assert actual.parameter_order == reference.parameter_order
        assert np.isfinite(actual.covariance).all() == np.isfinite(reference.covariance).all()
        np.testing.assert_allclose(
            [part.center_cm1 for part in actual.components],
            [part.center_cm1 for part in reference.components], rtol=0, atol=1e-3,
        )
        np.testing.assert_allclose(
            np.sqrt(np.diag(actual.covariance)), np.sqrt(np.diag(reference.covariance)),
            rtol=1e-3, atol=1e-10,
        )
        np.testing.assert_allclose(actual.fitted_y, reference.fitted_y, rtol=1e-6, atol=1e-5)
        for name in ("x_roi", "y_roi", "x_corrected", "y_corrected", "sigma", "fit_mask", "baseline"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(reference, name))
        chi2 = np.sum(((actual.y_roi - actual.fitted_y) / actual.sigma) ** 2)
        reference_chi2 = np.sum(((reference.y_roi - reference.fitted_y) / reference.sigma) ** 2)
        assert chi2 <= reference_chi2 * (1 + 1e-6) + 1e-10
    actual_assessment = assess_model_eligibility(_alternative_evidence(inputs, choice, actual_details), region, profile)
    reference_assessment = assess_model_eligibility(_alternative_evidence(inputs, choice, reference_details), region, profile)
    assert actual_assessment.eligible == reference_assessment.eligible
    assert actual_assessment.rejection_reasons == reference_assessment.rejection_reasons
    for values, originals in zip(
        (inputs.x_values, inputs.corrected_y_values, inputs.fit_masks, inputs.sigma_values), snapshots, strict=True,
    ):
        for actual, original in zip(values, originals, strict=True):
            np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
@pytest.mark.parametrize("count", (1, 2, 3, 5))
def test_record_fits_preserve_reference_centers_uncertainty_and_eligibility(family, count):
    _assert_reference_preserved(family, count, points=181)


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
@pytest.mark.parametrize("case", ("overlap", "weak", "native_high_resolution"))
def test_challenging_record_fits_preserve_reference(family, case):
    _assert_reference_preserved(
        family, 2, points=701 if case == "native_high_resolution" else 181,
        separation=4.0 if case == "overlap" else 12.0, weak=case == "weak",
    )


def test_record_fit_cancellation_is_checked_inside_optimizer():
    region, inputs, _, _ = _fixture()
    inside_optimizer = False
    optimizer_finished = False

    def cancel():
        if inside_optimizer:
            raise CancelledError("cancel during individual optimizer")

    def run(*args, **kwargs):
        nonlocal inside_optimizer, optimizer_finished
        inside_optimizer = True
        result = curve_fit(*args, **kwargs)
        optimizer_finished = True
        return result

    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=1)
    with patch("sers_core.fitters.curve_fit", run), pytest.raises(CancelledError):
        fitter.fit(inputs, ModelChoice("pseudo_voigt", 2), cancel_check=cancel)
    assert not optimizer_finished
