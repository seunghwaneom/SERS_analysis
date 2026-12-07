from __future__ import annotations

from concurrent.futures import CancelledError
from unittest.mock import patch

import numpy as np
import pytest

from sers_core.config import acquisition_profile_sha256, build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.fitters import _baseline_provenance_is_nonconverged
from sers_core.preprocess import ProjectBaselineProvider, estimate_baseline
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.types import freeze_json_mapping

LEGACY_PROFILE_SHA256 = "2ae169bb581b1b93a3853d47c795fce69bbee383ba2ecc96ae3210512e9fb797"


def _stable_profile():
    return built_in_acquisition_profile("nir-cn-stable-v2")


def _thaw(value):
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {key: _thaw(item) for key, item in value}
        return [_thaw(item) for item in value]
    return value


def _diagnostics(result) -> dict[str, object]:
    value = _thaw(result.diagnostics)
    assert isinstance(value, dict)
    return value


def _provenance_record(result) -> object:
    return freeze_json_mapping({"records": [{"record_id": "synthetic.asc", "converged": result.converged, "termination": result.termination, "diagnostics": _diagnostics(result)}]})


def _provider_run_with_comparison_delta(delta: float):
    x = np.linspace(0.0, 8.0, 9)
    y = np.array((-1.0, 1.0, -0.5, 1.5, -1.5, 0.5, -1.0, 1.0, -0.5))
    calls: list[int] = []

    def fake_arpls(_self, values, **parameters):
        max_iter = parameters["max_iter"]
        calls.append(max_iter)
        baseline = np.zeros_like(values) if max_iter == 200 else np.full_like(values, delta)
        return baseline, {"tol_history": np.full(max_iter, 1.0), "weights": np.ones_like(values)}

    with patch("pybaselines.Baseline.arpls", autospec=True, side_effect=fake_arpls):
        result = ProjectBaselineProvider().estimate(x, y, _stable_profile().discovery.baseline)
    return result, calls


def test_legacy_profile_hash_and_parameters_remain_byte_stable() -> None:
    profile = built_in_acquisition_profile()
    assert profile.profile_id == "nir-cn-v1"
    assert acquisition_profile_sha256(profile) == LEGACY_PROFILE_SHA256
    assert dict(profile.discovery.baseline.parameters) == {"diff_order": 2, "lam": 100000.0, "max_iter": 50, "tol": 0.000001}


def test_stable_profile_is_hash_distinct_and_round_trips_in_a_plan() -> None:
    profile = _stable_profile()
    assert profile.profile_id == "nir-cn-stable-v2"
    assert dict(profile.discovery.baseline.parameters) == {
        "diff_order": 2, "lam": 100000.0, "max_iter": 200,
        "stability_comparison_max_iter": 400,
        "stability_max_difference_noise_ratio": 0.1, "tol": 0.000001,
    }
    assert acquisition_profile_sha256(profile) != LEGACY_PROFILE_SHA256
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile,
        preprocessing_provenance=freeze_json_mapping({}),
    )
    restored = analysis_plan_from_dict(analysis_plan_to_dict(draft))
    assert restored == draft
    assert acquisition_profile_sha256(restored.acquisition_profile) == acquisition_profile_sha256(profile)


def test_stable_iteration_limited_output_releases_only_convergence_withholding() -> None:
    result, calls = _provider_run_with_comparison_delta(0.01)
    stability = _diagnostics(result)["output_stability"]
    assert calls == [200, 400]
    np.testing.assert_array_equal(result.baseline, np.zeros(9))
    assert result.converged is False
    assert result.termination == "iteration_limit"
    assert stability["passed"] is True
    assert stability["maximum_difference"] == pytest.approx(0.01)
    assert stability["maximum_difference_noise_ratio"] <= 0.1
    assert not _baseline_provenance_is_nonconverged(_provenance_record(result))


def test_materially_changing_iteration_limited_output_remains_withheld() -> None:
    result, calls = _provider_run_with_comparison_delta(1.0)
    stability = _diagnostics(result)["output_stability"]
    assert calls == [200, 400]
    assert stability["passed"] is False
    assert stability["maximum_difference_noise_ratio"] > 0.1
    assert _baseline_provenance_is_nonconverged(_provenance_record(result))


@pytest.mark.parametrize("values", [np.zeros(9), np.arange(3.0)])
def test_nonpositive_or_unsupported_noise_cannot_override(values: np.ndarray) -> None:
    def fake_arpls(_self, y, **parameters):
        return np.ones_like(y), {"tol_history": np.full(parameters["max_iter"], 1.0)}

    with patch("pybaselines.Baseline.arpls", autospec=True, side_effect=fake_arpls):
        result = ProjectBaselineProvider().estimate(np.arange(values.size, dtype=float), values, _stable_profile().discovery.baseline)
    stability = _diagnostics(result).get("output_stability")
    assert not stability or stability["passed"] is False
    assert _baseline_provenance_is_nonconverged(_provenance_record(result))


def test_non_iteration_limit_provider_failure_is_never_overridden() -> None:
    def fake_arpls(_self, values, **_parameters):
        return -np.ones_like(values), {"tol_history": np.full(200, 1.0)}

    with patch("pybaselines.Baseline.arpls", autospec=True, side_effect=fake_arpls) as mocked:
        result = ProjectBaselineProvider().estimate(np.arange(9.0), np.zeros(9), _stable_profile().discovery.baseline)
    assert result.termination == "insufficient_negative_residuals"
    assert mocked.call_count == 1
    assert "output_stability" not in _diagnostics(result)
    assert _baseline_provenance_is_nonconverged(_provenance_record(result))


def test_comparison_with_insufficient_negative_residuals_cannot_release_withholding() -> None:
    y = np.array((-0.001, -0.002, 1.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0))

    def fake_arpls(_self, values, **parameters):
        baseline = np.zeros_like(values) if parameters["max_iter"] == 200 else np.full_like(values, -0.01)
        return baseline, {"tol_history": np.ones(parameters["max_iter"])}

    with patch("pybaselines.Baseline.arpls", autospec=True, side_effect=fake_arpls):
        result = estimate_baseline(np.arange(y.size, dtype=float), y, _stable_profile().discovery.baseline)

    assert result.termination == "iteration_limit"
    assert _diagnostics(result)["output_stability"]["passed"] is False
    assert _baseline_provenance_is_nonconverged(_provenance_record(result))


def test_cancellation_is_checked_before_bounded_comparison() -> None:
    primary_finished = False

    def cancel() -> None:
        if primary_finished:
            raise CancelledError()

    def fake_arpls(_self, values, **parameters):
        nonlocal primary_finished
        primary_finished = True
        return np.zeros_like(values), {"tol_history": np.full(parameters["max_iter"], 1.0)}

    y = np.array((-1.0, 1.0, -0.5, 1.5, -1.5, 0.5, -1.0, 1.0, -0.5))
    with patch("pybaselines.Baseline.arpls", autospec=True, side_effect=fake_arpls) as mocked:
        with pytest.raises(CancelledError):
            estimate_baseline(np.arange(9.0), y, _stable_profile().discovery.baseline, cancel_check=cancel)
    assert mocked.call_count == 1


def test_real_provider_public_api_runs_on_synthetic_spectrum() -> None:
    x = np.linspace(2180.0, 2300.0, 241)
    y = 20.0 + 0.02 * (x - 2180.0) + np.sin(np.arange(x.size) * 1.7) * 0.02
    y += 3.0 * np.exp(-0.5 * ((x - 2240.0) / 2.0) ** 2)
    result = estimate_baseline(x, y, _stable_profile().discovery.baseline)
    diagnostics = _diagnostics(result)
    assert result.baseline.shape == x.shape
    assert np.all(np.isfinite(result.corrected))
    if result.termination == "iteration_limit":
        assert diagnostics["output_stability"]["comparison_max_iter"] == 400


def test_recommended_iarpls_profile_and_generalized_stability_bounds() -> None:
    from sers_core.config import RECOMMENDED_ACQUISITION_PROFILE_ID
    from sers_core.types import BaselineSpec

    profile = built_in_acquisition_profile(RECOMMENDED_ACQUISITION_PROFILE_ID)
    assert profile.profile_id == "nir-cn-iarpls-v3"
    assert profile.discovery.baseline.method == "iarpls"
    assert dict(profile.discovery.baseline.parameters)["reference_dx_cm1"] == pytest.approx(0.63)

    x = np.linspace(0.0, 8.0, 9)
    y = np.array((-1.0, 1.0, -0.5, 1.5, -1.5, 0.5, -1.0, 1.0, -0.5))
    spec = BaselineSpec(
        method="iarpls",
        parameters=freeze_json_mapping({
            "lam": 1e5, "tol": 1e-6, "max_iter": 150, "diff_order": 2,
            "stability_comparison_max_iter": 300, "stability_max_difference_noise_ratio": 0.25,
        }),
        context_pad_cm1=25.0,
        provider="pybaselines",
        provider_version="1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )

    def fake_iarpls(_self, values, **parameters):
        return np.zeros_like(values), {"tol_history": np.full(parameters["max_iter"], 1.0)}

    with patch("pybaselines.Baseline.iarpls", autospec=True, side_effect=fake_iarpls):
        result = estimate_baseline(x, y, spec)
    assert _diagnostics(result)["output_stability"]["passed"] is True
    assert _diagnostics(result)["output_stability"]["comparison_max_iter"] == 300
