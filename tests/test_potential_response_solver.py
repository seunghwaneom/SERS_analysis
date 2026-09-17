from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from sers_core.models import observed_pseudo_voigt_unit_area
from sers_core.potential_response import (
    _background_basis,
    fit_group,
    independent_jacobian_check,
    _ModelProblem,
    _Noise,
    _normalise_group,
    _profile_noise,
)
from sers_core.potential_response_types import BandRole, PotentialResponseSettings
from sers_core.spectral_projection import whiten_ar1
from concurrent.futures import CancelledError


def synthetic_joint_group(seed=718):
    rng = np.random.default_rng(seed)
    bands = (
        BandRole("CC_low", "low", (1920, 1978), "synthetic-protocol"),
        BandRole("CC_mid", "mid", (1970, 2022), "synthetic-protocol"),
        BandRole("CC_high", "high", (2010, 2080), "synthetic-protocol"),
        BandRole("CN", "cn", (2210, 2260), "synthetic-protocol"),
        BandRole("band_2176", "u2176", (2140, 2200), "synthetic-protocol"),
    )
    records = []
    for i, voltage in enumerate([-0.4, -0.2, 0.0, 0.2, 0.4]):
        # Different nonuniform native grids, retained gaps, no interpolation for fitting.
        x = np.linspace(1700, 2400, 141) + 0.15 * np.sin(np.arange(141))
        x[0], x[-1] = 1700, 2400
        indices = np.delete(np.arange(141), [12 + i, 65 + i])
        x = x[indices]
        fraction = expit(0.4 + 1.7 * voltage)
        areas = [
            1800 * fraction * 0.6,
            1800 * fraction * 0.4,
            1800 * (1 - fraction),
            1500,
            800,
        ]
        centers = np.array([1951, 1998, 2037, 2234, 2172]) + voltage * np.array(
            [4, 4, -2, 1.5, 7]
        )
        y = 25 + 0.01 * (x - 2050) + 0.00002 * (x - 2050) ** 2
        for area, center, width, eta in zip(
            areas, centers, [15, 19, 23, 16, 20], [0.2, 0.3, 0.5, 0.4, 0.65]
        ):
            y += area * observed_pseudo_voigt_unit_area(x, center, width, eta)
        y += rng.normal(0, 0.3, len(x))
        records.append(
            {
                "record_id": f"synthetic-{i}",
                "voltage": voltage,
                "x": x,
                "y": y,
                "native_indices": indices,
                "metadata": {"source_kind": "synthetic"},
                "timestamp": None,
            }
        )
    group = {
        "group_id": "synthetic-joint-native",
        "identity": {"metal": "Au", "source_spot_id": "synthetic/A"},
        "records": records,
        "expected_record_ids": [r["record_id"] for r in records],
    }
    settings = PotentialResponseSettings(
        bands=bands,
        models=("RS",),
        starts=2,
        max_nfev=1200,
        noise_model="white",
        noise_max_iterations=4,
        seed=281,
    )
    return group, settings


@pytest.mark.parametrize("noise_model", ["white", "ar1"])
def test_penalized_noise_profile_uses_active_sigma(noise_model):
    group, settings = synthetic_joint_group()
    settings = replace(
        settings,
        noise_model=noise_model,
        baseline_penalty=4.0,
    )
    _, _, records = _normalise_group(group, settings, None)
    problem = _ModelProblem("RS", records[:2], settings, 0.0, None)
    current = _Noise(0.35 if noise_model == "ar1" else 0.0, 2.75)
    vector = problem.initial()

    profiled, details = _profile_noise(problem, vector, current, settings)

    assert details["active_sigma"] == pytest.approx(current.sigma)
    assert details["wrss_physical"] == pytest.approx(
        current.sigma**2 * details["wrss_active_sigma"]
    )
    evaluation = problem.evaluate(
        vector,
        _Noise(profiled.rho, current.sigma),
        curves=False,
    )
    expected_sigma = np.sqrt(
        current.sigma**2
        * evaluation["wrss"]
        / sum(len(record.x) for record in records[:2])
    )
    assert profiled.sigma == pytest.approx(expected_sigma, rel=1e-10)


def test_joint_fit_reconstructs_native_data_objective_and_noise_without_false_states():
    group, settings = synthetic_joint_group()
    result = fit_group(group, settings)
    model = result["models"]["RS"]
    assert model["records"], model
    assert model["n_parameters"] < model["n_points"]
    assert len(model["starts"]) == settings.starts
    assert len(model["final_start_solutions"]) == settings.starts
    rss = penalty = 0
    for original, fit in zip(group["records"], model["records"]):
        assert np.array_equal(original["x"], fit["x"])
        assert np.array_equal(original["y"], fit["y"])
        assert np.array_equal(original["native_indices"], fit["native_indices"])
        reconstructed = np.array(fit["baseline"]) + np.sum(fit["components"], axis=0)
        assert np.allclose(reconstructed, fit["fitted"], rtol=1e-12)
        residual = original["y"] - reconstructed
        whitened = whiten_ar1(
            residual,
            original["native_indices"],
            rho=model["noise"]["rho"],
            sigma=model["noise"]["sigma"],
        )
        assert np.allclose(whitened, fit["whitened_residual"], atol=1e-9)
        rss += float(whitened @ whitened)
        penalty += float(np.dot(fit["penalty_residual"], fit["penalty_residual"]))
    assert rss == pytest.approx(model["wrss"], rel=1e-8)
    assert rss + penalty == pytest.approx(model["objective"], rel=1e-8)
    assert model["objective"] == min(
        row["objective"] for row in model["final_start_solutions"]
    )
    if not model["noise"]["converged"] or not model["optimizer"]["converged"]:
        assert model["covariance"] is None
    assert model["interpretation_scope"] == "conditional"
    _, _, records = _normalise_group(group, settings, None)
    problem = _ModelProblem(
        "RS",
        records,
        settings,
        result["reference_voltage"],
        None,
    )
    reported_noise = _Noise(model["noise"]["rho"], model["noise"]["sigma"])
    profiled, _ = _profile_noise(
        problem,
        np.asarray(model["vector"], dtype=float),
        reported_noise,
        settings,
    )
    delta = max(
        abs(profiled.rho - reported_noise.rho),
        abs(profiled.sigma - reported_noise.sigma)
        / max(reported_noise.sigma, 1e-12),
    )
    if model["noise"]["converged"]:
        assert delta <= settings.noise_tolerance


def test_rank_deficient_background_objective_matches_reconstructed_residual():
    _, template = synthetic_joint_group()
    settings = replace(
        template,
        models=("E3",),
        baseline_penalty=0.0,
        knot_spacing_cm1=100.0,
        noise_model="white",
        eta=0.0,
        fit_eta=False,
    )
    x = np.r_[np.linspace(1700.0, 1710.0, 11), np.linspace(2390.0, 2400.0, 11)]
    background, _, _ = _background_basis(settings, x)
    q, _ = np.linalg.qr(background, mode="reduced")
    unmodelled = q[:, 4]
    least_squares_background = background @ np.linalg.lstsq(
        background,
        unmodelled,
        rcond=None,
    )[0]
    assert background.shape == (22, 10)
    assert np.linalg.matrix_rank(background) == 8
    assert np.dot(
        unmodelled - least_squares_background,
        unmodelled - least_squares_background,
    ) == pytest.approx(1.0, abs=1e-12)

    response = 20.0 + unmodelled
    group = {
        "group_id": "rank-deficient-background",
        "identity": {"metal": "Au", "source_spot_id": "source/A"},
        "records": [
            {
                "record_id": f"U{index}",
                "voltage": voltage,
                "x": x,
                "y": response,
                "native_indices": np.arange(len(x)),
                "metadata": {},
                "timestamp": None,
            }
            for index, voltage in enumerate((0.0, 0.2))
        ],
    }
    _, _, records = _normalise_group(group, settings, None)
    problem = _ModelProblem("E3", records, settings, 0.0, None)
    vector = problem.initial()
    for width_index, _ in problem.width_indexes.values():
        vector[width_index] = settings.fwhm_bounds_cm1[0]

    evaluation = problem.evaluate(vector, _Noise(0.0, 1.0), curves=True)
    reconstructed_wrss = 0.0
    for record in evaluation["records"]:
        reconstructed = np.asarray(record["baseline"]) + np.sum(
            record["components"],
            axis=0,
        )
        assert np.allclose(reconstructed, record["fitted"], rtol=1e-12, atol=1e-12)
        residual = np.asarray(record["y"]) - reconstructed
        assert np.allclose(residual, record["residual"], rtol=1e-12, atol=1e-12)
        reconstructed_wrss += float(residual @ residual)
    assert reconstructed_wrss == pytest.approx(2.0, abs=1e-10)
    assert evaluation["wrss"] == pytest.approx(reconstructed_wrss, abs=1e-10)
    assert evaluation["objective"] == pytest.approx(reconstructed_wrss, abs=1e-10)


def test_final_noise_mismatch_invalidates_earlier_convergence(monkeypatch):
    import sers_core.potential_response as core

    group, settings = synthetic_joint_group()
    settings = replace(settings, starts=1, max_nfev=1, noise_max_iterations=1)
    profiled_vectors = []

    def profile(problem, vector, current, settings):
        profiled_vectors.append(vector.copy())
        # The outer iteration appears converged. Every final-pass certificate
        # then contradicts that earlier state, including the last bounded check.
        sigma = current.sigma if len(profiled_vectors) == 1 else current.sigma * 2
        return _Noise(current.rho, sigma), {"method": "forced_final_mismatch"}

    monkeypatch.setattr(core, "_profile_noise", profile)
    model = fit_group(group, settings)["models"]["RS"]
    assert len(profiled_vectors) == 4
    assert np.array_equal(profiled_vectors[-1], model["vector"])
    assert model["noise"]["history"][0]["delta"] == 0.0
    assert model["noise"]["converged"] is False
    assert "noise_not_converged" in model["flags"]
    assert model["covariance"] is None


def test_parameter_origin_does_not_follow_display_reference_record():
    group, settings = synthetic_joint_group()
    settings = replace(
        settings,
        u0=0.1,
        reference_record_id="synthetic-0",
        starts=1,
        max_nfev=1,
        noise_max_iterations=1,
    )
    result = fit_group(group, settings)
    assert result["u0"] == 0.1
    assert result["reference_record_voltage"] == -0.4
    model = result["models"]["RS"]
    assert not model["optimizer"]["converged"]
    assert model["covariance"] is None
    assert "multistart_basin_unverified" in model["flags"]


def test_one_potential_does_not_identify_response_and_cancellation_propagates():
    group, settings = synthetic_joint_group()
    group["records"] = group["records"][:1]
    with pytest.raises(ValueError, match="two distinct"):
        fit_group(group, settings)

    def cancel():
        raise CancelledError()

    with pytest.raises(CancelledError):
        fit_group(group, settings, cancel)


def test_numerical_jacobian_is_checked_on_same_parameter_origin():
    group, settings = synthetic_joint_group()
    _, _, records = _normalise_group(group, settings, None)
    problem = _ModelProblem("RS", records, settings, 0.0, None)
    check = independent_jacobian_check(group, settings, "RS", problem.initial())
    assert np.isfinite(check["max_absolute_difference"])
    assert check["max_absolute_difference"] < 0.03


def _raw_records(group, tmp_path):
    from sers_core.types import SpectralRecord

    return [
        SpectralRecord(
            filepath=str(tmp_path / "A" / f"{r['record_id']}.asc"),
            datetime=None,
            voltage=r["voltage"],
            suffix=str(i),
            spot_folder="A",
            spot_letter="A",
            wavenumbers=r["x"],
            intensities=r["y"],
            metadata={
                "source_kind": "synthetic",
                "voltage_kind": "applied",
                "is_voltage_applied": True,
                "metal": "Au",
                "compound": "CPA",
                "native_indices": r["native_indices"].tolist(),
            },
        )
        for i, r in enumerate(group["records"])
    ]


def test_no_finite_models_cannot_be_reported_as_complete(monkeypatch, tmp_path):
    import sers_core.potential_response as core

    group, settings = synthetic_joint_group()
    monkeypatch.setattr(
        core,
        "_fit_model",
        lambda *args, **kwargs: core._failed_model_output(
            "RS", "no finite solution", attempted=True
        ),
    )
    result = core.run_potential_response(
        _raw_records(group, tmp_path), settings
    ).to_payload()
    assert result["status"] == "fit_failed" and result["execution_status"] == "failed"
    assert result["n_used"] == 0 and result["n_expected"] == 1
    assert result["groups"][0]["status"] == "failed"
    assert result["failures"]


def test_group_rejection_retains_raw_records_and_not_attempted_models(tmp_path):
    import sers_core.potential_response as core

    group, settings = synthetic_joint_group()
    records = [replace(r, voltage=0.0) for r in _raw_records(group, tmp_path)]
    result = core.run_potential_response(records, settings).to_payload()
    assert result["status"] == "fit_failed"
    failed = result["groups"][0]
    assert len(failed["records"]) == 5
    assert failed["models"]["RS"]["status"] == "not_attempted"
    assert failed["models"]["RS"]["covariance"] is None
    assert failed["models"]["RS"]["parameters"] == {}
