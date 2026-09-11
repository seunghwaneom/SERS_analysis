"""Self-contained synthetic parity checks for the accelerated CC optimizer."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import nnls
from scipy.special import expit, voigt_profile

import sers_core.cc_mechanism as accelerated_cc
from sers_core.types import SpectralRecord


def _settings(*, max_nfev: int = 600):
    return accelerated_cc.CCFitSettings(
        windows_cm1=((970.0, 1070.0), (1090.0, 1130.0)),
        center_bounds_cm1=((985.0, 1015.0), (1025.0, 1055.0), (1100.0, 1120.0)),
        instrument_sigma_cm1=1.3,
        noise_sigma_counts=0.25,
        starts=1,
        max_nfev=max_nfev,
        random_seed=7341,
        profile_points=0,
        slope_bounds_cm1_per_v=(-6.0, 6.0),
        lorentz_width_bounds_cm1=(0.5, 5.0),
        g_bounds_cm1=(0.0, 10.0),
        kappa_bounds=(0.5, 2.0),
    )


def _theta(model: str) -> np.ndarray:
    values = [1000.0, 2.0, 1040.0, -1.0]
    if model == "E-ratio":
        values += [-0.35, 0.4]
    elif model == "F-dark":
        values += [4.0, np.log(1.3)]
    return np.array(values + [1110.0, 1.0, 1.8, 2.2, 1.4])


def _seed(model: str) -> np.ndarray:
    perturbation = [0.7, -0.25, -0.6, 0.2]
    if model == "E-ratio":
        perturbation += [0.2, -0.15]
    elif model == "F-dark":
        perturbation += [0.6, -0.1]
    perturbation += [-0.4, 0.15, 0.25, -0.2, 0.15]
    return _theta(model) + np.asarray(perturbation)


def _records(model: str) -> list[SpectralRecord]:
    x = np.linspace(960.0, 1140.0, 181)
    theta = _theta(model)
    result = []
    for index, voltage in enumerate((-0.5, 0.0, 0.5)):
        first = theta[0] + theta[1]*voltage
        second = theta[2] + theta[3]*voltage
        if model == "F-dark":
            detuning = first-second
            gap = np.hypot(detuning, 2*theta[4])
            centers = np.array([
                (first+second-gap)/2,
                (first+second+gap)/2,
                theta[6]+theta[7]*voltage,
            ])
            ratio = detuning/gap
            weights = np.array([(1-ratio)/2, np.exp(theta[5])*(1+ratio)/2])
            areas = np.r_[(105.0+8*index)*weights, 65.0]
        elif model == "E-ratio":
            centers = np.array([first, second, theta[6]+theta[7]*voltage])
            upper_fraction = expit(theta[4]+theta[5]*voltage)
            areas = np.array([
                (105.0+8*index)*(1-upper_fraction),
                (105.0+8*index)*upper_fraction,
                65.0,
            ])
        else:
            centers = np.array([first, second, theta[4]+theta[5]*voltage])
            areas = np.array([100.0+8*index, 72.0+5*index, 65.0])
        phi = voigt_profile(x[:, None]-centers, 1.3, theta[-3:])
        y = phi @ areas + 3.5 + 0.006*(x-1040.0)
        result.append(SpectralRecord(
            filepath=f"optimizer-synthetic/fresh-{index}.asc",
            datetime=None,
            voltage=voltage,
            suffix=0,
            spot_folder="spot_A",
            spot_letter="A",
            wavenumbers=x.copy(),
            intensities=y,
            metadata={
                "metal_group_path": "Au",
                "voltage_kind": "applied",
                "voltage_type": "V",
                "is_voltage_applied": True,
            },
        ))
    return result


def _problem(model: str, *, max_nfev: int = 600):
    config = _settings(max_nfev=max_nfev)
    observations, _ = accelerated_cc._admit(_records(model), config, lambda: None)
    return accelerated_cc._Problem(model, observations, config, 0.0, lambda: None)


def _reference_evaluate(problem, theta: np.ndarray):
    """Direct QR/NNLS/lstsq variable projection, independent of evaluate()."""
    centers, weights = problem.centers_weights(theta)
    total = 0.0
    curves = []
    for index, (observation, center) in enumerate(zip(problem.obs, centers)):
        phi = voigt_profile(
            observation.x[:, None]-center,
            problem.s.instrument_sigma_cm1,
            theta[-3:],
        )
        columns = (
            phi
            if problem.model == "S-free"
            else np.column_stack((phi[:, :2] @ weights[index], phi[:, 2]))
        )
        q_background, _ = np.linalg.qr(observation.background, mode="reduced")
        projected_columns = columns-q_background @ (q_background.T @ columns)
        projected_y = observation.y-q_background @ (q_background.T @ observation.y)
        coefficients, _ = nnls(projected_columns, projected_y, maxiter=300)
        baseline_coefficients = np.linalg.lstsq(
            observation.background,
            observation.y-columns @ coefficients,
            rcond=None,
        )[0]
        baseline = observation.background @ baseline_coefficients
        fitted = baseline+columns @ coefficients
        residual = observation.y-fitted
        total += float(residual @ residual/problem.s.noise_sigma_counts**2)
        areas = (
            coefficients
            if problem.model == "S-free"
            else np.r_[coefficients[0]*weights[index], coefficients[1]]
        )
        curves.append({
            "areas": areas,
            "baseline_coefficients": baseline_coefficients,
            "fitted": fitted,
            "residual": residual,
        })
    return total, curves


def _put_active_nnls_signal(problem, theta: np.ndarray) -> None:
    centers, _ = problem.centers_weights(theta)
    for observation, center in zip(problem.obs, centers):
        phi = voigt_profile(
            observation.x[:, None]-center,
            problem.s.instrument_sigma_cm1,
            theta[-3:],
        )
        observation.y = (
            phi @ np.array([-120.0, 55.0, 70.0])
            + observation.background @ np.array([2.0, 0.3, 3.0, -0.2])
        )


@pytest.mark.parametrize("model", ["S-free", "E-ratio", "F-dark"])
def test_center_constraint_jacobian_matches_finite_difference(model):
    problem = _problem(model)
    theta = _seed(model)
    analytic = problem.constraint_jacobian(theta)
    finite_difference = np.empty_like(analytic)
    step = 1e-5
    for index in range(len(theta)):
        lower = theta.copy()
        upper = theta.copy()
        lower[index] -= step
        upper[index] += step
        finite_difference[:, index] = (problem.constraints(upper)-problem.constraints(lower))/(2*step)
    np.testing.assert_allclose(analytic, finite_difference, rtol=3e-7, atol=3e-7)


def test_fermi_constraint_jacobian_has_finite_one_sided_g_derivative_at_degeneracy():
    problem = _problem("F-dark")
    theta = _theta("F-dark")
    theta[:5] = [1020.0, 0.0, 1020.0, 0.0, 0.0]
    jacobian = problem.constraint_jacobian(theta)
    assert np.isfinite(jacobian).all()
    for record_index in range(len(problem.obs)):
        assert jacobian[3*record_index, 4] == -1.0
        assert jacobian[3*record_index+1, 4] == 1.0


@pytest.mark.parametrize("model", ["S-free", "E-ratio", "F-dark"])
def test_projected_likelihood_and_gradient_match_reference_qr_nnls_lstsq(model):
    problem = _problem(model)
    theta = _seed(model)
    reference_chi2, reference_curves = _reference_evaluate(problem, theta)
    gradient = np.empty_like(theta)
    chi2, curves = problem.evaluate(theta, curves=True, gradient=gradient)

    np.testing.assert_allclose(chi2, reference_chi2, rtol=5e-13, atol=1e-8)
    for curve, reference in zip(curves, reference_curves):
        np.testing.assert_allclose(curve["areas"], reference["areas"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(
            curve["baseline_coefficients"],
            reference["baseline_coefficients"],
            rtol=1e-12,
            atol=1e-9,
        )
        np.testing.assert_allclose(curve["fitted"], reference["fitted"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(curve["residual"], reference["residual"], rtol=1e-12, atol=1e-9)

    finite_difference = np.empty_like(theta)
    step = 1e-5
    for index in range(len(theta)):
        lower = theta.copy()
        upper = theta.copy()
        lower[index] -= step
        upper[index] += step
        finite_difference[index] = (
            _reference_evaluate(problem, upper)[0]-_reference_evaluate(problem, lower)[0]
        )/(2*step)
    np.testing.assert_allclose(gradient, finite_difference, rtol=3e-5, atol=5e-4)


def test_projected_residual_matches_reference_with_active_nnls_constraint():
    problem = _problem("S-free")
    theta = _theta("S-free")
    _put_active_nnls_signal(problem, theta)

    reference_chi2, reference_curves = _reference_evaluate(problem, theta)
    gradient = np.empty_like(theta)
    chi2, curves = problem.evaluate(theta, curves=True, gradient=gradient)

    assert all(curve["areas"][0] == 0.0 for curve in reference_curves)
    assert all(curve["areas"][0] == 0.0 for curve in curves)
    np.testing.assert_allclose(chi2, reference_chi2, rtol=5e-13, atol=1e-8)
    for curve, reference in zip(curves, reference_curves):
        np.testing.assert_allclose(curve["areas"], reference["areas"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(curve["fitted"], reference["fitted"], rtol=1e-12, atol=1e-9)

    finite_difference = np.empty_like(theta)
    step = 1e-5
    for index in range(len(theta)):
        lower = theta.copy()
        upper = theta.copy()
        lower[index] -= step
        upper[index] += step
        finite_difference[index] = (
            _reference_evaluate(problem, upper)[0]-_reference_evaluate(problem, lower)[0]
        )/(2*step)
    np.testing.assert_allclose(gradient, finite_difference, rtol=3e-5, atol=5e-4)


def test_solve_cache_is_built_after_synthetic_response_mutation(monkeypatch):
    problem = _problem("S-free")
    theta = _theta("S-free")
    _put_active_nnls_signal(problem, theta)
    expected_chi2 = problem.evaluate(theta)[0]
    objective_values = []

    def accept_start(objective, z0, **kwargs):
        value, _ = objective(z0)
        objective_values.append(value*problem.n)
        return SimpleNamespace(x=z0, success=True, message="accepted synthetic start")

    monkeypatch.setattr(accelerated_cc, "minimize", accept_start)
    evidence, fitted = problem.solve(theta)
    assert fitted is not None and evidence["success"]
    assert objective_values == pytest.approx([expected_chi2])
    assert evidence["chi2"] == pytest.approx(expected_chi2)


def test_successful_optimizer_result_is_rejected_when_center_constraints_fail(monkeypatch):
    problem = _problem("F-dark")
    theta = _theta("F-dark")
    observed_jacobians = []

    def return_infeasible(objective, z0, **kwargs):
        objective(z0)
        observed_jacobians.append(kwargs["constraints"]["jac"](z0))
        return SimpleNamespace(x=np.zeros_like(z0), success=True, message="deliberately infeasible")

    monkeypatch.setattr(accelerated_cc, "minimize", return_infeasible)
    evidence, fitted = problem.solve(theta)
    assert observed_jacobians and np.isfinite(observed_jacobians[0]).all()
    assert fitted is None and not evidence["success"]
    assert evidence["minimum_center_constraint_cm1"] < -accelerated_cc.NUMERICS["center_constraint_tolerance_cm1"]
    assert evidence["message"] == "deliberately infeasible"


def test_objective_call_budget_remains_a_per_start_hard_limit(monkeypatch):
    problem = _problem("S-free", max_nfev=2)
    theta = _theta("S-free")

    def exhaust(objective, z0, **kwargs):
        objective(z0)
        objective(z0)
        objective(z0)
        raise AssertionError("budget exception was not raised")

    monkeypatch.setattr(accelerated_cc, "minimize", exhaust)
    evidence, fitted = problem.solve(theta)
    assert fitted is None and not evidence["success"]
    assert evidence["nfev"] == 2
    assert evidence["message"] == "objective evaluation budget exhausted"


def test_cancellation_from_inside_accelerated_objective_is_not_a_failed_start(monkeypatch):
    calls = 0

    def cancel() -> None:
        nonlocal calls
        calls += 1
        if calls == 6:
            raise RuntimeError("cancel accelerated fit")

    def enter_objective(objective, z0, **kwargs):
        objective(z0)
        raise AssertionError("cancellation did not propagate")

    monkeypatch.setattr(accelerated_cc, "minimize", enter_objective)
    with pytest.raises(RuntimeError, match="cancel accelerated fit"):
        accelerated_cc.compare_cc_models(
            _records("S-free"), _settings(), cancel_check=cancel,
        )
    assert calls == 6


@pytest.mark.parametrize("model", ["S-free", "E-ratio", "F-dark"])
def test_accelerated_solver_reports_reference_likelihood_and_hard_feasibility(model):
    problem = _problem(model)
    evidence, fitted = problem.solve(_seed(model))
    assert fitted is not None and evidence["success"], evidence
    assert evidence["nfev"] <= problem.s.max_nfev
    assert np.min(problem.constraints(fitted)) >= -accelerated_cc.NUMERICS["center_constraint_tolerance_cm1"]
    reference_chi2, _ = _reference_evaluate(problem, fitted)
    assert evidence["chi2"] == pytest.approx(reference_chi2, rel=5e-13, abs=1e-8)
