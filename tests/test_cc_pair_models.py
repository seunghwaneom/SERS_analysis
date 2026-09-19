"""Synthetic checks for selected CC pairs with an optional CN nuisance."""
from __future__ import annotations

import csv
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.optimize import nnls
from scipy.special import expit, voigt_profile

from sers_core.cc_mechanism import CCFitSettings, _Problem, _admit, compare_cc_models
from sers_core.cc_mechanism_reporting import save_cc_mechanism_report
from sers_core.types import SpectralRecord


MODELS = ("S-free", "E-ratio", "F-dark")


def pair_settings(**changes):
    settings = CCFitSettings(
        windows_cm1=((970.0, 1070.0),),
        center_bounds_cm1=((985.0, 1015.0), (1025.0, 1055.0)),
        instrument_sigma_cm1=1.3,
        noise_sigma_counts=0.25,
        starts=2,
        max_nfev=600,
        random_seed=7341,
        profile_points=0,
        slope_bounds_cm1_per_v=(-6.0, 6.0),
        lorentz_width_bounds_cm1=(0.5, 5.0),
        g_bounds_cm1=(0.0, 10.0),
        kappa_bounds=(0.5, 2.0),
    )
    return replace(settings, **changes)


def pair_theta(model):
    values = [1000.0, 2.0, 1040.0, -1.0]
    if model == "E-ratio":
        values += [-0.35, 0.4]
    elif model == "F-dark":
        values += [4.0, np.log(1.3)]
    return np.array(values + [1.8, 2.2])


def pair_records(model="E-ratio"):
    theta = pair_theta(model)
    x = np.linspace(960.0, 1080.0, 241)
    result = []
    for index, voltage in enumerate((-0.5, 0.0, 0.5)):
        first, second = theta[0]+theta[1]*voltage, theta[2]+theta[3]*voltage
        if model == "F-dark":
            detuning = first-second
            gap = np.hypot(detuning, 2*theta[4])
            centers = [(first+second-gap)/2, (first+second+gap)/2]
            weights = np.array([(1-detuning/gap)/2, np.exp(theta[5])*(1+detuning/gap)/2])
            areas = (105.0+8*index)*weights
        elif model == "E-ratio":
            centers = [first, second]
            fraction = expit(theta[4]+theta[5]*voltage)
            areas = (105.0+8*index)*np.array([1-fraction, fraction])
        else:
            centers = [first, second]
            areas = [100.0+8*index, 72.0+5*index]
        y = voigt_profile(x[:, None]-centers, 1.3, theta[-2:]) @ areas
        y += 3.5+0.006*(x-1040.0)
        result.append(SpectralRecord(
            filepath=f"cc-pair-synthetic/fresh-{index}.asc", datetime=None,
            voltage=voltage, suffix=0, spot_folder="spot_A", spot_letter="A",
            wavenumbers=x.copy(), intensities=y,
            metadata={"metal_group_path": "Au", "voltage_kind": "applied",
                      "voltage_type": "V", "is_voltage_applied": True},
        ))
    return result


def pair_problem(model, settings=None):
    settings = settings or pair_settings()
    observations, _ = _admit(pair_records(model), settings, lambda: None)
    return _Problem(model, observations, settings, 0.0, lambda: None)


def reference_objective(problem, theta):
    """Independent QR/NNLS/lstsq projection for the declared components."""
    centers, weights = problem.centers_weights(theta)
    chi2 = 0.0
    for index, observation in enumerate(problem.obs):
        phi = voigt_profile(observation.x[:, None]-centers[index], problem.s.instrument_sigma_cm1, theta[-len(problem.s.center_bounds_cm1):])
        columns = phi if problem.model == "S-free" else np.column_stack((phi[:, :2] @ weights[index], phi[:, 2:]))
        q, _ = np.linalg.qr(observation.background, mode="reduced")
        projected = columns-q @ (q.T @ columns)
        coefficients, _ = nnls(projected, observation.y-q @ (q.T @ observation.y), maxiter=300)
        baseline = np.linalg.lstsq(observation.background, observation.y-columns @ coefficients, rcond=None)[0]
        residual = observation.y-columns @ coefficients-observation.background @ baseline
        chi2 += float(residual @ residual/problem.s.noise_sigma_counts**2)
    return chi2


@pytest.mark.parametrize("model", MODELS)
def test_pair_likelihood_gradient_matches_independent_projection(model):
    problem = pair_problem(model)
    theta = pair_theta(model)
    theta[:4] += [0.7, -0.25, -0.6, 0.2]
    theta[-2:] += [0.25, -0.2]
    if model != "S-free":
        theta[4:6] += [0.2, -0.1]
    gradient = np.empty_like(theta)
    chi2, curves = problem.evaluate(theta, curves=True, gradient=gradient)
    assert chi2 == pytest.approx(reference_objective(problem, theta), rel=5e-13, abs=1e-8)
    derivative = np.empty_like(theta)
    step = 1e-5
    for index in range(len(theta)):
        upper, lower = theta.copy(), theta.copy()
        upper[index] += step
        lower[index] -= step
        derivative[index] = (reference_objective(problem, upper)-reference_objective(problem, lower))/(2*step)
    np.testing.assert_allclose(gradient, derivative, rtol=3e-5, atol=5e-4)
    assert all(np.asarray(curve["components"]).shape == (2, len(curve["x"])) for curve in curves)
    assert not any(name.startswith("cn_") for name in problem.names)
    assert problem.k == (18 if model == "S-free" else 17)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("policy", ("disjoint", "ordered"))
def test_pair_center_constraints_and_jacobian_match_finite_differences(model, policy):
    bounds = ((985.0, 1045.0), (995.0, 1055.0)) if policy == "ordered" else pair_settings().center_bounds_cm1
    problem = pair_problem(model, pair_settings(center_bounds_cm1=bounds, cc_center_constraint_policy=policy))
    theta = pair_theta(model)
    analytic = problem.constraint_jacobian(theta)
    derivative = np.empty_like(analytic)
    step = 1e-5
    for index in range(len(theta)):
        upper, lower = theta.copy(), theta.copy()
        upper[index] += step
        lower[index] -= step
        derivative[:, index] = (problem.constraints(upper)-problem.constraints(lower))/(2*step)
    np.testing.assert_allclose(analytic, derivative, rtol=3e-7, atol=3e-7)
    assert problem.s.center_bounds_cm1 == bounds
    if policy == "ordered":
        centers, _ = problem.centers_weights(theta)
        np.testing.assert_array_equal(problem.constraints(theta)[-len(problem.obs):], centers[:, 1]-centers[:, 0])


def test_default_disjoint_guard_and_explicit_ordered_guard():
    overlapping = ((985.0, 1045.0), (995.0, 1055.0))
    with pytest.raises(ValueError, match="nonoverlapping"):
        pair_settings(center_bounds_cm1=overlapping)
    with pytest.raises(ValueError, match="policy"):
        pair_settings(cc_center_constraint_policy="guess")
    with pytest.raises(ValueError, match="ordering"):
        pair_settings(center_bounds_cm1=((1045.0, 1055.0), (985.0, 1035.0)), cc_center_constraint_policy="ordered")
    problem = pair_problem("S-free", pair_settings(center_bounds_cm1=overlapping, cc_center_constraint_policy="ordered"))
    theta = pair_theta("S-free")
    theta[:4] = [1030.0, 0.0, 1010.0, 0.0]
    assert np.min(problem.constraints(theta)[:-len(problem.obs)]) >= 0
    assert np.all(problem.constraints(theta)[-len(problem.obs):] < 0)


@pytest.fixture(scope="module")
def pair_comparison():
    return compare_cc_models(pair_records(), pair_settings())


def test_all_three_models_fit_only_pair_native_observations(pair_comparison):
    payload = pair_comparison.to_payload()
    assert payload["component_labels"] == ["CC low", "CC high"]
    assert [model["n_parameters"] for model in payload["models"]] == [18, 17, 17]
    assert {model["model_id"] for model in payload["models"]} == set(MODELS)
    for model in payload["models"]:
        assert len(model["records"]) == 3
        assert np.isfinite(model["chi2"])
        for record, source in zip(model["records"], payload["provenance"]["records"]):
            assert len(record["components"]) == len(record["areas"]) == len(record["centers_cm1"]) == 2
            np.testing.assert_array_equal(record["x"], np.asarray(source["x"])[record["native_indices"]])
            np.testing.assert_array_equal(record["y"], np.asarray(source["y"])[record["native_indices"]])
            np.testing.assert_allclose(np.asarray(record["components"]).sum(axis=0)+record["baseline"], record["fitted"])
    assert payload["models"][1]["chi2"] < 1e-7

def test_overlapping_pair_intervals_fit_jointly_without_narrowing():
    bounds = ((985.0, 1045.0), (995.0, 1055.0))
    problem = pair_problem("E-ratio", pair_settings(center_bounds_cm1=bounds, cc_center_constraint_policy="ordered"))
    start = pair_theta("E-ratio")
    start[:4] += [0.7, -0.25, -0.6, 0.2]
    evidence, fitted = problem.solve(start)
    assert evidence["success"] and fitted is not None
    assert evidence["chi2"] < 1e-7
    assert problem.s.center_bounds_cm1 == bounds
    assert np.min(problem.constraints(fitted)) >= -1e-6
    centers, _ = problem.centers_weights(fitted)
    assert np.all(centers[:, 0] <= centers[:, 1])


def test_pair_report_exports_exactly_two_branches(pair_comparison, tmp_path):
    entrypoint = save_cc_mechanism_report(pair_comparison, tmp_path / "pair-report")
    exported = json.loads((entrypoint.parent / "comparison.json").read_text(encoding="utf-8"))
    assert exported == pair_comparison.to_payload()
    with (entrypoint.parent / "components.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3*3*2
    assert {row["branch"] for row in rows} == {"CC low", "CC high"}
    document = entrypoint.read_text(encoding="utf-8")
    assert '<span style="--c:#6854a2">CN nuisance</span>' not in document
    assert '<span style="--c:#087f78">CC low</span>' in document


def test_pair_report_rejects_component_contract_mismatch(pair_comparison, tmp_path):
    payload = pair_comparison.to_payload()
    payload["component_labels"].append("CN nuisance")
    with pytest.raises(ValueError, match="center bounds"):
        save_cc_mechanism_report(payload, tmp_path / "mismatched-report")
    assert not (tmp_path / "mismatched-report").exists()


def multi_settings():
    return pair_settings(
        windows_cm1=((970.0, 1100.0), (1110.0, 1150.0)),
        center_bounds_cm1=((985.0, 1030.0), (1010.0, 1060.0), (1005.0, 1045.0),
                           (1050.0, 1090.0), (1120.0, 1140.0)),
        component_labels=("CC pair low", "CC pair high", "CC 1020", "CC 1075", "CN nuisance"),
        cc_center_constraint_policy="ordered",
        cc_ordered_component_indices=(0, 2, 1, 3),
    )


def multi_theta(model):
    return np.r_[pair_theta(model)[:-2], [1020.0, 0.5, 1075.0, -0.7, 1130.0, 1.2],
                 [1.8, 2.2, 1.3, 1.6, 1.4]]


def multi_records(model="E-ratio"):
    theta = multi_theta(model)
    x = np.linspace(960.0, 1160.0, 401)
    result = pair_records(model)
    for index, record in enumerate(result):
        voltage = record.voltage
        first, second = theta[0]+theta[1]*voltage, theta[2]+theta[3]*voltage
        if model == "F-dark":
            detuning = first-second
            gap = np.hypot(detuning, 2*theta[4])
            centers = [(first+second-gap)/2, (first+second+gap)/2]
            weights = np.array([(1-detuning/gap)/2, np.exp(theta[5])*(1+detuning/gap)/2])
            areas = (105.0+8*index)*weights
        elif model == "E-ratio":
            centers = [first, second]
            fraction = expit(theta[4]+theta[5]*voltage)
            areas = (105.0+8*index)*np.array([1-fraction, fraction])
        else:
            centers = [first, second]
            areas = [100.0+8*index, 72.0+5*index]
        centers += [1020.0+0.5*voltage, 1075.0-0.7*voltage, 1130.0+1.2*voltage]
        areas = np.r_[areas, [45.0+index, 35.0+2*index, 60.0]]
        record.wavenumbers = x.copy()
        record.intensities = voigt_profile(x[:, None]-centers, 1.3, theta[-5:]) @ areas
        record.intensities += 3.5+0.006*(x-1040.0)
    return result


@pytest.mark.parametrize("model", MODELS)
def test_four_cc_plus_cn_likelihood_and_adjacent_order_gradients(model):
    settings = multi_settings()
    observations, _ = _admit(multi_records(model), settings, lambda: None)
    problem = _Problem(model, observations, settings, 0.0, lambda: None)
    theta = multi_theta(model)
    theta[:4] += [0.7, -0.25, -0.6, 0.2]
    theta[-5:] += [0.25, -0.2, 0.1, -0.1, 0.15]
    gradient = np.empty_like(theta)
    chi2, curves = problem.evaluate(theta, curves=True, gradient=gradient)
    assert chi2 == pytest.approx(reference_objective(problem, theta), rel=5e-13, abs=1e-8)
    constraint_jacobian = problem.constraint_jacobian(theta)
    derivative = np.empty_like(theta)
    constraint_derivative = np.empty_like(constraint_jacobian)
    step = 1e-5
    for index in range(len(theta)):
        upper, lower = theta.copy(), theta.copy()
        upper[index] += step
        lower[index] -= step
        derivative[index] = (reference_objective(problem, upper)-reference_objective(problem, lower))/(2*step)
        constraint_derivative[:, index] = (problem.constraints(upper)-problem.constraints(lower))/(2*step)
    np.testing.assert_allclose(gradient, derivative, rtol=3e-5, atol=5e-4)
    np.testing.assert_allclose(constraint_jacobian, constraint_derivative, rtol=3e-7, atol=3e-7)
    centers, _ = problem.centers_weights(theta)
    np.testing.assert_array_equal(problem.constraints(theta)[-9:], np.diff(centers[:, (0, 2, 1, 3)], axis=1).ravel())
    assert all(len(curve["components"]) == 5 for curve in curves)
    assert problem.k == (42 if model == "S-free" else 41)
    assert "cn_center_ref_cm1" in problem.names and "component_3_center_ref_cm1" in problem.names


@pytest.mark.parametrize("change", [
    {"component_labels": None},
    {"component_labels": ("CC low", "CC high", "same", "same", "CN nuisance")},
    {"cc_ordered_component_indices": (0, 1, 4)},
    {"cc_ordered_component_indices": (0, 1, 1)},
    {"cc_ordered_component_indices": (1, 0, 2)},
    {"cc_ordered_component_indices": (0, True)},
])
def test_multiple_components_require_unambiguous_labels_and_cc_order(change):
    with pytest.raises(ValueError):
        replace(multi_settings(), **change)


def test_four_cc_plus_cn_fit_and_complete_export(tmp_path):
    settings = multi_settings()
    result = compare_cc_models(multi_records(), settings)
    payload = result.to_payload()
    assert payload["settings"]["center_bounds_cm1"] == [list(bound) for bound in settings.center_bounds_cm1]
    assert payload["settings"]["cc_ordered_component_indices"] == [0, 2, 1, 3]
    assert payload["component_labels"] == list(settings.component_labels)
    assert [model["n_parameters"] for model in payload["models"]] == [42, 41, 41]
    for model in payload["models"]:
        assert len(model["records"]) == 3
        for record in model["records"]:
            assert len(record["components"]) == 5
            centers = np.asarray(record["centers_cm1"])
            assert np.min(np.diff(centers[[0, 2, 1, 3]])) >= -1e-6
    entrypoint = save_cc_mechanism_report(result, tmp_path / "multiple-components")
    with (entrypoint.parent / "components.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3*3*5
    assert {row["branch"] for row in rows} == set(settings.component_labels)
    document = entrypoint.read_text(encoding="utf-8")
    assert '<span style="--c:#b54949">CC 1075</span>' in document
    assert '<span style="--c:#4278a4">CN nuisance</span>' in document


def test_ordered_bounds_reject_transitively_impossible_component_order():
    with pytest.raises(ValueError, match="ordering"):
        pair_settings(
            center_bounds_cm1=((1040.0, 1060.0), (1000.0, 1020.0), (980.0, 1050.0)),
            component_labels=("CC pair low", "CC pair high", "CC between"),
            cc_center_constraint_policy="ordered",
            cc_ordered_component_indices=(0, 2, 1),
        )
