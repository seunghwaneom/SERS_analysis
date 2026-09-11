"""Fresh synthetic behavior tests; no measured or historical inputs.

These tests are authored for Main's integration run, not executed by the worker.
"""
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import voigt_profile

import sers_core.cc_mechanism as cc_mechanism
from sers_core.cc_mechanism import (
    CCFitSettings,
    CCComparisonResult,
    _Problem,
    _admit,
    _conditional_fit,
    _profile,
    compare_cc_models,
    profile_cc_point,
)
from sers_core.types import SpectralRecord


def settings(**changes):
    declared = CCFitSettings(
        windows_cm1=((970.0, 1070.0), (1090.0, 1130.0)),
        center_bounds_cm1=((985.0, 1015.0), (1025.0, 1055.0), (1100.0, 1120.0)),
        instrument_sigma_cm1=1.5,
        noise_sigma_counts=0.2,
        starts=2,
        max_nfev=6000,
        profile_points=0,
        slope_bounds_cm1_per_v=(-6.0, 6.0),
        lorentz_width_bounds_cm1=(0.5, 5.0),
        g_bounds_cm1=(0.0, 10.0),
    )
    return replace(declared, **changes)


def records(flat=False):
    # The gap contains extra native points that must not enter any model's fit.
    x = np.linspace(960.0, 1140.0, 361)
    result = []
    for i, voltage in enumerate((-0.5, 0.0, 0.5)):
        centers = [1000.0 + 2*voltage, 1040.0 - voltage, 1110.0 + voltage]
        y = 3 + 0.01*(x-1040) + voigt_profile(x[:, None]-centers, 1.5, [2, 2.5, 1.5]) @ np.array([90+10*i, 50+5*i, 70])
        if flat:
            y = np.zeros_like(x)
        result.append(SpectralRecord(
            filepath=f"fresh-{i}.asc", datetime=None, voltage=voltage, suffix=0,
            spot_folder="spot_A", spot_letter="A", wavenumbers=x.copy(), intensities=y,
            metadata={"metal_group_path": "Au", "voltage_kind": "applied", "voltage_type": "V", "is_voltage_applied": True},
        ))
    return result


def problem(model="F-dark", *, flat=False, config=None):
    config = config or settings()
    observed, _ = _admit(records(flat), config, lambda: None)
    return _Problem(model, observed, config, 0.0, lambda: None)


def parameters(p):
    values = [1000.0, 2.0, 1040.0, -1.0]
    if p.model == "E-ratio":
        values += [np.log(0.6), 0.3]
    elif p.model == "F-dark":
        values += [5.0, np.log(1.4)]
    return np.array(values + [1110.0, 1.0, 2.0, 2.5, 1.5])


def put_exact_signal(p, theta, cc_scale=120.0):
    centers, weights = p.centers_weights(theta)
    for i, obs in enumerate(p.obs):
        phi = voigt_profile(obs.x[:, None]-centers[i], p.s.instrument_sigma_cm1, theta[-3:])
        cc = phi[:, :2] @ (np.array([cc_scale, 0.7*cc_scale]) if p.model == "S-free" else cc_scale*weights[i])
        obs.y = cc + 70*phi[:, 2] + obs.background @ np.array([2.0, 0.4, 3.0, -0.3])


@pytest.mark.parametrize("change", [
    {"starts": True}, {"profile_points": 2}, {"max_nfev": 3.0},
    {"noise_sigma_counts": 0}, {"instrument_sigma_cm1": float("nan")},
    {"kappa_bounds": [0, 4]}, {"g_bounds_cm1": [-1, 10]},
    {"windows_cm1": [[970, 1090], [1090, 1130]]},
    {"center_bounds_cm1": [[985, 1015], [1025, 1080], [1100, 1120]]},
])
def test_invalid_physical_or_numerical_declarations_fail(change):
    with pytest.raises(ValueError):
        settings(**change)


def test_json_settings_normalize_and_preserve_declared_values():
    config = settings(windows_cm1=[[1090, 1130], [970, 1070]], kappa_bounds=[0.5, 3])
    assert config.windows_cm1 == ((970.0, 1070.0), (1090.0, 1130.0))
    assert config.kappa_bounds == (0.5, 3.0)


@pytest.mark.parametrize("fault", [
    "ocv", "duplicate_id", "duplicate_x", "descending", "nan_y", "different_spot",
    "different_metal", "conflicting_metal", "two_voltages", "incomplete_window",
    "different_source_directory", "different_compound", "conflicting_compound",
])
def test_admission_rejects_ambiguous_or_invalid_domains(fault):
    series = records()
    if fault == "ocv":
        series[0].metadata["is_voltage_applied"] = False
    elif fault == "duplicate_id":
        series[1].filepath = series[0].filepath
    elif fault == "duplicate_x":
        series[0].wavenumbers[10] = series[0].wavenumbers[9]
    elif fault == "descending":
        series[0].wavenumbers = series[0].wavenumbers[::-1]
        series[0].intensities = series[0].intensities[::-1]
    elif fault == "nan_y":
        series[0].intensities[4] = np.nan
    elif fault == "different_spot":
        series[0].spot_folder = "spot_B"
    elif fault == "different_metal":
        series[0].metadata["metal_group_path"] = "Ag"
    elif fault == "conflicting_metal":
        series[0].metadata["metal"] = "Ag"
    elif fault == "two_voltages":
        series[0].voltage = series[1].voltage
    elif fault == "different_source_directory":
        series[0].filepath = "run-A/Au/CPA/SPOTA1/repeated.asc"
        series[1].filepath = "run-B/Au/CPA/SPOTA1/repeated.asc"
        series[2].filepath = "run-A/Au/CPA/SPOTA1/third.asc"
    elif fault == "different_compound":
        series[0].metadata["sam_compound"] = "CPA"
        series[1].metadata["sam_compound"] = "IrSAc"
    elif fault == "conflicting_compound":
        series[0].metadata.update(sam_compound="CPA", compound="IrSAc")
    else:
        series[0].wavenumbers = series[0].wavenumbers[25:]
        series[0].intensities = series[0].intensities[25:]
    with pytest.raises(ValueError):
        compare_cc_models(series, settings(max_nfev=1))


def test_source_spot_identity_normalizes_parent_aliases_and_known_compounds(tmp_path):
    series = records()
    parent = tmp_path / "acquisition" / "Au" / "CPA" / "SPOTA1"
    for index, record in enumerate(series):
        source_parent = parent / ".." / "SPOTA1" if index == 1 else parent
        record.filepath = str(source_parent / f"fresh-{index}.asc")
        record.metadata["sam_compound"] = ("CPA", " cpa ", "Unknown")[index]
    _, provenance = _admit(series, settings(), lambda: None)
    normalized = os.path.normcase(str(parent.resolve())).replace("\\", "/")
    assert provenance["source_spot_id"] == normalized
    assert {record["source_spot_id"] for record in provenance["records"]} == {normalized}
    assert [record["record_id"] for record in provenance["records"]] == [r.filepath for r in series]


def test_distinct_unicode_acquisition_directories_are_not_pooled(tmp_path):
    parents = [tmp_path / name / "SPOTA1" for name in ("\u00c5", "A\u030a")]
    for parent in parents:
        parent.mkdir(parents=True, exist_ok=True)
    if parents[0].samefile(parents[1]):
        pytest.skip("Filesystem treats the Unicode spellings as the same directory")
    series = records()
    for index, record in enumerate(series):
        record.filepath = str(parents[index % 2] / f"fresh-{index}.asc")
    with pytest.raises(ValueError, match="source spot"):
        compare_cc_models(series, settings(max_nfev=1))


def test_auditable_raw_provenance_roundtrips_and_detaches_acquisition_evidence():
    series = records()
    for index, record in enumerate(series):
        record.datetime = datetime(2026, 9, 10, 12, index, tzinfo=timezone.utc) if index else None
        record.suffix = 40 + index
        record.metadata["annotation"] = {"labels": ["fresh", str(index)], "integration_seconds": 2.5}
    result = compare_cc_models(series, settings(starts=1, max_nfev=1))
    payload = json.loads(json.dumps(result.to_payload(), allow_nan=False))
    provenance = payload["provenance"]
    canonical = json.dumps(provenance["records"], sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    assert sha256(canonical).hexdigest() == provenance["input_sha256"]
    for source, raw, selected in zip(series, provenance["records"], payload["input_records"]):
        assert raw["record_id"] == source.filepath
        np.testing.assert_array_equal(raw["x"], source.wavenumbers)
        np.testing.assert_array_equal(raw["y"], source.intensities)
        for evidence in (raw, selected):
            assert evidence["datetime"] == (source.datetime.isoformat() if source.datetime is not None else None)
            assert evidence["suffix"] == source.suffix
            assert evidence["spot_folder"] == source.spot_folder
            assert evidence["spot_letter"] == source.spot_letter
            assert evidence["metadata"] == source.metadata
            assert evidence["metal"] == source.metadata["metal_group_path"]
            assert evidence["voltage"] == source.voltage
        indices = selected["native_indices"]
        np.testing.assert_array_equal(selected["x"], np.asarray(raw["x"])[indices])
        np.testing.assert_array_equal(selected["y"], np.asarray(raw["y"])[indices])
    for record in series:
        record.metadata["annotation"]["labels"].append("edited")
        record.datetime = datetime(2026, 9, 11)
        record.suffix += 1
        record.spot_folder = "spot_B"
        record.spot_letter = "B"
        record.intensities[0] += 1
    assert result.to_payload() == payload
    payload["provenance"]["records"][0]["metadata"]["annotation"]["labels"].append("export edit")
    assert result.to_payload()["provenance"]["records"][0]["metadata"]["annotation"]["labels"] == ["fresh", "0"]


@pytest.mark.parametrize("field", ["metadata", "datetime", "suffix", "spot_folder", "spot_letter"])
def test_acquisition_field_changes_affect_new_input_digest(field):
    series = records()
    _, before = _admit(series, settings(), lambda: None)
    for record in series:
        if field == "metadata":
            record.metadata["annotation"] = {"integration_seconds": 3.0}
        elif field == "datetime":
            record.datetime = datetime(2026, 9, 10, tzinfo=timezone.utc)
        elif field == "suffix":
            record.suffix += 1
        elif field == "spot_folder":
            record.spot_folder = "spot_B"
        else:
            record.spot_letter = "B"
    _, after = _admit(series, settings(), lambda: None)
    assert after["input_sha256"] != before["input_sha256"]


@pytest.mark.parametrize("value", [float("nan"), {"nested": [float("inf")]}, {"not-json"}, datetime(2026, 9, 10)])
def test_nonfinite_or_nonjson_metadata_is_rejected_not_null_masked(value):
    series = records()
    series[0].metadata["annotation"] = value
    with pytest.raises(ValueError, match="finite JSON"):
        compare_cc_models(series, settings(starts=1, max_nfev=1))


def test_native_admission_copies_without_interpolation_or_double_counting():
    series = records()
    observed, provenance = _admit(series, settings(), lambda: None)
    for original, obs in zip(series, observed):
        np.testing.assert_array_equal(obs.x, original.wavenumbers[obs.indices])
        np.testing.assert_array_equal(obs.y, original.intensities[obs.indices])
        assert len(np.unique(obs.indices)) == len(obs.indices)
        assert not np.shares_memory(obs.y, original.intensities)
        assert not np.any((obs.x > 1070) & (obs.x < 1090))
    second, provenance2 = _admit(series, settings(), lambda: None)
    assert provenance["input_sha256"] == provenance2["input_sha256"]
    series[0].intensities[0] += 1  # Even excluded raw data belongs in provenance.
    _, changed = _admit(series, settings(), lambda: None)
    assert changed["input_sha256"] != provenance["input_sha256"]
    np.testing.assert_array_equal(second[0].y, observed[0].y)


def test_sub_bin_center_interval_fits_native_observations_without_interior_sample():
    series = records()
    bounds = ((999.1, 999.4), (1025.0, 1055.0), (1100.0, 1120.0))
    assert not np.any((series[0].wavenumbers >= bounds[0][0]) & (series[0].wavenumbers <= bounds[0][1]))
    payload = compare_cc_models(
        series, settings(center_bounds_cm1=bounds, starts=1, max_nfev=1),
    ).to_payload()
    for source, selected in zip(series, payload["input_records"]):
        np.testing.assert_array_equal(selected["x"], source.wavenumbers[selected["native_indices"]])
        np.testing.assert_array_equal(selected["y"], source.intensities[selected["native_indices"]])
    for model in payload["models"]:
        assert model["status"] in ("failed", "converged", "qualified")
        assert model["n_points"] == sum(len(record["x"]) for record in payload["input_records"])
        attempt = model["starts"][0]
        assert attempt["chi2"] is None or np.isfinite(attempt["chi2"])
        if model["model_id"] != "F-dark":
            seed = attempt["initial_parameters"]
            seeded_centers = [seed["lower_center_ref_cm1"] + source.voltage*seed["lower_slope_cm1_per_v"] for source in series]
            assert all(bounds[0][0] <= center <= bounds[0][1] for center in seeded_centers)
    json.dumps(payload, allow_nan=False)


@pytest.mark.parametrize("model", ["S-free", "E-ratio", "F-dark"])
def test_variable_projection_recovers_exact_full_axis_area_and_all_window_tails(model):
    p = problem(model)
    theta = parameters(p)
    put_exact_signal(p, theta)
    chi2, curves = p.evaluate(theta, curves=True)
    assert chi2 < 1e-16
    _, weights = p.centers_weights(theta)
    for i, curve in enumerate(curves):
        expected_areas = np.r_[([120, 84] if model == "S-free" else 120*weights[i]), 70]
        np.testing.assert_allclose(curve["areas"], expected_areas, atol=1e-8)
        np.testing.assert_allclose(curve["fitted"], curve["baseline"] + np.sum(curve["components"], axis=0))
        assert np.all(curve["components"][0][curve["x"] >= 1090] > 0)
        for branch in range(3):
            # Translation before integration avoids missing a narrow distant peak.
            area, _ = quad(lambda d: curve["areas"][branch]*voigt_profile(d, 1.5, theta[-3+branch]), -np.inf, np.inf)
            assert area == pytest.approx(expected_areas[branch], abs=1e-8)
            halfwidth = curve["fwhm_cm1"][branch]/2
            assert voigt_profile(halfwidth, 1.5, theta[-3+branch]) == pytest.approx(voigt_profile(0, 1.5, theta[-3+branch])/2)


def test_constrained_column_cannot_fit_independent_branch_areas_after_projection():
    empirical = problem("E-ratio")
    free = problem("S-free")
    theta = parameters(empirical)
    theta[4:6] = 0.0  # Equal branch ratio, incompatible with the generated 120:84.
    free_theta = parameters(free)
    put_exact_signal(free, free_theta)
    for source, target in zip(free.obs, empirical.obs):
        target.y = source.y.copy()
    free_chi2, _ = free.evaluate(free_theta)
    constrained_chi2, curves = empirical.evaluate(theta, curves=True)
    assert free_chi2 < 1e-16
    assert constrained_chi2 > 1
    for curve in curves:
        assert curve["areas"][0] == pytest.approx(curve["areas"][1])
        assert min(curve["areas"]) >= 0


def test_nonnegative_projection_does_not_fit_a_negative_absorption_peak():
    p = problem("S-free")
    theta = parameters(p)
    centers, _ = p.centers_weights(theta)
    for obs, center in zip(p.obs, centers):
        obs.y = -100*voigt_profile(obs.x-center[0], 1.5, theta[-3])
    chi2, curves = p.evaluate(theta, curves=True)
    assert chi2 > 0
    assert all(np.min(c["areas"]) >= 0 for c in curves)
    assert all(c["areas"][0] < 1e-8 for c in curves)


def test_fermi_bright_weight_sign_and_observed_eigenvalue_constraints():
    p = problem()
    theta = parameters(p)
    centers, weights = p.centers_weights(theta)
    assert np.all(weights[:, 0] > weights[:, 1])  # Bright f lies below dark b.
    assert np.all(centers[:, 0] < theta[0]+theta[1]*p.u)
    assert np.min(p.constraints(theta)) > 0
    theta[4] = 100
    assert np.min(p.constraints(theta)) < 0  # Bare positions alone do not admit this.
    theta[:6] = [1020, 0, 1020, 0, 0, 0]
    centers, weights = p.centers_weights(theta)
    assert np.isfinite(centers).all() and np.isfinite(weights).all()
    np.testing.assert_array_equal(weights, np.full((3, 2), 0.5))


def test_objective_budget_failure_has_no_fabricated_curves_and_strict_json():
    payload = compare_cc_models(records(), settings(max_nfev=1)).to_payload()
    assert payload["status"] == "fit_failed"
    assert payload["preferred_model"] is None
    for model in payload["models"]:
        assert model["records"] == []
        assert model["chi2"] is None and model["aicc"] is None
        assert len(model["starts"]) == 2
        assert all(not s["success"] for s in model["starts"])
    json.dumps(payload, allow_nan=False)
    cleaned = CCComparisonResult({"bad": np.array([np.inf, np.nan])}).to_payload()
    assert cleaned == {"bad": [None, None]}


@pytest.mark.parametrize("failure_stage", ["objective", "final_evaluation"])
def test_failed_candidate_evaluation_never_keeps_another_parameters_score(monkeypatch, failure_stage):
    p = problem()
    theta = parameters(p)
    evaluate = p.evaluate
    evaluated = []

    def fail_second(candidate, *args, **kwargs):
        evaluated.append(candidate.copy())
        if len(evaluated) == 2:
            raise FloatingPointError("candidate evaluation failed")
        return evaluate(candidate, *args, **kwargs)

    def minimize_to_failed_candidate(objective, z0, **kwargs):
        objective(z0)
        candidate = z0.copy()
        candidate[0] += 0.001
        if failure_stage == "objective":
            objective(candidate)
        return SimpleNamespace(x=candidate, success=True, message="candidate returned")

    monkeypatch.setattr(p, "evaluate", fail_second)
    monkeypatch.setattr(cc_mechanism, "minimize", minimize_to_failed_candidate)
    evidence, fitted = p.solve(theta)
    assert fitted is None and not evidence["success"]
    assert evidence["message"] == "candidate evaluation failed"
    assert evidence["parameters"] == p.parameter_dict(evaluated[-1])
    assert evidence["parameters"] != p.parameter_dict(evaluated[0])
    assert evidence["chi2"] is None


def test_cancellation_inside_solver_propagates_instead_of_becoming_fit_failure():
    calls = 0
    def cancel():
        nonlocal calls
        calls += 1
        if calls == 9:
            raise RuntimeError("user cancelled during fitting")
    with pytest.raises(RuntimeError, match="user cancelled"):
        compare_cc_models(records(), settings(), cancel_check=cancel)
    assert calls == 9


def test_multistarts_reproduce_native_likelihood_and_parameter_accounting():
    config = settings(starts=2)
    first = compare_cc_models(records(), config).to_payload()
    second = compare_cc_models(records(), config).to_payload()
    assert first == second
    assert first["profile"]["status"] == "profile_not_run"
    assert first["status"] == "identification_withheld"
    free = first["models"][0]
    assert free["chi2"] is not None
    assert free["n_parameters"] == 30  # 4+6 + (2+3+3+12)
    assert [m["n_parameters"] for m in first["models"]] == [30, 29, 29]
    assert free["neg2_log_likelihood"] == pytest.approx(free["chi2"] + free["n_points"]*np.log(2*np.pi*0.2**2))
    for model in first["models"]:
        assert len(model["starts"]) == 2
        for curve in model["records"]:
            source = next(r for r in records() if r.filepath == curve["record_id"])
            np.testing.assert_array_equal(curve["y"], source.intensities[curve["native_indices"]])
    json.dumps(first, allow_nan=False)


def test_fermi_fit_recovers_observed_satellite_without_a_supplied_start():
    series = records()
    for record in series:
        u, x = record.voltage, record.wavenumbers
        centers, eigenvectors = np.linalg.eigh([[1000+2*u, 4], [4, 1040-u]])
        signal = voigt_profile(x[:, None]-centers, 1.5, [2, 2.5]) @ (120*eigenvectors[0]**2)
        record.intensities = signal + 70*voigt_profile(x-(1110+u), 1.5, 1.5) + 3 + 0.01*(x-1040)
    payload = compare_cc_models(series, settings(starts=1, max_nfev=600)).to_payload()
    fitted = next(model for model in payload["models"] if model["model_id"] == "F-dark")
    assert fitted["chi2"] is not None and fitted["chi2"] < 1e-4
    for curve in fitted["records"]:
        np.testing.assert_allclose(curve["fitted"], curve["y"], atol=1e-3, rtol=0)
    # Recovering a spectrum does not establish g or a molecular mechanism.
    assert payload["status"] == "identification_withheld"


@pytest.mark.parametrize("model", ["S-free", "E-ratio", "F-dark"])
def test_projected_likelihood_gradient_matches_perturbed_spectral_objective(model):
    p = problem(model)
    theta = parameters(p)
    gradient = np.empty_like(theta)
    value, _ = p.evaluate(theta, gradient=gradient)
    assert value == pytest.approx(p.evaluate(theta)[0], abs=1e-8)
    finite_difference = np.empty_like(theta)
    for index in range(len(theta)):
        lower, upper = theta.copy(), theta.copy()
        lower[index] -= 1e-5
        upper[index] += 1e-5
        finite_difference[index] = (p.evaluate(upper)[0]-p.evaluate(lower)[0])/2e-5
    np.testing.assert_allclose(gradient, finite_difference, rtol=3e-5, atol=5e-4)


def test_conditional_solver_reoptimizes_nuisances_not_fixed_global_predictions():
    p = problem()
    theta = parameters(p)
    put_exact_signal(p, theta)
    fixed = {4: 8.0, 5: np.log(2.0)}
    fixed_nuisance = theta.copy()
    fixed_nuisance[4], fixed_nuisance[5] = fixed[4], fixed[5]
    before, _ = p.evaluate(fixed_nuisance)
    evidence, fitted = p.solve(theta, fixed)
    assert evidence["success"], evidence
    assert fitted[4] == fixed[4] and fitted[5] == fixed[5]
    assert evidence["chi2"] < before
    assert not np.allclose(fitted[:4], theta[:4])
    assert np.min(p.constraints(fitted)) >= -1e-6


def test_conditional_refit_qualifies_branch_constraint_absent_at_global_solution():
    p = problem()
    theta = parameters(p)
    put_exact_signal(p, theta)
    global_chi2, global_curves = p.evaluate(theta, curves=True)
    assert global_chi2 < 1e-16
    assert all(np.all(record["areas"] > 0) for record in global_curves)
    node, fitted = _conditional_fit(p, {4: 0.0, 5: theta[5]}, np.random.default_rng(7), theta)
    assert fitted is not None, node
    assert any(np.any(record["areas"][:2] == 0) for record in node["projected_parameters"])
    assert {"active_nonnegative_area_constraint", "degeneracy"} <= set(node["flags"])


@pytest.mark.parametrize("absent", ["cn", "one_record_cc"])
def test_conditional_refit_qualifies_zero_nuisance_or_individual_scale(absent):
    p = problem()
    theta = parameters(p)
    centers, weights = p.centers_weights(theta)
    for index, observation in enumerate(p.obs):
        phi = voigt_profile(observation.x[:, None]-centers[index], p.s.instrument_sigma_cm1, theta[-3:])
        cc_scale = -120.0 if absent == "one_record_cc" and index == 0 else 120.0
        cn_area = -70.0 if absent == "cn" and index == 0 else 70.0
        observation.y = phi[:, :2] @ (cc_scale*weights[index]) + cn_area*phi[:, 2]
    node, fitted = _conditional_fit(p, {4: theta[4], 5: theta[5]}, np.random.default_rng(7), theta)
    assert fitted is not None, node
    first = node["projected_parameters"][0]
    assert (first["areas"][2] if absent == "cn" else first["projected_scale"]) == 0
    totals = np.sum([record["areas"][:2] for record in node["projected_parameters"]], axis=0)
    assert np.all(totals > 0)  # A series-level absent-branch check cannot catch this.
    assert "active_nonnegative_area_constraint" in node["flags"]


@pytest.mark.parametrize("degeneracy", [None, "g", "equal_slopes"])
def test_exact_conditional_point_reports_its_scientific_qualifications(degeneracy):
    series = records(flat=True)
    p = problem(flat=True)
    theta = parameters(p)
    if degeneracy == "g":
        theta[4] = 0
    elif degeneracy == "equal_slopes":
        theta[3] = theta[1]
    node = profile_cc_point(
        series, settings(), g=theta[4], log_kappa=theta[5],
        initial_parameters=p.parameter_dict(theta),
    )
    assert node["success"], node
    assert all(area == 0 for record in node["projected_parameters"] for area in record["areas"])
    assert {"active_nonnegative_area_constraint", "weakbranch"} <= set(node["flags"])
    assert ("degeneracy" in node["flags"]) == (degeneracy is not None)
    assert len(node["flags"]) == len(set(node["flags"]))


def test_real_joint_profile_abstains_on_open_degenerate_absent_signal():
    config = settings(profile_points=3, profile_starts=2)
    p = problem(flat=True, config=config)
    theta = parameters(p)
    model = {"chi2": 0.0, "flags": [], "status": "converged"}
    profile = _profile(p, theta, model, np.random.default_rng(47))
    assert profile["status"] == "identification_withheld"
    assert {"open_boundaries", "weakbranch", "degeneracy", "active_constraints"} <= set(profile["flags"])
    assert profile["g_identification"] == "unknown"
    assert theta[4] in profile["g_grid"] and theta[5] in profile["log_kappa_grid"]
    assert profile["g_grid"][0] == 0 and profile["g_grid"][-1] == 10
    for node in profile["nodes"]:
        if node["success"]:
            assert node["parameters"]["g_cm1"] == node["g_cm1"]
            assert node["parameters"]["log_kappa"] == node["log_kappa"]
            assert "active_nonnegative_area_constraint" in node["flags"]
            assert len(node["flags"]) == len(set(node["flags"]))


def test_profile_does_not_promote_unsupported_node_qualifications(monkeypatch):
    p = problem(config=settings(profile_points=3))
    theta = parameters(p)

    def conditional(problem, fixed, rng, warm=None):
        candidate = theta.copy()
        candidate[4], candidate[5] = fixed[4], fixed[5]
        accepted = fixed[4] == theta[4] and fixed[5] == theta[5]
        return {
            "success": True,
            "chi2": 0.0 if accepted else problem.s.profile_delta_chi2 + 1,
            "flags": [] if accepted else ["active_nonnegative_area_constraint", "weakbranch", "degeneracy"],
        }, candidate

    monkeypatch.setattr(cc_mechanism, "_conditional_fit", conditional)
    profile = _profile(p, theta, {"chi2": 0.0, "flags": [], "status": "converged"}, np.random.default_rng(47))
    assert profile["status"] == "bounded_nominal_profile"
    assert profile["flags"] == []
    assert profile["g_identification"] == "bounded_on_declared_grid_only"
    assert any(node["flags"] for node in profile["nodes"])


def test_profile_lower_objective_invalidates_global_claim_without_clipping():
    p = problem(flat=True, config=settings(profile_points=3))
    model = {"chi2": 10.0, "flags": [], "status": "converged"}
    profile = _profile(p, parameters(p), model, np.random.default_rng(47))
    assert "profile_improves_global_fit" in profile["flags"]
    assert model["status"] == "global_convergence_invalidated"
    assert np.nanmin(profile["delta_chi2"]) < -1


def test_failed_profile_nodes_keep_null_scores_and_attempt_evidence():
    p = problem(config=settings(profile_points=3, max_nfev=1))
    profile = _profile(p, parameters(p), {"chi2": 0.0, "flags": [], "status": "converged"}, np.random.default_rng(19))
    payload = CCComparisonResult(profile).to_payload()
    assert "failed_nodes" in payload["flags"]
    assert all(not node["success"] and node["chi2"] is None for node in payload["nodes"])
    assert all(value is None for row in payload["delta_chi2"] for value in row)
    assert all(len(node["starts"]) == 2 for node in payload["nodes"])
    json.dumps(payload, allow_nan=False)
