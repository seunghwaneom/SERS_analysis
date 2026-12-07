from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sers_core.adaptive_peak_search import (
    AdaptivePeakSearchConfig, AdaptivePeakSearchResult, _fit_choice, _morphology,
    _native_rows, run_adaptive_peak_search,
)
from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import RegionModelInput
from sers_core.peak_search_models import evaluate
from sers_core.types import PeakCandidate, SelectedRegion


def _fixture(y=None, *, flags=(), rows=1):
    x = np.linspace(2200.0, 2280.0, 161)
    if y is None:
        y = evaluate("pseudo_voigt", x, (100.0, 2238.0, 8.0, 0.3))
    candidate = PeakCandidate("detected-one", 2238.0, 100.0, 8.0, rows, rows, 1.0, (), flags)
    inputs = RegionModelInput(
        record_ids=tuple(f"/synthetic/spot-{i}.asc" for i in range(rows)),
        filepaths=tuple(f"/synthetic/spot-{i}.asc" for i in range(rows)),
        x_values=tuple(x.copy() for _ in range(rows)), corrected_y_values=tuple(y.copy() for _ in range(rows)),
        sigma_values=tuple(np.full(x.size, 0.5) for _ in range(rows)),
        fit_masks=tuple(np.ones(x.size, dtype=bool) for _ in range(rows)),
        baseline_values=tuple(np.zeros(x.size) for _ in range(rows)),
        selected_candidates=(candidate,), baseline_provenance=(), likelihood="estimated_noise_gaussian",
    )
    region = SelectedRegion("region", (2200.0, 2280.0), (candidate.candidate_id,), "automatic", "synthetic")
    config = AdaptivePeakSearchConfig(fit_attempts=1, max_nfev=400, compare_independent_shape=False)
    return inputs, region, built_in_acquisition_profile(), config


def test_single_peak_stays_single_and_json_is_finite_immutable():
    args = _fixture()
    original = args[0].corrected_y_values[0].copy()
    result = run_adaptive_peak_search(*args)
    payload = result.to_dict()
    assert {model["component_count"] for model in payload["models"]} == {1}
    assert payload["best_choice_id"] == "pseudo_voigt_1_shared"
    assert payload["quantification"]["slope"] == "withheld"
    assert payload["stability"]["status"] == "not_computed"
    assert payload["suitability"]["center_status"] == "conditional_descriptive"
    assert payload["suitability"]["reason_codes"] == []
    for model in payload["models"]:
        np.testing.assert_array_equal(model["rows"][0]["observed_y"], original)
    json.dumps(payload, allow_nan=False)
    payload["policy"]["max_components"] = 100
    assert result.to_dict()["policy"]["max_components"] == 3
    np.testing.assert_array_equal(original, args[0].corrected_y_values[0])


def test_unresolved_shoulder_can_expand_without_manufactured_candidate():
    x = np.linspace(2200.0, 2280.0, 161)
    y = evaluate("pseudo_voigt", x, (120.0, 2238.0, 7.0, 0.4))
    y += evaluate("pseudo_voigt", x, (35.0, 2244.0, 7.0, 0.4))
    inputs, region, profile, config = _fixture(y)
    payload = run_adaptive_peak_search(inputs, region, profile, replace(config, fit_attempts=2)).to_dict()
    expanded = [model for model in payload["models"] if model["component_count"] == 2]
    assert expanded
    assert payload["search"]["count_expansion_triggered"]
    assert payload["detected_candidate_ids"] == ["detected-one"]
    successful = [model for model in expanded if model["fit_success"]]
    assert successful
    for model in successful:
        assert model["latent_component_count"] == 1
        assert "latent_component" in model["warning_codes"]
        assert model["quantification"]["slope"] == "withheld"
        assert model["quantification"]["center_status"] == "withheld"
        assert "latent_component" in model["quantification"]["reason_codes"]
        assert sorted(item or "" for item in model["rows"][0]["candidate_associations"]) == ["", "detected-one"]
    assert region.candidate_ids == ("detected-one",)


def test_flat_top_adds_single_broad_shapes_and_separates_saturation():
    x = np.linspace(2200.0, 2280.0, 161)
    y = evaluate("generalized_gaussian", x, (100.0, 2238.0, 25.0, 4.0))
    payload = run_adaptive_peak_search(*_fixture(y)).to_dict()
    assert payload["morphology"]["flat_top"]
    assert not payload["morphology"]["possible_saturation"]
    assert "generalized_gaussian_1_shared" in {model["choice_id"] for model in payload["models"]}
    assert payload["best_choice_id"] == "generalized_gaussian_1_shared"
    saturated = run_adaptive_peak_search(*_fixture(np.minimum(y, 75.0))).to_dict()
    assert saturated["morphology"]["possible_saturation"]
    assert all("possible_saturation" in model["warning_codes"] for model in saturated["models"])
    assert saturated["suitability"]["center_status"] == "withheld"
    assert "possible_saturation" in saturated["suitability"]["reason_codes"]


def test_path_rename_preserves_scientific_seed_and_result():
    inputs, region, profile, config = _fixture()
    original = run_adaptive_peak_search(inputs, region, profile, config).to_dict()
    candidate = replace(inputs.selected_candidates[0], candidate_id="renamed-candidate")
    moved = replace(inputs, record_ids=("/moved/data.asc",), filepaths=("/moved/data.asc",), selected_candidates=(candidate,))
    renamed = run_adaptive_peak_search(moved, replace(region, candidate_ids=(candidate.candidate_id,)), profile, config).to_dict()
    assert renamed["input_sha256"] == original["input_sha256"]
    assert renamed["best_choice_id"] == original["best_choice_id"]
    assert [m["aicc"] for m in renamed["models"]] == [m["aicc"] for m in original["models"]]


def test_independent_shape_control_uses_same_native_observations():
    inputs, region, profile, config = _fixture(rows=2)
    payload = run_adaptive_peak_search(inputs, region, profile, replace(config, compare_independent_shape=True)).to_dict()
    assert {model["shape_policy"] for model in payload["models"]} == {"shared", "independent"}
    assert {model["n_points"] for model in payload["models"]} == {322}
    assert payload["best_choice_id"].endswith("shared")


def test_config_bounds_input_integrity_and_cancellation():
    with pytest.raises(ValueError):
        AdaptivePeakSearchConfig(minimum_fwhm_cm1=90)
    with pytest.raises(ValueError):
        AdaptivePeakSearchConfig(bootstrap_samples=-1)
    with pytest.raises(TypeError, match="compare_background_modes"):
        AdaptivePeakSearchConfig(compare_background_modes=1)
    inputs, region, profile, config = _fixture()
    with pytest.raises(ValueError, match="noise"):
        run_adaptive_peak_search(replace(inputs, sigma_values=(np.zeros(161),)), region, profile, config)
    class Cancelled(Exception):
        pass
    def cancel():
        raise Cancelled()
    with pytest.raises(Cancelled):
        run_adaptive_peak_search(inputs, region, profile, config, cancel_check=cancel)


def test_one_block_bootstrap_is_empirical_and_keeps_fixed_choice_pool():
    inputs, region, profile, config = _fixture()
    progress = []
    payload = run_adaptive_peak_search(inputs, region, profile, replace(config, bootstrap_samples=1),
                                       progress_callback=lambda current, total: progress.append((current, total))).to_dict()
    assert payload["stability"]["requested_samples"] == 1
    assert payload["stability"]["successful_samples"] == 1
    assert set(model["choice_id"] for model in payload["stability"]["models"]) == set(payload["ranking"])
    assert payload["stability"]["reference_choice_id"] == payload["best_choice_id"]
    assert progress[-1][0] == progress[-1][1]
    assert all(current < total for current, total in progress[:-1])


def test_discovery_policy_is_bound_and_evidence_tampering_rejected():
    inputs, region, profile, config = _fixture()
    original = run_adaptive_peak_search(inputs, region, profile, config)
    changed_profile = replace(profile, discovery=replace(profile.discovery, maximum_width_cm1=50.0))
    changed = run_adaptive_peak_search(inputs, region, changed_profile, config)
    assert changed.input_sha256 != original.input_sha256
    payload = original.to_dict()
    assert AdaptivePeakSearchResult.from_dict(payload).to_dict() == payload
    payload["models"][0]["aicc"] += 1.0
    with pytest.raises(ValueError, match="digest"):
        AdaptivePeakSearchResult.from_dict(payload)


@pytest.fixture(scope="module")
def serialized_search_result():
    return run_adaptive_peak_search(*_fixture())


def _rehash_evidence(payload):
    payload.pop("evidence_sha256", None)
    payload["evidence_sha256"] = sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    return payload


@pytest.mark.parametrize("scope", ("top", "model"))
@pytest.mark.parametrize("field,value", (
    ("status", "approved"), ("center", "permitted"),
    ("center_status", "validated"), ("slope", "permitted"),
    ("final_promotion", True), ("final_promotion", 0),
))
def test_rehashed_evidence_cannot_strengthen_exploratory_permissions(serialized_search_result, scope, field, value):
    from sers_core.adaptive_peak_search_reporting import (
        adaptive_peak_search_json, read_adaptive_peak_search_json,
    )

    payload = serialized_search_result.to_dict()
    owner = payload if scope == "top" else payload["models"][0]
    owner["quantification"][field] = value
    _rehash_evidence(payload)
    with pytest.raises(ValueError, match="quantification"):
        AdaptivePeakSearchResult.from_dict(payload)
    with pytest.raises(ValueError, match="quantification"):
        adaptive_peak_search_json(payload)
    # Independently rebuild both public integrity hashes, so refusal proves
    # permission validation rather than an ordinary accidental-change check.
    result_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, allow_nan=False).encode()
    envelope = {"schema": "sers-adaptive-peak-search-export/v1", "result": payload,
                "result_sha256": sha256(result_bytes).hexdigest()}
    with pytest.raises(ValueError, match="quantification"):
        read_adaptive_peak_search_json(json.dumps(envelope))


@pytest.mark.parametrize("scope", ("top", "model"))
@pytest.mark.parametrize("value", (None, [], "exploratory_only"))
def test_rehashed_evidence_requires_quantification_mappings(serialized_search_result, scope, value):
    payload = serialized_search_result.to_dict()
    owner = payload if scope == "top" else payload["models"][0]
    owner["quantification"] = value
    with pytest.raises(ValueError, match="quantification"):
        AdaptivePeakSearchResult.from_dict(_rehash_evidence(payload))


@pytest.mark.parametrize("scope,field", (
    ("top", "status"), ("top", "slope"), ("top", "final_promotion"),
    ("model", "center"), ("model", "slope"), ("model", "final_promotion"),
))
def test_rehashed_evidence_requires_explicit_exploratory_permissions(serialized_search_result, scope, field):
    payload = serialized_search_result.to_dict()
    owner = payload if scope == "top" else payload["models"][0]
    del owner["quantification"][field]
    with pytest.raises(ValueError, match="quantification"):
        AdaptivePeakSearchResult.from_dict(_rehash_evidence(payload))


def test_early_v1_without_descriptive_suitability_remains_exploratory(serialized_search_result):
    payload = serialized_search_result.to_dict()
    payload.pop("suitability", None)
    payload.pop("background_sensitivity", None)
    payload.pop("numerical_seed_sha256", None)
    payload["policy"].pop("compare_background_modes", None)
    for owner in (payload, *payload["models"]):
        owner["quantification"].pop("center_status", None)
        owner["quantification"].pop("reason_codes", None)
    _rehash_evidence(payload)
    assert AdaptivePeakSearchResult.from_dict(payload).to_dict() == payload


def test_optional_background_comparison_preserves_primary_fit_and_bootstrap():
    inputs, region, profile, config = _fixture()
    x = inputs.x_values[0]
    observed = inputs.corrected_y_values[0] + 3.0 + 10.0 * (x - 2240.0) / 80.0
    observed += np.random.default_rng(31).normal(0.0, 0.05, x.size)
    inputs = replace(inputs, corrected_y_values=(observed,))
    config = replace(config, fit_attempts=2, bootstrap_samples=1)
    default = run_adaptive_peak_search(inputs, region, profile, config).to_dict()
    progress = []
    compared = run_adaptive_peak_search(
        inputs, region, profile, replace(config, compare_background_modes=True),
        progress_callback=lambda current, total: progress.append((current, total)),
    ).to_dict()
    assert default["background_sensitivity"]["status"] == "not_computed"
    assert default["models"] == compared["models"]
    assert default["ranking"] == compared["ranking"]
    assert default["stability"] == compared["stability"]
    assert default["numerical_seed_sha256"] == compared["numerical_seed_sha256"]
    assert default["input_sha256"] != compared["input_sha256"]
    sidecar = compared["background_sensitivity"]
    assert sidecar["attempted_fit_count"] == 2 * len(compared["models"])
    assert next(row for row in sidecar["modes_summary"] if row["mode"] == "linear")["ranking"] == compared["ranking"]
    pv = next(row for row in sidecar["models"] if row["choice_id"] == "pseudo_voigt_1_shared")
    modes = {row["mode"]: row for row in pv["modes"]}
    assert modes["linear"]["aicc"] < modes["constant"]["aicc"]
    assert modes["linear"]["aicc"] < modes["none"]["aicc"]
    assert modes["linear"]["centers_by_record"][0]["delta_vs_linear_cm1"] == [0.0]
    assert pv["maximum_center_span_cm1"] is not None
    assert progress[-1] == (3 * len(compared["models"]) + 1,) * 2
    assert all(current < total for current, total in progress[:-1])
    np.testing.assert_array_equal(inputs.corrected_y_values[0], observed)


@pytest.mark.parametrize("count", (1, 2))
@pytest.mark.parametrize("shape_policy", ("shared", "independent"))
def test_residual_background_parameter_counts_follow_records_and_components(count, shape_policy):
    x = np.linspace(2200.0, 2280.0, 161)
    y = evaluate("pseudo_voigt", x, (100.0, 2230.0, 7.0, 0.3))
    if count == 2:
        y += evaluate("pseudo_voigt", x, (80.0, 2250.0, 7.0, 0.3))
    inputs, region, _, config = _fixture(y, rows=2)
    candidates = (replace(inputs.selected_candidates[0], center_cm1=2230.0, width_cm1=7.0),)
    if count == 2:
        candidates += (replace(candidates[0], candidate_id="two", center_cm1=2250.0),)
    rows = _native_rows(inputs, region)
    group_count = 1 if shape_policy == "shared" else 2
    for mode, q in (("none", 0), ("constant", 1), ("linear", 2)):
        fitted = _fit_choice(rows, candidates, region, config, "pseudo_voigt", count,
                             shape_policy, {}, "fixed", None, background_mode=mode)
        assert fitted["n_parameters"] == 2 * (2 * count + q) + group_count * count * 2
        assert fitted["background_mode"] == mode
        assert fitted["n_points"] == 322
        assert fitted["fit_success"]
        for row in fitted["rows"]:
            assert len(row["background_coefficients"]) == q
            np.testing.assert_array_equal(row["x_cm1"], x)
            np.testing.assert_array_equal(row["observed_y"], y)


def test_background_sidecar_failures_do_not_change_primary_ranking(monkeypatch):
    import sers_core.adaptive_peak_search as search

    original = search._fit_choice
    def fit(*args, **kwargs):
        if kwargs.get("background_mode") == "none":
            family, count, policy = args[4:7]
            return {"choice_id": f"{family}_{count}_{policy}", "family": family,
                    "component_count": count, "shape_policy": policy, "n_parameters": 0,
                    "fit_success": False, "aicc": None, "rows": []}
        return original(*args, **kwargs)

    monkeypatch.setattr(search, "_fit_choice", fit)
    inputs, region, profile, config = _fixture()
    result = run_adaptive_peak_search(inputs, region, profile,
                                      replace(config, compare_background_modes=True)).to_dict()
    assert result["best_choice_id"] == "pseudo_voigt_1_shared"
    sidecar = result["background_sensitivity"]
    assert sidecar["failed_fit_count"] == len(result["models"])
    for model in sidecar["models"]:
        failed = next(row for row in model["modes"] if row["mode"] == "none")
        assert failed["aicc"] is None
        assert failed["centers_by_record"][0]["centers_cm1"] == [None]


def test_cancellation_during_background_comparison_propagates():
    inputs, region, profile, config = _fixture()
    stop = False
    class Cancelled(Exception):
        pass
    def cancel():
        if stop:
            raise Cancelled()
    def progress(current, total):
        nonlocal stop
        stop = current > total // 3
    with pytest.raises(Cancelled):
        run_adaptive_peak_search(inputs, region, profile, replace(config, compare_background_modes=True),
                                 cancel_check=cancel, progress_callback=progress)


def test_bootstrap_refuses_to_bridge_mask_and_native_grid_gaps():
    inputs, region, profile, config = _fixture()
    mask = inputs.fit_masks[0].copy()
    mask[80] = False
    with pytest.raises(ValueError, match="contiguous"):
        run_adaptive_peak_search(replace(inputs, fit_masks=(mask,)), region, profile,
                                 replace(config, bootstrap_samples=1))


def test_two_detected_components_alone_do_not_trigger_third_component():
    x = np.linspace(2200.0, 2280.0, 161)
    y = evaluate("pseudo_voigt", x, (100.0, 2220.0, 5.0, 0.3))
    y += evaluate("pseudo_voigt", x, (80.0, 2258.0, 5.0, 0.3))
    inputs, region, profile, config = _fixture(y)
    candidates = (replace(inputs.selected_candidates[0], center_cm1=2220),
                  replace(inputs.selected_candidates[0], candidate_id="detected-two", center_cm1=2258))
    rows = _native_rows(inputs, region)
    morphology = _morphology(rows, candidates, None, profile, config)
    assert not morphology["unresolved_shoulder"]
    candidates = tuple(replace(candidate, width_cm1=5) for candidate in candidates)
    payload = run_adaptive_peak_search(replace(inputs, selected_candidates=candidates),
                                       replace(region, candidate_ids=tuple(c.candidate_id for c in candidates)),
                                       profile, config).to_dict()
    assert payload["best_choice_id"] == "pseudo_voigt_2_shared"
    assert not payload["search"]["count_expansion_triggered"]
    assert {model["component_count"] for model in payload["models"]} == {1, 2}


@pytest.mark.parametrize("width", [45.0, 60.0])
def test_smooth_broad_super_gaussian_is_not_labeled_saturated(width):
    x = np.linspace(2200.0, 2280.0, 161)
    y = evaluate("generalized_gaussian", x, (100.0, 2238.0, width, 8.0))
    inputs, region, profile, config = _fixture(y)
    morphology = _morphology(_native_rows(inputs, region), inputs.selected_candidates, None, profile, config)
    assert morphology["flat_top"]
    assert not morphology["possible_saturation"]


def test_successful_start_is_retained_over_lower_loss_unconverged_start(monkeypatch):
    from types import SimpleNamespace
    import sers_core.adaptive_peak_search as search
    calls = 0
    def solver(fun, initial, **kwargs):
        nonlocal calls
        calls += 1
        initial = initial.copy()
        initial[1] = 2238 if calls == 1 else 2245
        residual = np.full(161, 1.0 if calls == 1 else 0.1)
        jacobian = np.zeros((161, initial.size))
        jacobian[:initial.size] = np.diag([1.0] * (initial.size - 1) + [1e-8])
        return SimpleNamespace(x=initial, fun=residual, jac=jacobian, success=calls == 1, nfev=1)
    monkeypatch.setattr(search, "least_squares", solver)
    inputs, region, _, config = _fixture()
    result = _fit_choice(_native_rows(inputs, region), inputs.selected_candidates, region,
                         replace(config, fit_attempts=2), "pseudo_voigt", 1, "shared", {}, "seed", None)
    assert result["fit_success"]
    assert result["rows"][0]["centers_cm1"] == [2238]
    assert result["covariance_rank"] == result["n_parameters"]


def test_column_scaled_svd_handles_high_intensity_spectrum_without_spurious_ill_conditioning():
    x = np.linspace(2200.0, 2280.0, 161)
    y = evaluate("pseudo_voigt", x, (1.0e6, 2240.0, 8.0, 0.3))
    inputs, region, _, config = _fixture(y)
    rows = _native_rows(inputs, region)
    fitted = _fit_choice(
        rows,
        inputs.selected_candidates,
        region,
        replace(config, fit_attempts=2),
        "pseudo_voigt",
        1,
        "shared",
        {},
        "high-intensity",
        None,
    )
    assert fitted["fit_success"]
    assert "ill_conditioned_covariance" not in fitted["warning_codes"]
    assert fitted["covariance_rank"] == fitted["n_parameters"]
    assert fitted["rows"][0]["center_standard_errors_cm1"][0] is not None
    assert np.isfinite(fitted["rows"][0]["center_standard_errors_cm1"][0])


@pytest.mark.parametrize(
    ("family", "params"),
    [
        ("pseudo_voigt", np.array([120.0, 2238.5, 9.5, 0.35])),
        ("asymmetric_pseudo_voigt", np.array([120.0, 2238.5, 9.5, 0.4, 0.25])),
        ("asymmetric_pseudo_voigt", np.array([120.0, 2238.5, 9.5, 0.4, -0.3])),
        ("generalized_gaussian", np.array([120.0, 2238.5, 14.0, 3.8])),
        ("uniform_lorentzian", np.array([120.0, 2238.5, 11.0, 1.5])),
        ("uniform_lorentzian", np.array([120.0, 2238.5, 11.0, 5e-5])),
    ],
)
def test_peak_search_evaluate_and_jacobian_matches_central_finite_differences(family, params):
    from sers_core.peak_search_models import evaluate_and_jacobian

    x = np.linspace(2200.0, 2280.0, 81)
    value, analytic = evaluate_and_jacobian(family, x, params)
    np.testing.assert_allclose(value, evaluate(family, x, params), rtol=1e-12, atol=1e-12)
    fd = np.empty_like(analytic)
    for col in range(params.size):
        step = max(abs(float(params[col])) * 1e-7, 1e-7)
        plus = params.copy()
        minus = params.copy()
        plus[col] += step
        minus[col] -= step
        fd[:, col] = (evaluate(family, x, plus) - evaluate(family, x, minus)) / (2.0 * step)
    np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=5e-7)


def test_analytic_jacobian_fit_reduces_nfev_and_matches_optimum():
    x = np.linspace(2200.0, 2280.0, 161)
    y = (
        evaluate("asymmetric_pseudo_voigt", x, (110.0, 2228.0, 7.5, 0.45, 0.22))
        + evaluate("asymmetric_pseudo_voigt", x, (75.0, 2252.0, 8.5, 0.45, -0.15))
    )
    inputs, region, _, config = _fixture(y)
    rows = _native_rows(inputs, region)
    fitted = _fit_choice(
        rows,
        inputs.selected_candidates,
        region,
        replace(config, fit_attempts=1),
        "asymmetric_pseudo_voigt",
        2,
        "shared",
        {},
        "analytic-jac",
        None,
    )
    assert fitted["fit_success"]
    assert fitted["attempts"][0]["nfev"] < 80
    centers = sorted(fitted["rows"][0]["centers_cm1"])
    np.testing.assert_allclose(centers, [2228.0, 2252.0], atol=1e-3)
