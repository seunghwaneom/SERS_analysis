"""Bounded numerical seams for the frozen local precision study."""

import numpy as np
import pytest
import json
import subprocess
import sys

from scripts import band_v2_identifiability as study


@pytest.fixture(scope="module")
def frozen_source():
    manifest = json.loads(study.EXT_MANIFEST.read_text(encoding="utf-8"))
    command = manifest["command"]
    context = study.load_sensitivity_inputs(
        str(study.ROOT / command[command.index("--analysis-plan") + 1]),
        command[command.index("--base-dir") + 1], "nir",
        command[command.index("--region-id") + 1],
    )
    return context, study.extension.source_setup(context, "A")


@pytest.fixture(autouse=True, scope="module")
def immutable_parent_evidence():
    manifest = json.loads((study.PARENT_RESULTS / "manifest.json").read_text(encoding="utf-8"))
    paths = {str(study.PARENT_RESULTS / name): digest
             for name, digest in manifest["outputs_sha256"].items()}
    paths[manifest["parent_plan"]["path"]] = manifest["parent_plan"]["sha256"]
    paths[str(study.PROTOCOL)] = manifest["protocol_sha256"][str(study.PROTOCOL)]
    reference = json.loads((study.AUDIT_REFERENCE / "manifest.json").read_text(encoding="utf-8"))
    paths.update({str(study.AUDIT_REFERENCE / name): digest
                  for name, digest in reference["outputs_sha256"].items()})
    for directory in (study.PARENT_RESULTS, study.AUDIT_REFERENCE):
        path = str(directory / "manifest.json")
        paths[path] = study.file_sha256(path)
    paths.update(study.followup_immutable_hashes())
    paths[str(study.FOLLOWUP_PROTOCOL)] = study.file_sha256(study.FOLLOWUP_PROTOCOL)
    for path, digest in paths.items():
        assert study.file_sha256(path) == digest
    yield
    for path, digest in paths.items():
        assert study.file_sha256(path) == digest


def test_option_refuses_other_caps_before_loading_inputs(tmp_path):
    with pytest.raises(SystemExit) as error:
        study.main(["--output", str(tmp_path / "new"), "--arpls-max-iter", "30"])
    assert error.value.code == 2


def test_fixed_generator_and_parent_reproduction(frozen_source):
    context, setup = frozen_source
    parent = json.loads((study.PARENT_RESULTS / "K1-SPOTA.json").read_text(encoding="utf-8"))
    provider = study.ProjectBaselineProvider(
        maximum_spacing_ratio=context.plan.acquisition_profile.discovery.maximum_spacing_ratio)
    variant = study.AuditedProvider(provider.maximum_spacing_ratio, 500)
    # r2 noise states have normally terminated within 30; select by receipt, not timing.
    converged = next(s for s in parent["noise_states"] if s["preprocessing"]["termination"] == "converged")
    for reference in (parent["states"][0], parent["states"][1], converged):
        args = (context, setup, provider, 1, "A", reference["theta"], reference["label"], reference["seed"])
        actual = study.pipeline_state(*args)
        np.testing.assert_array_equal(actual["values"], np.asarray(reference["values"], float))
        raw30 = study.raw_record(setup, 1, "A", reference["theta"], reference["label"], reference["seed"])
        changed = study.pipeline_state(
            context, setup, variant, 1, "A", reference["theta"], reference["label"], reference["seed"])
        assert changed["raw_input_sha256"] == study.raw_identity(raw30)
        assert changed["termination_audit"]["max_iter_argument"] == 500
        assert dict(context.plan.acquisition_profile.discovery.baseline.parameters)["max_iter"] == 30
        if reference is converged:
            np.testing.assert_array_equal(actual["values"], changed["values"])
            assert changed["termination_audit"]["tol_history"] == reference["preprocessing"]["diagnostics"]["tol_history"]


def test_override_covers_every_processed_state_not_generator(frozen_source, monkeypatch):
    context, setup = frozen_source
    background = setup[2].copy()
    monkeypatch.setattr(study, "REPLICATES", 4)
    monkeypatch.setattr(study, "BOOTSTRAPS", 2)
    case = study.analyze_case(context, setup, 1, "A", 1, 500)
    assert any(s["label"].startswith("weakest/") for s in case["states"])
    assert len(case["noise_states"]) == 4
    for state in case["states"] + case["noise_states"]:
        assert state["termination_audit"]["effective_preprocessing_parameters"]["max_iter"] == 500
        assert state["termination_audit"]["parent_preprocessing_parameters"]["max_iter"] == 30
    np.testing.assert_array_equal(background, setup[2])
    assert study.array_sha256(study.extension.source_setup(context, "A")[2]) == study.array_sha256(background)
    parent = json.loads((study.PARENT_RESULTS / "K1-SPOTA.json").read_text(encoding="utf-8"))
    parent["noise_states"] = parent["noise_states"][:4]
    comparison = study.paired_comparison(parent, case, setup)
    assert all(s["status"] == "unpaired_adaptive_direction" for s in comparison["unpaired_states"])
    assert not any(s["variant_label"].startswith("weakest/") for s in comparison["paired_states"])
    assert len(comparison["paired_states"]) == 41
    common_indices = [study.DESCRIPTORS.index(tuple(d)) for d in comparison["common_descriptor_order"]]
    expected_ids = [
        i for i, (p, v) in enumerate(zip(parent["noise_states"], case["noise_states"]))
        if all(p["values"][j] is not None and np.isfinite(v["values"][j]) for j in common_indices)
    ]
    np.testing.assert_array_equal(comparison["common_complete_replicate_ids"], expected_ids)
    assert comparison["n_common_complete"] == len(expected_ids)


def test_degenerate_exit_never_converged_and_accuracy_never_passes():
    assert study.termination_class("insufficient_negative_residuals", True, [0.0], 1e-6) == "degenerate_early_exit"
    assert study.termination_class("converged", False, [0.0], 1e-6) == "provider_failed"
    state = {"preprocessing": {"termination": "converged"},
             "termination_audit": {"termination": "converged"}, "values": np.ones(2)}
    result = study.variant_status({"states": [state], "noise_states": [state], "n_complete": 1})
    assert result["legacy_pipeline_derivative_unresolved"] is False
    assert result["descriptor_derivative_accuracy_status"] == "not_assessed_by_iteration_cap_variant"


def test_different_weakest_theta_never_pairs_by_label():
    first = {"label": "weakest/0/0.5", "theta": {"delta": 0.1}, "raw_input_sha256": "a"}
    second = {**first, "theta": {"delta": 0.2}}
    assert study.state_key(first) != study.state_key(second)


def test_parent_cli_numerical_reproduction(tmp_path):
    output = tmp_path / "parent-reproduction"
    command = [sys.executable, str(study.ROOT / "scripts/band_v2_identifiability.py"),
               "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((study.PARENT_RESULTS / "manifest.json").read_text(encoding="utf-8"))
    # Every numerical output must retain the registered byte identity.
    numerical = [name for name in manifest["outputs_sha256"] if name.endswith((".json", ".csv"))]
    for name in numerical:
        assert study.file_sha256(output / name) == manifest["outputs_sha256"][name], name
    print(f"\nPARENT_REPRODUCTION path={output} numerical_files={len(numerical)} byte_identical=True")


def test_followup_full_iteration_indexing_capture_and_downstream():
    code = """
import json
import numpy as np
from scripts import band_v2_identifiability as s
c, setups, manifest = s.followup_inputs()
r = json.loads((s.AUDIT_REFERENCE / "K1-SPOTA.json").read_text())
t = s.followup_capture_state(c, setups["A"], 1, "A", r["states"][0], r)
assert t["trace_status"] == "full_requested_trace_captured", t["capture_checks"]
assert len(t["baselines"]) == 2001
assert len(t["o"]) == 2000
assert t["iteration_index"].tolist() == list(range(2001))
assert [r["status"] for r in t["capture_checks"]] == ["bit_for_bit"] * 3
assert t["d"].dtype == np.float64 and t["baselines"].dtype == np.float64
assert t["weights"].dtype == np.float64
for tau in s.FOLLOWUP_TOLERANCES:
    hit = t["weight_threshold_facts"][str(tau)]["weight_threshold_first_hit_index"]
    p = s.FollowupProvider(c.plan.acquisition_profile.discovery.maximum_spacing_ratio, tau)
    a = s.pipeline_state(c, setups["A"], p, 1, "A", {}, "base")
    assert hit is not None
    assert a["values"].tobytes() == t["d"][hit].tobytes()
    assert len(a["termination_audit"]["tol_history"]) == hit + 1
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=study.ROOT,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_followup_reexceedance_after_first_hit():
    facts = study.followup_weight_facts(np.array([2.0, 0.5, 2.0, 0.4, 0.3, 2.0]), 1.0)
    assert facts == {"weight_threshold_first_hit_index": 1,
                     "post_hit_threshold_exceedance_count": 2,
                     "post_hit_observed_count": 4,
                     "longest_below_threshold_run_after_first_hit": 2}
    assert study.followup_weight_facts(np.ones(4), 1.0)["weight_threshold_first_hit_index"] is None


@pytest.mark.parametrize("matrix", [False, True])
def test_followup_window_boundaries(matrix):
    sequence = np.zeros((51, 2, 2) if matrix else (51, 2))
    result = study.followup_windows(sequence, np.zeros(50), 1e-3)
    for window in result.values():
        assert window["start"] == 1 and window["end"] == 50
        assert window["post_window_observed_count"] == 0
        assert window["post_window_max_excursion_from_window_anchor"] == "no_post_window_observations"
    result = study.followup_windows(sequence[:50], np.zeros(49), 1e-3)
    assert all(window["status"] == "not_reached_within_horizon" for window in result.values())


@pytest.mark.parametrize("matrix", [False, True])
def test_followup_cumulative_drift_and_late_departure(matrix):
    threshold = 1e-3
    drift = (0.5 * threshold * np.arange(101))[:, None]
    if matrix:
        drift = drift[:, :, None]
    result = study.followup_windows(drift, np.full(100, 0.5 * threshold), threshold)
    assert result["first_small_increment_window"]["start"] == 1
    assert result["first_small_excursion_window"]["status"] == "not_reached_within_horizon"
    quiet = np.zeros((101, 1, 1) if matrix else (101, 1))
    quiet[70:] = 2 * threshold
    increments = np.zeros(100)
    increments[69] = 2 * threshold
    result = study.followup_windows(quiet, increments, threshold)
    for window in result.values():
        assert window["start"] == 1
        assert window["post_window_observed_count"] == 50
        assert window["post_window_increment_exceedance_count"] == 1
        assert window["post_window_max_excursion_from_window_anchor"] == 2 * threshold


def test_followup_asynchronous_combination_and_part_a_link():
    reference = {"descriptor_order": [study.DESCRIPTORS[0]], "parameter_order": ["delta"],
                 "whitening": {"L": [[1.0]]}, "scales": [1.0]}
    traces = {"delta/0.5": {"d": np.array([[1.0], [2.0], [3.0]])},
              "delta/-0.5": {"d": np.array([[1.0], [2.0], [3.0]])}}
    same = study.followup_response_from_trace(traces, reference, {label: 1 for label in traces})
    different = study.followup_response_from_trace(
        traces, reference, {"delta/0.5": 2, "delta/-0.5": 0})
    np.testing.assert_array_equal(same, [[0.0]])
    states = [{"label": "base", "values": np.array([0.0]),
               "termination_audit": {"termination": "converged"}}]
    for label, index in (("delta/0.5", 2), ("delta/-0.5", 0)):
        states.append({"label": label, "values": traces[label]["d"][index],
                       "termination_audit": {"termination": "converged"}})
    stop = study.audit_response(states, reference, 0.5)["G"]
    assert different is not None
    assert different.tobytes() == stop.tobytes()
    np.testing.assert_array_equal(different, [[2.0]])


def test_followup_scope_reference_cannot_pass_rank_change():
    global_reference = np.diag([1.0, 2.00e-8])
    tau_center = np.diag([1.0, 1.01e-8])
    other_step = np.diag([1.0, 0.99e-8])
    grid = {(tau, a): global_reference.copy() for tau in study.FOLLOWUP_TOLERANCES for a in study.STEPS}
    grid[1e-7, 0.5] = tau_center
    grid[1e-7, 0.25] = other_step
    grid[1e-7, 1.0] = tau_center
    result = study.followup_variations(grid, set())["cutoff_results"]["1e-08"]["step_at_each_tolerance/1e-07"]
    assert result["observed_rank_consistency"] == "changed"
    assert result["delta_projection_margin_diagnostic"] == "nullspace_dimension_changed"
    assert result["rank_margin_diagnostic"] == "overlaps_observed_variation_envelope"
    assert result["gap_c"] == study.audit_cutoff_geometry(tau_center, 1e-8)["gap_c"]
    assert result["eta"] == study.spectral_norm(other_step - tau_center)
    assert result["weyl_margin_ratio_c"] >= 1.0


def test_followup_lists_stay_separate():
    assert study.FOLLOWUP_TOLERANCES == (1e-6, 1e-7, 1e-8)
    assert study.RANK_CUTOFFS == (1e-6, 1e-8, 1e-10)
    study.FollowupProvider(1.01, 1e-7)
    with pytest.raises(ValueError):
        study.AccuracyAuditProvider(1.01, 1e-7)
    with pytest.raises(ValueError):
        study.FollowupProvider(1.01, 1e-10)


def test_followup_incomplete_traces_are_not_filled():
    reference = {"descriptor_order": [study.DESCRIPTORS[0]], "parameter_order": ["delta"],
                 "whitening": {"L": [[1.0]]}}
    short = np.array([[0.0], [1.0]])
    traces = {"delta/0.5": {"d": short.copy()}, "delta/-0.5": {"d": np.ones((3, 1))}}
    assert study.followup_response_from_trace(traces, reference, {label: 2 for label in traces}) is None
    traces["delta/0.5"]["d"][1, 0] = np.nan
    assert study.followup_response_from_trace(traces, reference, {label: 1 for label in traces}) is None
    assert len(traces["delta/0.5"]["d"]) == 2
    np.testing.assert_array_equal(traces["delta/0.5"]["d"][0], short[0])
    late = study.followup_late_window(np.zeros((501, 1, 1)))
    assert late["max_distance_from_final_iterate"] is None
    for result in late["cutoff_results"].values():
        assert result["observed_rank_consistency_over_late_window"] == "unavailable"
        assert result["margins"]["reason"] == "scope_reference_unavailable"
    sequence = np.full((51, 1, 1), np.nan)
    result = study.followup_windows(sequence, np.full(50, np.nan), 1e-3)
    assert all(window["status"] == "not_reached_within_horizon" for window in result.values())


def test_followup_trace_adapter_restores_installed_functions_on_error(frozen_source, monkeypatch):
    import pybaselines
    from pybaselines import _weighting
    context, setup = frozen_source
    original_weight = _weighting._arpls

    def failed(*args, **kwargs):
        raise RuntimeError("test capture failure")

    monkeypatch.setattr(pybaselines.Baseline, "arpls", failed)
    provider = study.FollowupTraceProvider(1.01)
    with pytest.raises(RuntimeError, match="test capture failure"):
        study.pipeline_state(context, setup, provider, 1, "A", {}, "base")
    assert pybaselines.Baseline.arpls is failed
    assert _weighting._arpls is original_weight


@pytest.mark.parametrize("extra", [
    ["--accuracy-audit"], ["--arpls-max-iter", "500"], ["--tol", "1e-9"],
    ["--max-iter", "100"], ["--steps", "0.125"],
])
def test_followup_refuses_unregistered_options(tmp_path, monkeypatch, extra):
    def forbidden(*args):
        pytest.fail("Invalid flags must be refused before reading inputs.")

    monkeypatch.setattr(study, "followup_inputs", forbidden)
    with pytest.raises(SystemExit) as error:
        study.main(["--followup-1", "--output", str(tmp_path / "new"), *extra])
    assert error.value.code == 2


def test_followup_lossless_float64_storage(tmp_path):
    values = np.array([0.0, np.nextafter(1.0, np.inf), 1e-300, 1e300], dtype=np.float64)
    path = tmp_path / "trace.npz"
    np.savez_compressed(path, d=values)
    with np.load(path, allow_pickle=False) as trace:
        assert trace["d"].dtype == np.float64
        assert trace["d"].tobytes() == values.tobytes()


@pytest.mark.parametrize("failure", ["refusal", "early_exit", "replay_mismatch", "input_mismatch"])
def test_followup_part_a_incomplete_and_replay_stop(frozen_source, monkeypatch, failure):
    context, setup = frozen_source
    reference = _audit_mock_reference(monkeypatch)
    original = study.pipeline_state
    frozen_states = reference["states"]
    frozen = {str(a): study.audit_response(frozen_states, reference, a) for a in study.STEPS}
    audit = {"levels": {str(tau): {"states": frozen_states, "matrices": frozen}
                        for tau in (1e-6, 1e-8)}}
    calls = []

    def state(*args):
        provider, label = args[2], args[6]
        calls.append(provider.tol)
        result = original(*args)
        result["termination_audit"]["tol_history"] = [provider.tol / 2]
        if failure == "refusal" and provider.tol == 1e-7 and label == "delta/0.25":
            result["values"][0] = np.nan
        if failure == "early_exit" and provider.tol == 1e-7:
            result["termination_audit"]["termination"] = "degenerate_early_exit"
        if failure == "replay_mismatch" and label == "delta/0.5":
            result["values"][0] += 1
        if failure == "input_mismatch" and label == "base":
            result["raw_input_sha256"] = "changed"
        return result

    monkeypatch.setattr(study, "pipeline_state", state)
    case = study.followup_part_a(context, setup, 1, "A", reference, audit)
    expected = {"refusal": "incomplete_descriptor_refusal", "early_exit": "incomplete_nonconvergence",
                "replay_mismatch": "reference_replay_mismatch", "input_mismatch": "input_mismatch"}[failure]
    assert case["completeness"] == expected
    if failure in ("replay_mismatch", "input_mismatch"):
        assert set(calls) == {1e-6}
    else:
        assert len(case["levels"]["1e-07"]["states"]) == 37
    if failure == "refusal":
        matrix = case["levels"]["1e-07"]["matrices"]["0.25"]
        assert matrix["G"] is None
        assert case["cutoff_results"]["1e-08"]["joint_registered_grid"]["observed_rank_consistency"] == "unavailable"
    if failure == "early_exit":
        assert not case["cutoff_results"]["1e-08"]["step_at_each_tolerance/1e-07"]["margins_finalized"]


def test_followup_late_window_statistics_use_final_reference():
    matrices = np.repeat(np.diag([1.0, 2e-8])[None, :, :], 2001, axis=0)
    matrices[1000:1500, 1, 1] = 0.5e-8
    result = study.followup_late_window(matrices)
    cutoff = result["cutoff_results"]["1e-08"]
    assert cutoff["rank_count_by_value"] == {2: 1301, 1: 500}
    assert cutoff["rank_iteration_fraction"]["1"] == 500 / 1801
    assert cutoff["first_rank_change_index"] == 1000
    assert cutoff["rank_transition_count"] == 2
    assert cutoff["observed_rank_consistency_over_late_window"] == "changed"
    assert cutoff["observed_delta_label_consistency_over_late_window"] == "unchanged"
    assert result["max_distance_from_final_iterate"] == study.spectral_norm(matrices[1000] - matrices[2000])
    assert cutoff["margins"]["weyl_margin_ratio_c"] >= 1


def test_equal_response_has_no_finite_individual_sd():
    result = study.precision(np.asarray([[1.0, 1.0]]), np.ones(2))
    assert result["local_numerical_rank"] == 1
    for row in result["parameters"]:
        assert row["estimability"] == "not_estimable_at_registered_tolerance"
        assert row["sd_conditional"] is None
        assert row["sd_nuisance_free"] is None
        assert row["reason"] == "unbounded_in_linear_surrogate"


def test_zero_nuisance_keeps_first_parameter_estimable():
    result = study.precision(np.asarray([[1.0, 0.0]]), np.ones(2))
    delta, nuisance = result["parameters"]
    assert result["local_numerical_rank"] == 1
    assert delta["estimability"] == "estimable_at_registered_tolerance"
    assert delta["sd_conditional"] == pytest.approx(1.0)
    assert delta["sd_nuisance_free"] == pytest.approx(1.0)
    assert delta["VIF"] == pytest.approx(1.0)
    assert nuisance["sd_nuisance_free"] is None


def test_area_unit_rescale_is_invariant():
    response = np.asarray([[2.0, 0.3], [0.4, 1.5], [1.0, 0.7]])
    covariance = np.asarray([[4.0, 0.4, 0.1], [0.4, 2.0, 0.3], [0.1, 0.3, 1.0]])
    units = np.diag([1e6, 1.0, 1.0])
    l, _ = study.whitening(covariance, response)
    rescaled_l, _ = study.whitening(units @ covariance @ units, units @ response)
    before = study.precision(l @ response, np.ones(2))
    after = study.precision(rescaled_l @ units @ response, np.ones(2))
    np.testing.assert_allclose(before["singular_values"], after["singular_values"], rtol=1e-12)
    assert before["local_numerical_ranks"] == after["local_numerical_ranks"]
    for old, new in zip(before["parameters"], after["parameters"]):
        assert old["sd_nuisance_free"] == pytest.approx(new["sd_nuisance_free"], rel=1e-12)
        assert old["VIF"] == pytest.approx(new["VIF"], rel=1e-12)


def test_quadratic_agrees_centrally_but_finite_change_is_flagged():
    q = {a: np.asarray([a + a * a]) for a in (0.25, -0.25, 0.5, -0.5, 1.0, -1.0)}
    result = study.finite_changes(q)
    assert result["E_step"] == pytest.approx(0.0)
    assert not result["step_dependence_flag"]
    assert result["nonlinear_flag"]
    assert result["predictions"][-1]["E_pred"] == pytest.approx(1.0)
    assert result["predictions"][-1]["T_pred"] == pytest.approx(0.2)


def test_zero_response_and_fewer_rows_than_columns_keep_full_null_space():
    result = study.precision(np.zeros((1, 3)), np.ones(3))
    assert result["local_numerical_rank"] == 0
    assert len(result["weak_at_registered_scales"]) == 3
    assert all(row["sd_nuisance_free"] is None for row in result["parameters"])
    empty = study.precision(np.zeros((0, 2)), np.ones(2))
    assert empty["local_numerical_rank"] == 0
    assert len(empty["weak_at_registered_scales"]) == 2


def test_discarded_covariance_signal_is_reported_not_hidden():
    covariance = np.ones((2, 2))
    response = np.asarray([[1.0], [-1.0]])
    l, info = study.whitening(covariance, response)
    assert l.shape == (1, 2)
    assert info["discarded_covariance_dimension"] == 1
    assert info["signal_in_discarded_covariance_subspace"]
    assert info["near_correlated_descriptor_pairs"][0]["flag"] == "near_correlated_descriptor_pair"


def test_generator_holds_actual_fwhm_when_asymmetry_changes(monkeypatch):
    captured = []

    def capture(x, parameters, *, family, component_count):
        captured.append(parameters)
        assert family == "asymmetric_pseudo_voigt"
        assert len(parameters) == component_count * 5
        return np.zeros_like(x)

    monkeypatch.setattr(study, "composite_pseudo_voigt", capture)
    for model in (1, 2):
        for asym in (-0.1, 0.0, 0.1):
            study.synthetic_signal(np.asarray([2225.5]), model, {"asym": asym, "width": 0.05})
            parameters = captured[-1]
            for offset in range(0, len(parameters), 5):
                _, _, sigma, eta, a = parameters[offset:offset + 5]
                assert study._component_fwhm_cm1(sigma, eta, a) == pytest.approx(15.75)


def test_real_generator_height_and_spacing():
    x = np.asarray([2225.5])
    assert study.synthetic_signal(x, 1, {})[0] == pytest.approx(1000.0)
    signal = study.synthetic_signal(np.asarray([2222.5, 2228.5]), 2, {})
    assert signal[0] == pytest.approx(signal[1])
    assert 500.0 < signal[0] < 1000.0


def test_existing_output_refused_before_loading_inputs(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Existing output must be refused before loading spectra")

    monkeypatch.setattr(study, "load_sensitivity_inputs", forbidden)
    with pytest.raises(SystemExit) as error:
        study.main(["--output", str(tmp_path)])
    assert error.value.code == 2


@pytest.mark.parametrize(("full", "reduced", "expected"), [
    (2.0, 1.0, "finite -> smaller finite"),
    (1.0, 1.0, "finite -> smaller finite"),
    (None, 1.0, "estimability_restored_when_fixed"),
    (None, None, "still_nonestimable"),
    (1.0, 2.0, "finite -> larger finite (numerical cutoff artifact)"),
    (1.0, None, "estimable -> nonestimable when fixed (numerical cutoff artifact)"),
])
def test_leave_one_out_state_follows_the_actual_values(full, reduced, expected):
    assert study.leave_one_out_state(full, reduced) == expected


def _truncated_direction_matrix():
    """Columns delta, big, a, b. a and b differ by a 4e-9 tail along delta's direction.

    With `big` present the 1e-8 projector cutoff drops that tail from the nuisance basis;
    fixing `big` lowers the largest singular value, so the tail is kept and projected out.
    """
    return np.asarray([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.2, 0.2],
        [0.6, 0.0, 0.0, 4e-9],
        [0.8, 0.0, 0.0, 0.0],
    ])


def _near_null_matrix():
    """Columns delta, n1, n2 with singular values 1, 1.2e-8, 2e-9 (cutoff 1e-8).

    The null vector involves only the nuisances, so delta is estimable. Removing either
    nuisance leaves s_min/s_max just under the cutoff with delta inside the null space.
    """
    c, s, h = np.cos(0.3), np.sin(0.3), np.sqrt(0.5)
    directions = np.asarray([[c, s * h, s * h], [-s, c * h, c * h], [0.0, h, -h]])
    return np.asarray([1.0, 1.2e-8, 2e-9])[:, None] * directions


def test_larger_reduced_sd_is_not_labelled_smaller():
    matrix = _truncated_direction_matrix()
    scales = np.ones(4)
    full = study.precision(matrix, scales)["parameters"][0]
    assert full["estimability"] == "estimable_at_registered_tolerance"
    assert full["sd_nuisance_free"] == pytest.approx(1.0)
    rows = study.leave_one_nuisance_out(
        matrix, scales, ("delta", "big", "a", "b"), full["sd_nuisance_free"], None,
    )
    big = {row["nuisance_fixed"]: row for row in rows}["big"]
    assert big["sd_delta_nuisance_free"] == pytest.approx(1.25)
    assert big["sd_delta_nuisance_free"] > big["sd_delta_nuisance_free_full"]
    assert big["state"] == "finite -> larger finite (numerical cutoff artifact)"
    assert big["reduced_s_min_over_s_max"] < 1e-8


def test_estimable_delta_lost_when_fixed_is_not_labelled_still_nonestimable():
    matrix = _near_null_matrix()
    scales = np.ones(3)
    full = study.precision(matrix, scales)
    assert full["parameters"][0]["estimability"] == "estimable_at_registered_tolerance"
    full_sd = full["parameters"][0]["sd_nuisance_free"]
    assert full_sd is not None
    rows = study.leave_one_nuisance_out(matrix, scales, ("delta", "n1", "n2"), full_sd, None)
    assert [row["nuisance_fixed"] for row in rows] == ["n1", "n2"]
    for row in rows:
        assert row["sd_delta_nuisance_free"] is None
        assert row["sd_delta_nuisance_free_full"] == full_sd
        assert row["reduced_s_min_over_s_max"] < 1e-8
        assert row["state"] == "estimable -> nonestimable when fixed (numerical cutoff artifact)"


def test_leave_one_out_keeps_withheld_sds_hidden_and_zero_response_has_no_ratio():
    rows = study.leave_one_nuisance_out(
        _truncated_direction_matrix(), np.ones(4), ("delta", "big", "a", "b"), 1.0, "withheld",
    )
    assert all(row["sd_delta_nuisance_free"] is None for row in rows)
    assert all(row["sd_delta_nuisance_free_full"] is None for row in rows)
    assert all(row["precision_withheld_reason"] == "withheld" for row in rows)
    zero = study.leave_one_nuisance_out(np.zeros((1, 3)), np.ones(3), ("delta", "a", "b"), None, None)
    assert [row["state"] for row in zero] == ["still_nonestimable"] * 2
    assert all(row["reduced_s_min_over_s_max"] is None for row in zero)


def test_audit_relative_cutoff_shift_uses_corrected_weyl_factor():
    first = np.diag([1.0, 0.6])
    second = np.diag([1.08, 0.52])
    eta = study.spectral_norm(second - first)
    result = study.audit_scope_margins(first, [first, second], 0.5, eta)
    assert eta / result["gap_c"] < 1
    assert result["weyl_margin_ratio_c"] >= 1
    assert result["observed_rank_consistency"] == "changed"
    assert result["delta_projection_margin_diagnostic"] == "nullspace_dimension_changed"


@pytest.mark.parametrize("reference, member", [
    (np.diag([1.0, 0.6]), np.diag([0.0, 1.0])),
    (np.diag([0.0, 1.0]), np.diag([1.0, 0.6])),
])
def test_audit_scope_ranks_equal_but_differ_from_reference_keep_literal_delta_margin(reference, member):
    # Reference is not a scope member (step_at_each_tolerance at tau != 1e-6).
    result = study.audit_scope_margins(reference, [member, member.copy(), member.copy()], 0.5, 0.1)
    assert len(set(result["observed_ranks"])) == 1
    assert result["observed_ranks"][0] != study.audit_cutoff_geometry(reference, 0.5)["rank_c"]
    assert result["observed_rank_consistency"] == "unchanged"
    assert result["reference_rank_differs_from_scope"] is True
    assert result["delta_projection_margin_diagnostic"] == "overlaps_observed_projection_variation"
    assert result["m_delta_c"] == pytest.approx(abs(result["p_c_reference"] - 1e-8))
    assert result["Delta_p_obs"] == pytest.approx(1)
    assert result["Delta_P_obs"] == pytest.approx(1)
    assert result["xi_delta_obs"] == pytest.approx(1)


def test_audit_rank_change_inside_scope_is_nullspace_dimension_changed_without_reference_member():
    reference = np.diag([1.0, 0.6, 0.6])
    scope: list[np.ndarray | None] = [np.diag([1.0, 0.4, 0.6]), np.diag([1.0, 0.4, 0.4])]
    result = study.audit_scope_margins(reference, scope, 0.5, 0.3)
    assert result["observed_ranks"] == [2, 1]
    assert result["observed_rank_consistency"] == "changed"
    assert result["delta_projection_margin_diagnostic"] == "nullspace_dimension_changed"
    assert result["reference_rank_differs_from_scope"] is None
    assert all(result[key] is None for key in ("m_delta_c", "Delta_p_obs", "Delta_P_obs", "xi_delta_obs"))
    assert result["p_c"] and result["p_c_reference"] is not None


def test_audit_common_scope_rank_equal_to_reference_is_not_flagged_as_different():
    first, second = np.diag([1.0, 0.6]), np.diag([1.0, 0.7])
    result = study.audit_scope_margins(first, [first, second], 0.5, study.spectral_norm(second - first))
    assert result["observed_ranks"] == [2, 2]
    assert result["reference_rank_differs_from_scope"] is False
    assert result["delta_projection_margin_diagnostic"] != "nullspace_dimension_changed"
    unavailable = study.audit_scope_margins(first, [np.eye(3)], 0.5, 0.0)
    assert unavailable["reference_rank_differs_from_scope"] is None


def test_audit_middle_tolerance_reversal_detected_even_with_equal_endpoints():
    first = np.diag([1.0, 0.6])
    middle = np.diag([1.0, 0.4])
    result = study.audit_scope_margins(first, [first, middle, first], 0.5, 0.2)
    assert result["observed_ranks"] == [2, 1, 2]
    assert result["observed_rank_consistency"] == "changed"


def test_audit_conservative_margin_does_not_claim_rank_changed():
    first, second = np.diag([1.0, 0.6]), np.diag([1.2, 0.8])
    result = study.audit_scope_margins(first, [first, second], 0.5, study.spectral_norm(second - first))
    assert result["weyl_margin_ratio_c"] >= 1
    assert result["rank_margin_diagnostic"] == "overlaps_observed_variation_envelope"
    assert result["observed_rank_consistency"] == "unchanged"


def test_audit_same_singular_values_and_rank_can_flip_delta_label():
    first = np.diag([1.0, 0.0])
    second = first @ np.asarray([[0.0, 1.0], [1.0, 0.0]])
    before, after = (study.audit_cutoff_geometry(g, 1e-8) for g in (first, second))
    np.testing.assert_array_equal(before["singular_values"], after["singular_values"])
    assert before["rank_c"] == after["rank_c"] == 1
    assert before["delta_label"] == "estimable"
    assert after["delta_label"] == "not_estimable"
    result = study.audit_scope_margins(first, [first, second], 1e-8, study.spectral_norm(second - first))
    assert result["observed_rank_consistency"] == "unchanged"
    assert result["observed_delta_label_consistency"] == "changed"
    assert result["delta_projection_margin_diagnostic"] == "overlaps_observed_projection_variation"
    assert result["Delta_P_obs"] == pytest.approx(1)
    assert result["xi_delta_obs"] == pytest.approx(1)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_audit_null_basis_rotation_and_sign_leave_projector_invariant(monkeypatch, sign):
    matrix = np.asarray([[1.0, 0.0, 0.0]])
    original_svd = np.linalg.svd
    before = study.audit_cutoff_geometry(matrix, 1e-8)

    def rotated_svd(g, *, full_matrices):
        u, s, vh = original_svd(g, full_matrices=full_matrices)
        rotation = sign * np.asarray([[0.6, -0.8], [0.8, 0.6]])
        vh[1:] = rotation @ vh[1:]
        return u, s, vh

    monkeypatch.setattr(study.np.linalg, "svd", rotated_svd)
    after = study.audit_cutoff_geometry(matrix, 1e-8)
    np.testing.assert_allclose(before["P_c"], after["P_c"], atol=1e-15)
    assert before["p_c"] == after["p_c"]
    assert before["delta_label"] == after["delta_label"]


def test_audit_column_change_below_rule_can_flip_near_cutoff_rank():
    first = np.diag([1.0, 1.001e-8])
    second = np.diag([1.0, 0.999e-8])
    grid = {(tau, a): first.copy() for tau in study.AUDIT_TOLERANCES for a in study.STEPS}
    grid[1e-8, 0.5] = second
    result = study.audit_variations(first, grid, set())
    assert not any(row["tolerance_sensitive_column"] for row in result["column_diagnostics"])
    assert result["cutoff_results"]["1e-08"]["tolerance_at_primary_step"]["observed_rank_consistency"] == "changed"


def test_audit_step_only_change_is_reflected_in_joint_grid():
    first = np.diag([1.0, 0.6])
    grid = {(tau, a): first.copy() for tau in study.AUDIT_TOLERANCES for a in study.STEPS}
    grid[1e-10, 1.0] = np.diag([1.0, 0.4])
    result = study.audit_variations(first, grid, set())
    assert result["eta_tol"] == 0
    assert result["eta_grid"] == pytest.approx(0.2)
    assert result["registered_grid_variation"] == result["eta_grid"]
    assert result["step_variation"]["1e-10"]["1.0"] == pytest.approx(0.2)
    assert result["interaction_norms"]["1e-10/1.0"] == pytest.approx(0.2)
    assert result["cutoff_results"]["1e-08"]["tolerance_at_primary_step"]["eta"] == 0
    assert result["cutoff_results"]["1e-08"]["joint_registered_grid"]["eta"] == pytest.approx(0.2)


@pytest.mark.parametrize(("matrix", "cutoff", "rank", "label"), [
    (np.diag([1.0, 0.5]), 0.5, 1, "estimable"),
    (np.zeros((1, 3)), 1e-8, 0, "not_estimable"),
    (np.eye(3), 1e-8, 3, "estimable"),
    (np.asarray([[1.0, 0.0, 0.0]]), 1e-8, 1, "estimable"),
    (np.zeros((0, 2)), 1e-8, 0, "not_estimable"),
])
def test_audit_geometry_edges_preserve_full_right_null_space(matrix, cutoff, rank, label):
    result = study.audit_cutoff_geometry(matrix, cutoff)
    assert result["rank_c"] == rank
    assert result["delta_label"] == label
    assert result["V0_c"].shape == (matrix.shape[1], matrix.shape[1] - rank)
    assert result["svd_reconstruction_residual"] < 1e-14
    assert result["U_orthogonality_error"] < 1e-14
    assert result["V_orthogonality_error"] < 1e-14
    assert result["delta_null_projection_threshold"] == 1e-8
    if rank == matrix.shape[1]:
        np.testing.assert_array_equal(result["P_c"], np.zeros((rank, rank)))


def test_audit_gap_zero_and_zero_scale_are_never_passed():
    boundary = np.diag([1.0, 0.5])
    result = study.audit_scope_margins(boundary, [boundary], 0.5, 0.0)
    assert result["rank_margin_diagnostic"] == "on_rank_cutoff"
    assert result["weyl_margin_ratio_c"] is None
    zero = np.zeros((1, 3))
    result = study.audit_scope_margins(zero, [zero], 1e-8, 0.0)
    assert result["rank_margin_diagnostic"] == "zero_reference_scale"
    assert result["weyl_margin_ratio_c"] is None


@pytest.mark.parametrize("other", [np.asarray([[np.nan, 0.0]]), np.eye(3), None])
def test_audit_nonfinite_unavailable_and_shape_mismatch_are_not_evaluable(other):
    result = study.audit_scope_margins(np.eye(2), [other], 1e-8, 0.0)
    assert result["observed_rank_consistency"] == "unavailable"
    assert result["rank_margin_diagnostic"] == "not_evaluable"
    assert result["reason"] == "matrix_not_comparable"
    if other is not None and np.any(~np.isfinite(other)):
        assert study.audit_cutoff_geometry(other, 1e-8)["status"] == "matrix_not_comparable"


def test_audit_projection_threshold_is_separate_from_svd_cutoff():
    angle = 2e-8
    matrix = np.asarray([[np.cos(angle), np.sin(angle)]])
    for cutoff in study.AUDIT_TOLERANCES:
        result = study.audit_cutoff_geometry(matrix, cutoff)
        assert result["svd_relative_cutoff"] == cutoff
        assert result["delta_null_projection_threshold"] == 1e-8
        assert result["delta_label"] == "not_estimable"


def test_audit_exact_projection_boundary_never_passes(monkeypatch):
    original = study.audit_cutoff_geometry

    def boundary(g, c):
        result = original(g, c)
        result["p_c"] = 1e-8
        return result

    monkeypatch.setattr(study, "audit_cutoff_geometry", boundary)
    result = study.audit_scope_margins(np.eye(2), [np.eye(2)], 1e-8, 0)
    assert result["delta_projection_margin_diagnostic"] == "on_estimability_threshold"


def test_audit_nonconverged_matrix_margins_not_finalized():
    result = study.audit_scope_margins(np.eye(2), [np.eye(2)], 1e-8, 0, finalized=False)
    assert result["observed_rank_consistency"] == "unchanged"
    assert result["reason"] == "provider_nonconverged_provisional"
    assert result["rank_margin_diagnostic"] == "not_evaluable"
    assert not result["margins_finalized"]


@pytest.mark.parametrize("cutoff", [1e-6, 1e-8, 1e-10, 0.5])
def test_audit_weyl_sufficient_condition_and_actual_rank_change_are_consistent(cutoff):
    rng = np.random.default_rng(20261014)
    observed_sufficient = observed_change = 0
    for ratio in (0.8, 0.99, 1.01, 1.2):
        first = np.diag([1.0, ratio * cutoff])
        for amplitude in (0.0001, 0.1, 0.4):
            noise = rng.normal(size=(2, 2))
            noise *= amplitude * cutoff / study.spectral_norm(noise)
            second = first + noise
            result = study.audit_scope_margins(first, [first, second], cutoff, study.spectral_norm(noise))
            sufficient = result["weyl_margin_ratio_c"] < 1
            if sufficient:
                observed_sufficient += 1
                assert result["observed_rank_consistency"] == "unchanged"
            if result["observed_rank_consistency"] == "changed":
                observed_change += 1
                assert not sufficient
    assert observed_sufficient > 0
    assert observed_change > 0


def _audit_mock_reference(monkeypatch, refusal=False, nonconverged=False):
    names = study.parameter_names(1)

    def state(context, setup, provider, model, spot, theta, label, seed=None):
        values = np.arange(1.0, len(study.DESCRIPTORS) + 1) * (1 + sum(theta.values()))
        if refusal and provider.tol == 1e-8 and label == "delta/0.25":
            values[0] = np.nan
        termination = "iteration_limit" if nonconverged and provider.tol == 1e-10 else "converged"
        grid_hash, mask_hash = "grid", "mask"
        if context is not None and setup is not None:
            grid_hash = study.array_sha256(setup[1])
            mask_hash = study.array_sha256(context.inputs.fit_masks[
                context.inputs.record_ids.index(setup[0].filepath)])
        return {"label": label, "theta": theta, "seed": seed, "values": values,
                "selections": [None] * len(values), "maxima": [None] * len(values),
                "reasons": [None] * len(values), "raw_input_sha256": label,
                "native_grid_sha256": grid_hash, "native_mask_sha256": mask_hash,
                "termination_audit": {"termination": termination}}

    monkeypatch.setattr(study, "pipeline_state", state)
    provider = study.AccuracyAuditProvider(1.01, 1e-6)
    states = [state(None, None, provider, 1, "A", {}, "base")]
    for name in names:
        for a in study.STEPS:
            for signed in (a, -a):
                states.append(state(None, None, provider, 1, "A",
                                    {name: signed * study.SCALES[name]}, f"{name}/{signed}"))
    reference = {"descriptor_order": study.DESCRIPTORS[:2], "parameter_order": names,
                 "scales": [study.SCALES[name] for name in names],
                 "whitening": {"L": np.eye(2)}, "states": states}
    response = study.audit_response(states, reference, 0.5)
    reference.update(A=response["G"], R_det=response["R_det"], R_det_S_theta=response["R_det_S_theta"])
    return reference


@pytest.mark.parametrize(("refusal", "nonconverged", "status"), [
    (True, False, "incomplete_descriptor_refusal"),
    (False, True, "incomplete_nonconvergence"),
    (False, False, "complete"),
])
def test_audit_case_refusal_never_drops_rows_and_nonconvergence_is_provisional(
    frozen_source, monkeypatch, refusal, nonconverged, status,
):
    context, setup = frozen_source
    reference = _audit_mock_reference(monkeypatch, refusal, nonconverged)
    case = study.accuracy_audit_case(context, setup, 1, "A", reference)
    assert case["audit_completeness"] == status
    assert case["descriptor_order"] == reference["descriptor_order"]
    assert not case["whitening_reestimated"]
    assert case["descriptor_derivative_accuracy_status"] == "not_certified_by_finite_grid_audit"
    assert sum(len(level["states"]) for level in case["levels"].values()) == 111
    if refusal:
        refused = case["levels"]["1e-08"]["matrices"]["0.25"]
        assert refused["status"] == "unavailable"
        assert refused["G"] is None
        assert case["eta_grid"] is None
        assert case["cutoff_results"]["1e-08"]["joint_registered_grid"]["observed_rank_consistency"] == "unavailable"
    if nonconverged:
        assert case["levels"]["1e-10"]["matrices"]["0.5"]["status"] == "provider_nonconverged_provisional"
        assert not case["cutoff_results"]["1e-08"]["joint_registered_grid"]["margins_finalized"]


def test_audit_replay_is_bit_exact_and_stops_before_stricter_levels(frozen_source, monkeypatch):
    context, setup = frozen_source
    reference = _audit_mock_reference(monkeypatch)
    reference["A"] = reference["A"].copy()
    reference["A"][0, 0] = np.nextafter(reference["A"][0, 0], np.inf)
    case = study.accuracy_audit_case(context, setup, 1, "A", reference)
    assert case["audit_completeness"] == "reference_replay_mismatch"
    assert case["reference_replay"]["stage"] == "G"
    assert list(case["levels"]) == ["1e-06"]


def test_audit_replay_raw_mismatch_is_input_mismatch(frozen_source, monkeypatch):
    context, setup = frozen_source
    reference = _audit_mock_reference(monkeypatch)
    reference["states"][0]["raw_input_sha256"] = "wrong"
    case = study.accuracy_audit_case(context, setup, 1, "A", reference)
    assert case["audit_completeness"] == "input_mismatch"
    assert "1e-08" not in case["levels"]


@pytest.mark.parametrize("args", [
    ["--arpls-max-iter", "500"], ["--tol", "1e-12"], ["--max-iter", "3000"],
    ["--steps", "0.125"],
])
def test_audit_only_registered_ladder_accepted_before_input_loading(tmp_path, monkeypatch, args):
    def forbidden(*args):
        pytest.fail("Unsupported audit settings must be refused before input loading")

    monkeypatch.setattr(study, "load_sensitivity_inputs", forbidden)
    with pytest.raises(SystemExit) as error:
        study.main(["--output", str(tmp_path / "new"), "--accuracy-audit", *args])
    assert error.value.code == 2
    with pytest.raises(ValueError):
        study.AccuracyAuditProvider(1.01, 1e-12)


def test_audit_real_reference_replay_and_fixed_provider_ladder():
    # Exercise the same fresh-process surface as the audit CLI and parent replay.
    # Bit identity must not depend on numerical-library state left by other tests.
    code = """
import json
from scripts import band_v2_identifiability as study
manifest = json.loads((study.AUDIT_REFERENCE / "manifest.json").read_text(encoding="utf-8"))
parent = manifest["parent_plan"]
context = study.load_sensitivity_inputs(parent["path"], parent["base_dir"], "nir", parent["region_id"])
setup = study.extension.source_setup(context, "A")
reference = json.loads((study.AUDIT_REFERENCE / "K1-SPOTA.json").read_text(encoding="utf-8"))
frozen = [s for s in reference["states"] if not s["label"].startswith("weakest/")]
provider = study.AccuracyAuditProvider(context.plan.acquisition_profile.discovery.maximum_spacing_ratio, 1e-6)
states = [study.pipeline_state(context, setup, provider, 1, "A", s["theta"], s["label"]) for s in frozen]
response = study.audit_response(states, reference, 0.5)
replay = study.audit_reference_replay(states, reference, response)
assert replay["status"] == "bit_for_bit", replay
for state in states:
    receipt = state["termination_audit"]
    assert receipt["effective_preprocessing_parameters"]["max_iter"] == 2000
    assert receipt["effective_preprocessing_parameters"]["tol"] == 1e-6
    assert receipt["negative_residual_sd_ddof"] == 0
    assert receipt["auxiliary_provider_grid_rerun"]["separate_from_descriptor_producing_run"]
for tol in study.AUDIT_TOLERANCES[1:]:
    changed = study.pipeline_state(context, setup,
        study.AccuracyAuditProvider(provider.maximum_spacing_ratio, tol), 1, "A", {}, "base")
    assert changed["raw_input_sha256"] == states[0]["raw_input_sha256"]
    assert changed["native_grid_sha256"] == states[0]["native_grid_sha256"]
    assert changed["native_mask_sha256"] == states[0]["native_mask_sha256"]
assert dict(context.plan.acquisition_profile.discovery.baseline.parameters)["max_iter"] == 30
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=study.ROOT,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
