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
    # These files contain every numerical result. Manifests bind changed code,
    # elapsed time and temporary command paths, so are intentionally excluded.
    numerical = [name for name in manifest["outputs_sha256"] if name.endswith((".json", ".csv"))]
    for name in numerical:
        assert study.file_sha256(output / name) == manifest["outputs_sha256"][name], name
    print(f"\nPARENT_REPRODUCTION path={output} numerical_files={len(numerical)} byte_identical=True")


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
