import numpy as np
import pybaselines
import pytest

from scripts import nir_pseudo_convergence_validation as v


def cyclic_prefix(
    period: int, amplitude: float, cap: int = 200, n: int = 5
) -> np.ndarray:
    phase = (np.arange(cap + 1) % period) / max(period - 1, 1)
    return np.tile((amplitude * phase)[:, None], (1, n))


@pytest.mark.parametrize("period", [2, 3, 7])
def test_window_sees_short_cycles(period):
    baselines = cyclic_prefix(period, 0.5)
    label = v.label_from_prefix(np.full(201, 1e-3), baselines, 1.0, 200)
    assert label["label"] == "not_window_stable"
    assert label["W"] > 0.1
    assert label["W"] <= label["D"] <= 2 * label["W"] + 1e-15


def test_period_two_alias_hidden_from_v1_but_not_window():
    baselines = cyclic_prefix(2, 0.5, cap=400)
    v1 = v.v1_compare(True, baselines[200], baselines[400], 10, 1.0)
    assert v1["v1_ratio"] == 0.0 and v1["v1_pass"] is True
    label = v.label_from_prefix(np.full(201, 1e-3), baselines[:201], 1.0, 200)
    assert label["W"] == pytest.approx(0.5)
    assert label["label"] == "not_window_stable"


def test_slow_drift_passes_window_and_fails_endpoint():
    k = np.arange(2001, dtype=float)
    baselines = np.tile((0.001 * k)[:, None], (1, 4))
    label = v.label_from_prefix(np.full(201, 1e-3), baselines[:201], 1.0, 200)
    assert label["label"] == "pseudo_converged_window"
    assert label["W"] == pytest.approx(0.064)
    descriptors = np.column_stack([0.001 * k, 0.001 * k])
    endpoint = v.late_endpoint(
        descriptors[200], np.array([1.0, 1.0]), descriptors[200:2001]
    )
    assert endpoint["status"] == "disagree" and endpoint["observed_counterexample"]


def test_boundary_equality_passes():
    baselines = np.zeros((201, 3))
    baselines[150] = 0.1
    label = v.label_from_prefix(np.full(201, 1e-3), baselines, 1.0, 200)
    assert label["W"] == 0.1 and label["label"] == "pseudo_converged_window"
    late = np.array([[0.0, 0.0], [0.1, -0.1]])
    endpoint = v.late_endpoint(np.zeros(2), np.ones(2), late)
    assert endpoint["status"] == "agree" and endpoint["r_env"] == [0.1, 0.1]


def test_nonpositive_noise_is_unevaluable_without_epsilon():
    from sers_core.preprocess import _positive_first_difference_noise

    assert _positive_first_difference_noise(np.ones(50)) is None
    label = v.label_from_prefix(np.full(201, 1e-3), np.zeros((201, 3)), None, 200)
    assert label["label"] == "unevaluable"
    assert (
        v.v1_compare(True, np.zeros(3), np.zeros(3), 10, None)["v1_reason"]
        == "unsupported_or_nonpositive_noise"
    )


def test_label_uses_prefix_only_and_survives_post_cap_failure():
    with pytest.raises(ValueError):
        v.label_from_prefix(np.full(202, 1e-3), np.zeros((202, 3)), 1.0, 200)
    label = v.label_from_prefix(
        np.full(201, 1e-3), np.zeros((201, 3)), 1.0, 200, degenerate_index=900
    )
    assert label["label"] == "pseudo_converged_window"
    late = np.zeros((1801, 2))
    late[1000, 0] = np.nan
    endpoint = v.late_endpoint(np.zeros(2), np.ones(2), late)
    assert (
        endpoint["status"] == "endpoint_unevaluable"
        and not endpoint["observed_counterexample"]
    )
    assert (
        v.label_from_prefix(
            np.full(201, 1e-3), np.zeros((201, 3)), 1.0, 200, degenerate_index=150
        )["label"]
        == "provider_degenerate"
    )


def test_observed_exceedance_counts_despite_missing_points():
    late = np.zeros((10, 2))
    late[3, 0] = np.nan
    late[5, 1] = 0.5
    endpoint = v.late_endpoint(np.zeros(2), np.ones(2), late)
    assert endpoint["status"] == "disagree" and endpoint["observed_counterexample"]


def row(label, status="agree", counter=False, cohort="c", spot="s", potential=0.0):
    return {
        "cohort": cohort,
        "spot": spot,
        "potential_V": potential,
        "label_200": label,
        "endpoint_200": {"status": status, "observed_counterexample": counter},
    }


def test_result_states_and_denominators():
    assert v.primary_result([row("weight_criterion_met")])["state"] == "NOT_TESTABLE"
    one = v.primary_result(
        [row("pseudo_converged_window"), row("not_applicable", "not_applicable")]
    )
    assert (
        one["state"] == "NO_COUNTEREXAMPLE_OBSERVED"
        and one["short_form"] == "PASS_BENCHMARK_ONLY"
    )
    assert (
        one["n_planned"] == 2
        and one["n_label_evaluable"] == 1
        and one["n_pseudo_converged"] == 1
    )
    incomplete = v.primary_result(
        [row("pseudo_converged_window", "endpoint_unevaluable")]
    )
    assert incomplete["state"] == "INCOMPLETE_EVALUATION"
    failed = v.primary_result(
        [
            row("pseudo_converged_window", "endpoint_unevaluable"),
            row("pseudo_converged_window", "disagree", True),
        ]
    )
    assert (
        failed["state"] == "COUNTEREXAMPLE_OBSERVED"
        and failed["n_counterexamples"] == 1
    )


def test_cap_reconstruction_matches_direct_arpls():
    x = np.linspace(2175.0, 2276.0, 162)
    rng = np.random.default_rng(3)
    y = (
        500
        + 0.8 * (x - 2175)
        + 300 * np.exp(-0.5 * ((x - 2225) / 4) ** 2)
        + rng.normal(0, 5, x.size)
    )
    fitter = pybaselines.Baseline(x_data=x)
    _, full = fitter.arpls(y, lam=1e5, diff_order=2, tol=0, max_iter=400)
    k_hit = v.first_hit(full["tol_history"])
    for cap in (100, 200, 400):
        km = v.cap_index(k_hit, cap)
        capped, params = fitter.arpls(y, lam=1e5, diff_order=2, tol=1e-6, max_iter=cap)
        same_run, _ = fitter.arpls(y, lam=1e5, diff_order=2, tol=0, max_iter=km)
        assert capped.tobytes() == same_run.tobytes()
        assert (
            params["tol_history"].tobytes() == full["tol_history"][: km + 1].tobytes()
        )


def test_exact_cycle_lag_and_slope_ratio():
    weights = np.tile(np.array([[0.0, 1.0], [1.0, 0.0]]), (1001, 1))[:2001]
    assert v.exact_cycle_lag(weights) == 2
    potentials = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    result = v.slope_ratio(potentials, potentials * 2.0, potentials * 2.0, np.ones(5))
    assert result["r_slope"] == 0.0 and result["se_beta_cond"] == pytest.approx(
        1 / np.sqrt(0.1)
    )
