from copy import deepcopy
from types import SimpleNamespace
from concurrent.futures import CancelledError

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from sers_core.potential_response_observables import (
    finite_window_observable,
    register_shift,
    summarize_spot_observations,
)
from sers_core.potential_response_uncertainty import (
    moving_block_bootstrap,
    moving_block_indices,
    profile_fixed_interest,
)


def test_fixed_window_reaches_declared_endpoints_without_extrapolation():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    result = finite_window_observable(x, x + 1, (0.2, 2.8))
    assert result["integral"] == pytest.approx(6.5, abs=1e-10)
    assert 0.2 < result["centroid_cm1"] < 2.8
    assert finite_window_observable(x, x + 1, (-0.1, 2.8))["status"] == "unavailable"
    assert (
        finite_window_observable([0, 1, 1, 2], [1, 2, 3, 4], (0, 2))["status"]
        == "unavailable"
    )


@pytest.mark.parametrize("shift", [-4.25, 4.25])
def test_registration_sign_and_affine_nuisance_on_native_nonuniform_axes(shift):
    ref_x = np.linspace(1900, 2080, 211) + 0.05 * np.sin(np.arange(211))
    target_x = np.linspace(1901, 2078, 197) + 0.07 * np.sin(np.arange(197))

    def shape(x):
        return np.exp(-0.5 * ((x - 1984.3) / 8.2) ** 2) + 0.7 * np.exp(
            -0.5 * ((x - 2024.1) / 11) ** 2
        )

    reference = shape(ref_x)
    target = 1.7 * shape(target_x - shift) + 0.2 + 0.0005 * (target_x - 2000)
    result = register_shift(
        ref_x, reference, target_x, target, shift_bounds_cm1=(-10, 10)
    )
    assert result["shift_cm1"] == pytest.approx(shift, abs=0.035)
    assert result["positive_shift_convention"] == "target_higher_wavenumber"
    assert result["n_points"] <= len(target_x)
    assert result["reference_covariance_status"].startswith("not_propagated")


def test_reml_matches_restricted_gaussian_likelihood_not_a_moment_iteration():
    values = np.array([1.1, 2.8, 4.3, 3.7])
    variances = np.array([0.04, 0.09, 0.16, 0.0625])
    rows = [
        {"spot_id": str(i), "value": v, "within_sd": np.sqrt(var), "within_n": 1}
        for i, (v, var) in enumerate(zip(values, variances))
    ]

    def likelihood(tau2):
        total = variances + tau2
        weights = 1 / total
        mean = np.dot(weights, values) / weights.sum()
        return 0.5 * (
            np.log(total).sum()
            + np.log(weights.sum())
            + np.dot(weights, (values - mean) ** 2)
        )

    expected = minimize_scalar(
        likelihood, bounds=(0, 30), method="bounded", options={"xatol": 1e-10}
    )
    result = summarize_spot_observations(rows, approved_band=True)
    assert result["reml"]["tau2"] == pytest.approx(expected.x, rel=1e-4)
    assert result["arithmetic_mean"] == pytest.approx(values.mean())
    assert result["sd_ddof1"] == pytest.approx(values.std(ddof=1))
    assert result["reml"]["mean"] != pytest.approx(result["arithmetic_mean"], abs=1e-5)


def _bootstrap_fixture():
    x = np.arange(24.0)
    records = [
        {
            "record_id": str(i),
            "voltage": float(i),
            "x": x.tolist(),
            "y": (10 + np.sin(x / 2) + i).tolist(),
            "fitted": (10 + 0 * x + i).tolist(),
            "residual": np.sin(x / 2).tolist(),
            "native_indices": np.arange(24).tolist(),
        }
        for i in range(3)
    ]
    model = {
        "status": "converged",
        "flags": [],
        "records": records,
        "optimizer": {"converged": True},
        "noise": {"converged": True},
    }
    group = {
        "group_id": "g",
        "identity": {"source_spot_id": "A"},
        "models": {"R": model},
    }
    return {"groups": [group]}, SimpleNamespace(seed=31, models=("R",))


def test_bootstrap_draws_change_per_replicate_but_remain_reproducible(monkeypatch):
    payload, settings = _bootstrap_fixture()
    captures = []

    def fit(group, settings, cancel_check=None):
        captures.append(np.array([r["y"] for r in group["records"]]))
        return {
            **group,
            "models": {
                "R": {
                    "status": "converged",
                    "flags": [],
                    "records": group["records"],
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                }
            },
        }

    def derive(group, model_id, model, settings):
        values = np.array(model["records"][0]["y"])
        return {"metric": float(values.mean()), "another_metric": float(values.std())}

    monkeypatch.setattr(
        "sers_core.potential_response_uncertainty.derive_model_observables", derive
    )
    result = moving_block_bootstrap(
        payload, settings, n_replicates=5, block_size=4, seed=45, fit_callable=fit
    )
    first = deepcopy(captures)
    assert len({a.tobytes() for a in first}) > 1
    assert all(row["denominator_included"] for row in result["replicates"])
    assert result["summary"]["denominator"] == 5
    assert any("metric" in name for name in result["summary"]["metrics"])
    captures.clear()
    moving_block_bootstrap(
        payload, settings, n_replicates=5, block_size=4, seed=45, fit_callable=fit
    )
    assert len(captures) == len(first)
    assert all(np.array_equal(a, b) for a, b in zip(first, captures))


def test_shared_bootstrap_reuses_complete_draw_across_identical_short_runs(
    monkeypatch,
):
    native = np.arange(12, dtype=int) * 2
    residual = np.arange(12, dtype=float)
    records = [
        {
            "record_id": f"record-{index}",
            "voltage": float(index),
            "x": np.arange(12, dtype=float).tolist(),
            "y": residual.tolist(),
            "fitted": np.zeros(12, dtype=float).tolist(),
            "residual": residual.tolist(),
            "native_indices": native.tolist(),
        }
        for index in range(2)
    ]
    source_model = {
        "status": "converged",
        "flags": [],
        "records": records,
        "optimizer": {"converged": True},
        "noise": {"converged": True},
    }
    payload = {
        "groups": [
            {
                "group_id": "shared-short-runs",
                "identity": {"source_spot_id": "A"},
                "models": {"R": source_model},
            }
        ]
    }
    settings = SimpleNamespace(seed=19, models=("R",))
    captures = []

    def fit(group, settings, cancel_check=None):
        captures.append(np.asarray([record["y"] for record in group["records"]]))
        return {
            **group,
            "models": {
                "R": {
                    "status": "converged",
                    "flags": [],
                    "records": group["records"],
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                }
            },
        }

    monkeypatch.setattr(
        "sers_core.potential_response_uncertainty.derive_model_observables",
        lambda *_args: {"mean": 1.0},
    )
    result = moving_block_bootstrap(
        payload,
        settings,
        n_replicates=1,
        block_size=4,
        seed=27,
        fit_callable=fit,
    )

    np.testing.assert_array_equal(captures[0][0], captures[0][1])
    assert result["shared_across_voltages"] is True
    assert result["native_grid_policy"][0]["effective_shared"] is True

    gapped_native = np.asarray([0, 1, 5, 6, 11, 12], dtype=int)
    positions = moving_block_indices(
        len(gapped_native),
        4,
        np.random.default_rng(31),
        native_indices=gapped_native,
    )
    assert positions.shape == gapped_native.shape
    for block in positions.reshape(-1, 2):
        assert block[1] == block[0] + 1
        assert abs(gapped_native[block[1]] - gapped_native[block[0]]) == 1


def test_bootstrap_and_profile_do_not_swallow_worker_cancellation():
    payload, settings = _bootstrap_fixture()

    def cancel_fit(*args, **kwargs):
        raise CancelledError()

    with pytest.raises(CancelledError):
        moving_block_bootstrap(
            payload, settings, n_replicates=2, fit_callable=cancel_fit
        )
    with pytest.raises(CancelledError):
        profile_fixed_interest(
            payload["groups"][0], settings, "slope", [0, 1], fit_callable=cancel_fit
        )


def test_bootstrap_covariance_omits_sampled_curves_and_retains_quantities():
    from sers_core.potential_response_uncertainty import (
        _flatten_numeric,
        _classify_replicate,
    )

    flat = _flatten_numeric(
        {
            "records": [
                {"record_id": "one", "components": {"CN": {"full_axis_area": 7.0}}}
            ],
            "normalized_cc_envelope": [
                {"x": list(range(1000)), "curve": list(range(1000))}
            ],
            "metric": 3.0,
        }
    )
    assert len(flat) == 2
    assert any(name.endswith("full_axis_area") for name in flat)
    assert (
        _classify_replicate(
            {"status": "qualified", "records": [{}], "optimizer": {"converged": False}}
        )[0]
        == "fit_failed"
    )
    assert (
        _classify_replicate(
            {
                "status": "qualified",
                "records": [{}],
                "flags": ["component_correspondence_unstable"],
            }
        )[0]
        == "multimodal"
    )


def test_profile_compares_penalized_likelihood_and_excludes_failed_noise():
    settings = SimpleNamespace(models=("RS",))

    def fit(_group, _settings, *, fixed_parameters, **kwargs):
        index = int(fixed_parameters["slope"])
        return {
            "models": {
                "RS": {
                    "status": "converged",
                    "records": [{}],
                    "flags": [],
                    "objective": [10.0, 11.0, 12.0][index],
                    "neg2_log_likelihood": [30.0, 10.0, 20.0][index],
                    "penalty": [4.0, 3.0, 2.0][index],
                    "logdet": 1.0,
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                }
            }
        }

    result = profile_fixed_interest({}, settings, "slope", [0, 1, 2], fit_callable=fit)
    assert result["criterion_minimum"] == 13.0
    assert [row["criterion_delta"] for row in result["grid"]] == [21.0, 0.0, 9.0]
    assert [row["objective"] for row in result["grid"]] == [10.0, 11.0, 12.0]
    assert result["n_usable"] == 3
    assert result["confidence_interval"]["status"] == "not_automatically_estimated"

    def noise_failed(*args, **kwargs):
        fitted = fit(*args, **kwargs)
        if kwargs["fixed_parameters"]["slope"] == 2:
            fitted["models"]["RS"]["noise"]["converged"] = False
            fitted["models"]["RS"]["neg2_log_likelihood"] = -1000.0
        return fitted

    result = profile_fixed_interest(
        {}, settings, "slope", [0, 1, 2], fit_callable=noise_failed
    )
    assert result["status"] == "partial"
    assert result["n_usable"] == 2
    assert result["criterion_minimum"] == 13.0
    assert result["grid"][2]["criterion_delta"] is None
    assert not result["grid"][2]["eligible_for_comparison"]


def test_profile_requires_explicit_model_despite_single_declared_setting():
    from sers_core.potential_response_uncertainty import _resolve_model_id

    settings = SimpleNamespace(models=("RS",))
    with pytest.raises(ValueError, match="model_id is required"):
        _resolve_model_id({"R": {}, "RS": {}}, settings, None, operation="test")
    with pytest.raises(ValueError, match="model_id is required"):
        profile_fixed_interest(
            {"models": {"R": {}, "RS": {}}}, settings, "slope", [0, 1]
        )
    with pytest.raises(ValueError, match="finite"):
        profile_fixed_interest({}, settings, "slope", [float("nan")])


def test_unknown_spot_identity_never_becomes_a_sweep_denominator():
    from sers_core.potential_response_observables import spot_summaries

    def group(group_id, spot, slope):
        return {
            "group_id": group_id,
            "identity": {"physical_spot_id": spot} if spot else {},
            "records": [],
            "models": {
                "RS": {
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                    "parameter_map": {
                        "centers": {"cn": {"role": "CN", "slope_cm1_per_v": slope}}
                    },
                }
            },
        }

    summaries = spot_summaries(
        [
            group("A-sweep-1", "A", 1.0),
            group("A-sweep-2", "A", 3.0),
            group("B-sweep-1", "B", 8.0),
            group("unidentified-sweep", None, 1000.0),
        ],
        model_ids=("RS",),
        roles=("CN",),
    )
    summary = next(iter(summaries.values()))
    assert summary["mean"] == 5.0
    assert summary["n_used"] == 2
    assert summary["n_expected_known"] == 2
    assert summary["n_expected"] is None
    assert summary["n_unidentified_rows"] == 1
    assert summary["denominator_status"] == "unknown_missing_spot_identity"
    assert summary["within_source_spot_sweep"]["A"]["n_sweep_values"] == 2
    direct = summarize_spot_observations([{"group_id": "not-a-spot", "value": 99.0}])
    assert direct["n_used"] == 0
    assert direct["mean"] is None
    assert direct["n_expected"] is None


def test_bootstrap_uses_only_canonical_shapley_contributions():
    from sers_core.potential_response_uncertainty import _flatten_numeric
    from sers_core.potential_response_observables import shapley_average

    decomposition = shapley_average(
        lambda coalition: 3.0 if "center" in coalition else 1.0, features=("center",)
    )
    assert decomposition["values"] == {"center": 2.0}
    assert "summaries" not in decomposition
    flat = _flatten_numeric(
        {
            "shapley": {
                "values": {"center": 2.0},
                "summaries": {"center": 2.0},
                "effects": {"center": 2.0},
            }
        }
    )
    assert flat == {"shapley.values.center": 2.0}
