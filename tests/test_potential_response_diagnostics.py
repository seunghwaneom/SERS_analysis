"""Focused deterministic primitives for conditional potential diagnostics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sers_core.potential_response_observables import (
    register_shift,
    shapley_average,
    summarize_spot_observations,
)
from sers_core.potential_response_types import BandRole
from sers_core.potential_response_reporting import _plot_csv_rows
from sers_core.potential_response_uncertainty import moving_block_bootstrap


def _settings():
    return SimpleNamespace(
        bands=(BandRole("CC_low", "low", (2000, 2040), "test"),),
        window_cm1=(1980, 2060),
        cc_window_cm1=(1980, 2060),
        eta=0.5,
        asymmetry=0.0,
        seed=17,
    )


def test_registration_reports_positive_target_higher_shift_without_extrapolation():
    x = np.linspace(1980.0, 2060.0, 161)
    reference = np.exp(-0.5 * ((x - 2020.0) / 4.0) ** 2)
    target = np.exp(-0.5 * ((x - 2024.0) / 4.0) ** 2)
    result = register_shift(x, reference, x, target, shift_bounds_cm1=(-10, 10))
    assert result["status"] == "available"
    assert result["shift_cm1"] > 0
    assert abs(result["shift_cm1"] - 4.0) < 0.4
    assert result["positive_shift_convention"] == "target_higher_wavenumber"
    assert result["extrapolation"] == "none"


def test_shapley_average_conserves_full_three_factor_difference():
    values = {
        frozenset(): 0.0,
        frozenset({"center"}): 1.0,
        frozenset({"proportion"}): 2.0,
        frozenset({"width"}): 3.0,
        frozenset({"center", "proportion"}): 3.0,
        frozenset({"center", "width"}): 4.0,
        frozenset({"proportion", "width"}): 5.0,
        frozenset({"center", "proportion", "width"}): 6.0,
    }
    result = shapley_average(values, ("center", "proportion", "width"))
    assert result["conservation"] is True
    assert abs(result["conservation_residual"]) < 1e-12
    assert sum(result["values"].values()) == 6.0


def test_single_spot_and_missing_ids_are_explicit():
    result = summarize_spot_observations(
        [{"spot_id": "A", "value": 2.0}],
        expected_spot_ids=("A", "B"),
    )
    assert result["n_expected"] == 2
    assert result["n_used"] == 1
    assert result["sd_ddof1"] is None
    assert result["sem"] is None
    assert result["missing_ids_reasons"] == [
        {"spot_id": "B", "reason": "not_observed_or_unavailable"}
    ]


def test_ar_bootstrap_ledger_is_deterministic_and_counts_denominator():
    settings = _settings()
    x = np.linspace(1980.0, 2060.0, 41)
    fitted = np.ones_like(x)
    residual = np.sin(np.arange(x.size)) * 0.01
    model = {
        "status": "converged",
        "flags": [],
        "records": [
            {
                "record_id": "r0",
                "voltage": 0.0,
                "x": x.tolist(),
                "y": (fitted + residual).tolist(),
                "fitted": fitted.tolist(),
                "residual": residual.tolist(),
                "native_indices": list(range(x.size)),
                "components": [np.maximum(fitted - 0.5, 0).tolist()],
                "centers_cm1": [2020.0],
                "fwhm_cm1": [10.0],
                "areas": [1.0],
                "eta": [0.5],
                "asymmetry": [0.0],
            }
        ],
    }
    payload = {"groups": [{"group_id": "g", "identity": {}, "models": {"R": model}}]}

    def fake_fit(group, settings, cancel_check=None, fixed_parameters=None):
        return {"models": {"R": model}}

    first = moving_block_bootstrap(
        payload,
        settings,
        n_replicates=4,
        block_size=4,
        seed=22,
        model_id="R",
        fit_callable=fake_fit,
    )
    second = moving_block_bootstrap(
        payload,
        settings,
        n_replicates=4,
        block_size=4,
        seed=22,
        model_id="R",
        fit_callable=fake_fit,
    )
    assert first == second
    assert first["resampling_scope"] == "shared_across_voltages"
    assert first["summary"]["denominator"] == 4
    assert sum(first["summary"]["counts"].values()) == 4


def test_bootstrap_noise_failure_retains_explicit_failure_denominator():
    settings = _settings()
    x = np.linspace(1980.0, 2060.0, 17)
    model = {
        "status": "converged",
        "flags": [],
        "records": [
            {
                "record_id": "r0",
                "voltage": 0.0,
                "x": x.tolist(),
                "y": np.ones_like(x).tolist(),
                "fitted": np.ones_like(x).tolist(),
                "residual": np.zeros_like(x).tolist(),
                "native_indices": list(range(x.size)),
                "components": [np.ones_like(x).tolist()],
                "centers_cm1": [2020.0],
                "fwhm_cm1": [10.0],
                "areas": [1.0],
                "eta": [0.5],
                "asymmetry": [0.0],
            }
        ],
    }
    payload = {"groups": [{"group_id": "g", "identity": {}, "models": {"R": model}}]}

    def noise_failed_fit(group, settings, cancel_check=None, fixed_parameters=None):
        return {"models": {"R": {**model, "flags": ["noise_not_converged"]}}}

    ledger = moving_block_bootstrap(
        payload,
        settings,
        n_replicates=3,
        block_size=3,
        seed=8,
        model_id="R",
        fit_callable=noise_failed_fit,
    )
    assert ledger["summary"]["denominator"] == 3
    assert ledger["summary"]["counts"]["noise_failed"] == 3
    assert ledger["summary"]["counts"]["ok"] == 0


def test_plot_csv_retains_reference_scopes_and_quadratic_predictions():
    payload = {
        "groups": [
            {
                "group_id": "g",
                "models": {
                    "RS": {
                        "observables": {
                            "registration": {
                                "reference_voltage": 1.0,
                                "series": [
                                    {
                                        "record_id": "target",
                                        "voltage": 2.0,
                                        "shift_cm1": 1.0,
                                    }
                                ],
                            },
                            "trajectories": {
                                "voltage": [1.0, 2.0],
                                "imposed_quadratic_predictions": {
                                    "centers_cm1": {"CN": [2100.0, 2103.0]}
                                },
                            },
                        }
                    }
                },
            }
        ],
        "diagnostics": {
            "spot_summaries": {
                "measured-reference": {
                    "identity": {
                        "metal": "Au",
                        "compound": "CPA",
                        "cohort": "one",
                        "electrode_id": "one",
                        "batch_id": "one",
                    },
                    "model_id": "RS",
                    "quantity": "registration_shift_cm1",
                    "role": "CC_envelope",
                    "voltage": 2.0,
                    "reference_voltage": 1.0,
                    "arithmetic_mean": 1.0,
                },
                "missing-reference": {
                    "identity": {},
                    "model_id": "RS",
                    "quantity": "registration_shift_cm1",
                    "role": "CC_envelope",
                    "voltage": 2.0,
                    "reference_voltage": None,
                    "arithmetic_mean": None,
                },
            }
        },
    }
    rows = list(_plot_csv_rows(payload))[1:]
    series = [row[6] for row in rows]

    assert "registration_shift_cm1" in series
    assert "imposed_quadratic_center:CN" in series
    assert (
        "registration_shift_cm1:equal_spot_mean:reference_voltage_V=1"
        in series
    )
    assert (
        "registration_shift_cm1:equal_spot_mean:"
        "reference_voltage_V=unavailable"
        in series
    )
