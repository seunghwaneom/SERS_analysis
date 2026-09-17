from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from sers_core.models import observed_pseudo_voigt_unit_area
from sers_core.potential_response_observables import (
    _record_observables,
    _trajectory,
    common_voltage_range,
    comparable_ratio_series,
    counterfactual_diagnostics,
    positive_area_ratios,
    register_shift,
    spot_summaries,
    summarize_spot_observations,
)
from sers_core.potential_response_types import BandRole, PotentialResponseSettings


def _case():
    settings = PotentialResponseSettings(
        bands=(
            BandRole("CC_low", "a", (1910, 1948), "synthetic review"),
            BandRole("CC_mid", "b", (1945, 1993), "synthetic review"),
            BandRole("CC_high", "c", (2000, 2060), "synthetic review"),
        ),
        models=("RS",),
        reference_record_id="reference",
    )
    x = np.linspace(1700, 2400, 141)
    row = {
        "record_id": "reference",
        "voltage": 0.0,
        "x": x.tolist(),
        "native_indices": np.arange(len(x)).tolist(),
        "centers_cm1": [1928.37, 1963.21, 2025.76],
        "fwhm_cm1": [12.0, 16.0, 14.0],
        "areas": [1000.0, 600.0, 400.0],
        "eta": [0.5] * 3,
        "asymmetry": [0.0] * 3,
    }

    def materialize(value):
        matrix = np.array(
            [
                area * observed_pseudo_voigt_unit_area(x, c, w, eta, asymmetry=asym)
                for area, c, w, eta, asym in zip(
                    value["areas"],
                    value["centers_cm1"],
                    value["fwhm_cm1"],
                    value["eta"],
                    value["asymmetry"],
                )
            ]
        )
        value.update(
            components=matrix.tolist(),
            y=(10 + matrix.sum(axis=0)).tolist(),
            baseline=np.full(len(x), 10.0).tolist(),
        )
        return value

    return settings, materialize(row), materialize


def test_analytic_component_apex_is_not_the_nearest_native_sample():
    settings, row, _ = _case()
    component = _record_observables(row, settings, {})["components"]["CC_low"]
    assert component["observed_apex_cm1"] == pytest.approx(1928.37, abs=2e-5)
    assert component["observed_fwhm_cm1"] == pytest.approx(12.0, abs=2e-5)
    assert component["area_status"] == "unassessed"
    assert component["full_axis_area"] == 1000
    ratios = positive_area_ratios([_record_observables(row, settings, {})], settings)
    assert all(item["series"][0]["log_ratio"] is None for item in ratios.values())


def test_2176_cc_ratio_uses_only_whole_axis_cc_component_sum():
    settings, _, _ = _case()
    settings = replace(
        settings,
        bands=settings.bands + (
            BandRole("band_2176", "weak", (2150, 2200), "synthetic review"),
            BandRole("CN", "cn", (2220, 2260), "synthetic review"),
            BandRole("band_2090", "other", (2080, 2110), "synthetic review"),
        ),
    )
    areas = {
        "CC_low": 1.0, "CC_mid": 2.0, "CC_high": 3.0,
        "band_2176": 12.0, "CN": 20.0, "band_2090": 100.0,
    }
    row = {
        "record_id": "r", "voltage": 0.1,
        "components": {
            role: {
                "full_axis_area": area,
                "finite_window_area": 999.0,
                "area_status": "detected_positive",
                "separation_status": "resolved",
            }
            for role, area in areas.items()
        },
    }
    ratios = positive_area_ratios([row], settings)
    assert ratios["band_2176/CC_total"]["series"][0]["log_ratio"] == pytest.approx(np.log(2))
    assert ratios["band_2176/CN"]["series"][0]["value"] == pytest.approx(0.6)
    row["components"]["CC_low"]["separation_status"] = "unresolved"
    assert positive_area_ratios([row], settings)["band_2176/CC_total"]["series"][0]["value"] is None
    row["components"]["CN"]["full_axis_area"] = 1e-320
    assert positive_area_ratios([row], settings)["band_2176/CN"]["series"][0]["log_ratio"] is None


def test_common_voltage_range_separates_interval_overlap_from_measured_support():
    records = [
        {"record_id": "au-1", "voltage": -1.0, "identity": {"metal": "Au"}},
        {"record_id": "au-2", "voltage": 1.0, "identity": {"metal": "Au"}},
        {"record_id": "ag-1", "voltage": -0.5, "identity": {"metal": "Ag"}},
        {"record_id": "ag-2", "voltage": 0.5, "identity": {"metal": "Ag"}},
    ]
    result = common_voltage_range(records)
    assert result["overlap_au_ag_range"] == [-0.5, 0.5]
    assert result["actual_common_au_ag_voltages"] == []
    assert result["actual_common_au_ag_range"] is None
    assert result["status"] == "unavailable_no_shared_measured_voltage"
    shared = common_voltage_range(
        [
            *records,
            {"record_id": "au-0", "voltage": 0.0, "identity": {"metal": "Au"}},
            {"record_id": "ag-0", "voltage": 0.0, "identity": {"metal": "Ag"}},
        ]
    )
    assert shared["actual_common_au_ag_voltages"] == [0.0]
    assert shared["actual_common_au_ag_range"] == [0.0, 0.0]
    assert shared["status"] == "available"


def test_comparable_ratio_series_rejects_duplicate_voltage_rows_in_either_series():
    left = {
        "identity": {"electrode_id": "e1", "cohort": "c1"},
        "series": [{"voltage": 0.0, "value": 2.0, "status": "available"}],
    }
    right_rows = [
        {"voltage": 0.0, "value": 1.0, "status": "available"},
        {"voltage": 0.0, "value": 4.0, "status": "available"},
    ]
    results = []
    for rows in (right_rows, list(reversed(right_rows))):
        result = comparable_ratio_series(
            left,
            {
                "identity": {"electrode_id": "e1", "cohort": "c1"},
                "series": rows,
            },
        )
        results.append(result)
        assert result["status"] == "unavailable_ambiguous_duplicate_voltage"
        assert result["ambiguous_voltages"] == [0.0]
        assert result["series"][0]["value"] is None
        assert result["series"][0]["status"] == "unavailable_ambiguous_duplicate_voltage"
    assert results[0]["series"] == results[1]["series"]
    unique = comparable_ratio_series(
        left,
        {
            "identity": {"electrode_id": "e1", "cohort": "c1"},
            "series": [{"voltage": 0.0, "value": 4.0, "status": "available"}],
        },
    )
    assert unique["status"] == "available"
    assert unique["series"][0]["value"] == pytest.approx(0.5)


def test_registration_has_fixed_native_mask_and_reference_scale_direction():
    x = np.linspace(-40, 40, 201)
    reference = np.exp(-((x / 4) ** 2))
    target = 2.3 * np.exp(-(((x - 3) / 4) ** 2)) + 0.5 + 0.003 * x
    fit = register_shift(x, reference, x, target, shift_bounds_cm1=(-8, 8))
    assert fit["mask_fixed_across_shifts"] is True
    assert fit["n_points"] == np.sum((x >= -32) & (x <= 32))
    assert fit["scale"] == pytest.approx(2.3, abs=0.01)
    assert register_shift(x, np.ones_like(x), x, target)["status"] == "unavailable"


@pytest.mark.parametrize("changed_feature", ["center", "relative_proportion"])
def test_shapley_enables_target_features_and_conserves_per_record_shifts(
    changed_feature,
):
    settings, reference, materialize = _case()
    target = deepcopy(reference)
    target.update(record_id="target", voltage=0.4)
    if changed_feature == "center":
        target["centers_cm1"] = (np.array(target["centers_cm1"]) + 3.0).tolist()
    else:
        target["areas"] = [200.0, 1100.0, 700.0]
    target = materialize(target)
    result = counterfactual_diagnostics([reference, target], settings, {})
    row = result["records"][1]
    assert len(row["coalitions"]) == 8
    for metric in ("apex_cm1", "centroid_cm1", "registration_shift_cm1"):
        attribution = row["shapley"][metric]
        assert attribution["status"] == "available"
        assert attribution["conservation"] is True
        for feature, value in attribution["values"].items():
            if feature != changed_feature:
                assert value == pytest.approx(0.0, abs=1e-8)
    if changed_feature == "center":
        assert row["shapley"]["apex_cm1"]["values"]["center"] == pytest.approx(
            3.0, abs=1e-4
        )
        assert row["shapley"]["registration_shift_cm1"]["values"][
            "center"
        ] == pytest.approx(3.0, abs=1e-4)


def test_constrained_centers_are_not_exported_as_free_trajectories():
    settings, row, materialize = _case()
    target = deepcopy(row)
    target.update(record_id="target", voltage=0.4)
    model = {
        "parameter_map": {
            "centers": {
                band.candidate_id: {
                    "role": band.role,
                    "center_mode": "linear",
                    "center_ref_cm1": center,
                    "slope_cm1_per_v": 0.0,
                    "curvature_q2_cm1_per_v2": 0.0,
                }
                for band, center in zip(settings.bands, row["centers_cm1"])
            },
            "widths": {},
        }
    }
    records = [row, materialize(target)]
    result = _trajectory(
        model,
        records,
        settings,
        [_record_observables(r, settings, model) for r in records],
        {"u0": 0.2},
    )
    assert result["free_trajectories"]["centers_cm1"] == {}
    assert result["u0"] == 0.2 and result["reference_voltage"] == 0.0
    assert set(result["imposed_linear_predictions"]["centers_cm1"]) == {
        "CC_low",
        "CC_mid",
        "CC_high",
    }


def test_spot_summaries_never_mix_models_potentials_metals_or_sweep_counts():
    groups = []
    for metal, spot, sweep, offset in [
        ("Au", "A", "1", 0),
        ("Au", "A", "2", 2),
        ("Au", "B", "1", 10),
        ("Ag", "C", "1", 100),
    ]:
        models = {}
        for name, slope in [("R", 1.0), ("RS", 5.0)]:
            records = [
                {
                    "record_id": str(v),
                    "voltage": v,
                    "components": {"CN": {"center_cm1": offset + v}},
                }
                for v in (0.0, 0.4)
            ]
            models[name] = {
                "optimizer": {"converged": True},
                "noise": {"converged": True},
                "flags": [],
                "parameter_map": {
                    "centers": {"cn": {"role": "CN", "slope_cm1_per_v": slope + offset}}
                },
                "observables": {"records": records},
            }
        groups.append(
            {
                "group_id": metal + spot + sweep,
                "identity": {
                    "metal": metal,
                    "compound": "CPA",
                    "cohort": "one",
                    "electrode_id": "one",
                    "batch_id": "one",
                    "source_spot_id": metal + spot,
                    "sweep_id": sweep,
                },
                "records": [{"voltage": 0.0}, {"voltage": 0.4}],
                "models": models,
            }
        )
    summaries = list(spot_summaries(groups).values())
    au = [
        v
        for v in summaries
        if v["identity"]["metal"] == "Au"
        and v["model_id"] == "R"
        and v["quantity"] == "center_slope_cm1_per_v"
    ][0]
    assert au["n_used"] == 2 and au["n_expected"] == 2
    assert au["arithmetic_mean"] == pytest.approx((2 + 11) / 2)
    at_zero = [
        v
        for v in summaries
        if v["identity"]["metal"] == "Au"
        and v["model_id"] == "R"
        and v["quantity"] == "center_cm1"
        and v["voltage"] == 0
    ][0]
    assert at_zero["arithmetic_mean"] == pytest.approx((1 + 10) / 2)
    assert all(
        v["sd_ddof1"] is None for v in summaries if v["identity"]["metal"] == "Ag"
    )


def test_registration_shift_summaries_are_scoped_by_measured_reference_voltage():
    def group(spot_id, reference_voltage, shift):
        counterfactuals = {
            "normalized_cc_envelope": [
                {
                    "voltage": 2.0,
                    "registration": {
                        "status": "available",
                        "shift_cm1": shift,
                    },
                }
            ]
        }
        if reference_voltage is not None:
            counterfactuals["reference_voltage"] = reference_voltage
        return {
            "group_id": spot_id,
            "identity": {"physical_spot_id": spot_id},
            "records": [{"voltage": 2.0}],
            "models": {
                "RS": {
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                    "parameter_map": {"centers": {}},
                    "observables": {"counterfactuals": counterfactuals},
                    "flags": [],
                }
            },
        }

    summaries = spot_summaries(
        [
            group("A", 1.0, 1.0),
            group("B", 2.0, 0.0),
            group("C", 1.0, 3.0),
            group("missing-reference", None, 99.0),
        ],
        model_ids=["RS"],
        roles=[],
    )
    shifts = [
        summary
        for summary in summaries.values()
        if summary["quantity"] == "registration_shift_cm1"
        and summary["voltage"] == 2.0
    ]
    by_reference = {summary["reference_voltage"]: summary for summary in shifts}

    assert set(by_reference) == {None, 1.0, 2.0}
    assert by_reference[1.0]["arithmetic_mean"] == pytest.approx(2.0)
    assert by_reference[1.0]["n_used"] == by_reference[1.0]["n_expected"] == 2
    assert by_reference[2.0]["arithmetic_mean"] == pytest.approx(0.0)
    assert by_reference[2.0]["n_used"] == by_reference[2.0]["n_expected"] == 1
    assert by_reference[None]["status"] == "unavailable"
    assert by_reference[None]["arithmetic_mean"] is None
    assert by_reference[None]["missing_ids_reasons"] == [
        {
            "spot_id": "missing-reference",
            "reason": "counterfactual_reference_voltage_unavailable",
        }
    ]
    assert all(summary["arithmetic_mean"] != pytest.approx(0.5) for summary in shifts)


def test_reml_does_not_turn_zero_or_missing_variance_into_invented_precision():
    rows = [
        {"spot_id": "A", "value": 1.0, "within_sd": 0.0},
        {"spot_id": "B", "value": 2.0, "within_sd": 0.2},
    ]
    result = summarize_spot_observations(rows, approved_band=True)
    assert result["reml"]["status"].startswith("unavailable")
    with pytest.raises(ValueError, match="denominator"):
        summarize_spot_observations(rows, expected_spot_ids=["A"])


@pytest.mark.parametrize("eta", [0.0, 0.45, 1.0])
@pytest.mark.parametrize("asymmetry", [-0.4, 0.0, 0.6])
def test_finite_profile_moments_match_independent_adaptive_quadrature(eta, asymmetry):
    from scipy.integrate import quad
    from sers_core.potential_response_observables import _finite_profile_moments

    settings, row, _ = _case()
    row["eta"][0] = eta
    row["asymmetry"][0] = asymmetry
    low, high = 1900.0, 2080.0
    area, moment = _finite_profile_moments(row, [0], settings, low, high)

    def curve(x):
        return 1000 * observed_pseudo_voigt_unit_area(
            x, row["centers_cm1"][0], 12.0, eta, asymmetry=asymmetry
        )

    expected_area = quad(curve, low, high, points=[row["centers_cm1"][0]], epsabs=1e-9)[
        0
    ]
    expected_moment = quad(
        lambda x: x * curve(x), low, high, points=[row["centers_cm1"][0]], epsabs=1e-7
    )[0]
    assert area == pytest.approx(expected_area, rel=1e-10)
    assert moment == pytest.approx(expected_moment, rel=1e-10)
