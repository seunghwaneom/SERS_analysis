"""Predeclared synthetic recovery regressions, fixed before first execution.

Protocol (2026-11-10): public discovery -> adaptive search, known zero baseline,
native 2200..2280 cm^-1 at0.5 spacing, independent Gaussian noise, voltages
[-0.5,0,0.5] V, slope1.2 cm^-1/V,2 starts,400 evaluations, no bootstrap or
independent-shape expansion. No numeric criteria may be retuned after outcomes.

Close resolved pair: seed730201, PV heights100/80, centers2236/2242 at0V,
FWHM4, eta.25, sigma.4, one spot at3voltages. Require discoveryN2 and winnerK2
(family unrestricted), native/ID preservation, centerRMSE<=.15 cm^-1.

Multispot single peak: seed730202, three spots with intercepts2239.6/2240/2240.4,
heights70/100/130, FWHM8, eta.4, sigma.5, three voltages each. Unique record IDs
have deliberately permuted inputorder. Require pooled and each separate spot
N1/K1, pooled centerRMSE<=.15, oracle diagnostic slopeRMSE<=.3 and |bias|<=.2
cm^-1/V for pooled and independent-spot fits. Every production slope remains
withheld. These are software regressions, not calibrated scientific validation.
"""

from dataclasses import replace
from datetime import datetime

import numpy as np
from scipy.signal import find_peaks

from sers_core.adaptive_peak_search import AdaptivePeakSearchConfig, run_adaptive_peak_search
from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import built_in_acquisition_profile, validate_acquisition_profile
from sers_core.fitters import RegionModelInput
from sers_core.peak_search_models import evaluate
from sers_core.types import (
    BaselineChallengeSpec,
    BaselineResult,
    BaselineSpec,
    SelectedRegion,
    SpectralRecord,
    freeze_json_mapping,
)


VOLTAGES = (-0.5, 0.0, 0.5)
TRUE_SLOPE = 1.2
CENTER_RMSE_LIMIT = 0.15
SLOPE_RMSE_LIMIT = 0.3
SLOPE_BIAS_LIMIT = 0.2


class _KnownZeroBaseline:
    def estimate(self, x, y, spec, *, cancel_check=None):
        if cancel_check is not None:
            cancel_check()
        return BaselineResult(
            x=x, baseline=np.zeros_like(y), corrected=y,
            diagnostics={"method": "synthetic_known_zero"}, converged=True,
            iterations=0, termination="synthetic_known_zero",
        )


def _profile():
    base = built_in_acquisition_profile()
    endpoint = BaselineSpec(
        method="endpoint", parameters=freeze_json_mapping({}), context_pad_cm1=0.0,
        provider="project_endpoint", provider_version="project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    return validate_acquisition_profile(replace(
        base, discovery=replace(
            base.discovery, baseline=endpoint,
            challengers=BaselineChallengeSpec(False, (), 1.0, 0.25, True),
            smoothing_window_cm1=2.5, maximum_width_cm1=40.0,
        ),
    ))


def _record(spot, row, voltage, x, y):
    return SpectralRecord(
        filepath=f"/synthetic/adaptive-recovery-v1/SPOT-{spot}/voltage-{row}.asc",
        datetime=datetime(2026, 11, 10), voltage=voltage, suffix=0,
        spot_folder=f"SPOT-{spot}", spot_letter=spot,
        wavenumbers=x.copy(), intensities=y,
    )


def _discover_and_fit(records, sigma, seed):
    profile = _profile()
    discovered = discover_peak_candidates(records, profile, _KnownZeroBaseline())
    candidates = discovered.candidates
    ids = tuple(record.filepath for record in records)
    candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
    inputs = RegionModelInput(
        record_ids=ids, filepaths=ids,
        x_values=tuple(record.wavenumbers.copy() for record in records),
        corrected_y_values=tuple(record.intensities.copy() for record in records),
        sigma_values=tuple(np.full(record.wavenumbers.size, sigma) for record in records),
        fit_masks=tuple(np.ones(record.wavenumbers.size, dtype=bool) for record in records),
        baseline_values=tuple(np.zeros(record.wavenumbers.size) for record in records),
        selected_candidates=candidates, baseline_provenance=(),
        likelihood="estimated_noise_gaussian",
    )
    region = SelectedRegion(
        "fixed-synthetic-domain", (2200.0, 2280.0), candidate_ids,
        "automatic", "Predeclared synthetic regression domain",
    )
    config = AdaptivePeakSearchConfig(
        fit_attempts=2, max_nfev=400, random_seed=seed,
        bootstrap_samples=0, compare_independent_shape=False,
    )
    payload = run_adaptive_peak_search(inputs, region, profile, config).to_dict()
    winner = next(model for model in payload["models"] if model["choice_id"] == payload["best_choice_id"])
    assert winner["fit_success"]
    assert payload["record_ids"] == list(ids)
    assert payload["detected_candidate_ids"] == list(candidate_ids)
    assert len(set(ids)) == len(records)
    assert payload["native_point_counts"] == [161] * len(records)
    assert {model["n_points"] for model in payload["models"]} == {161 * len(records)}
    assert [row["record_index"] for row in winner["rows"]] == list(range(len(records)))
    for record, row in zip(records, winner["rows"], strict=True):
        np.testing.assert_array_equal(row["x_cm1"], record.wavenumbers)
        np.testing.assert_array_equal(row["observed_y"], record.intensities)
        assert set(row["candidate_associations"]) == set(candidate_ids)
    assert payload["quantification"]["slope"] == "withheld"
    assert payload["quantification"]["final_promotion"] is False
    assert all(model["quantification"]["slope"] == "withheld" for model in payload["models"])
    return payload, winner


def _slopes_by_spot(records, centers_by_id):
    estimates = []
    for spot in sorted({record.spot_folder for record in records}):
        spot_records = [record for record in records if record.spot_folder == spot]
        assert len(spot_records) == 3
        voltages = np.asarray([record.voltage for record in spot_records])
        assert set(voltages) == set(VOLTAGES)
        centers = np.asarray([centers_by_id[record.filepath] for record in spot_records])
        design = np.column_stack((np.ones(voltages.size), voltages))
        estimates.append(float(np.linalg.lstsq(design, centers, rcond=None)[0][1]))
    return np.asarray(estimates)


def _slope_diagnostics(slopes):
    errors = slopes - TRUE_SLOPE
    bias = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    assert abs(bias) <= SLOPE_BIAS_LIMIT
    assert rmse <= SLOPE_RMSE_LIMIT
    return bias, rmse


def test_close_resolved_pair_recovers_two_components_on_native_observations(record_property):
    seed = 730201
    rng = np.random.default_rng(seed)
    x = np.linspace(2200.0, 2280.0, 161)
    records = []
    truth_by_id = {}
    for row, voltage in enumerate(VOLTAGES):
        truth = np.asarray((2236.0, 2242.0)) + TRUE_SLOPE * voltage
        y = sum((evaluate("pseudo_voigt", x, (height, center, 4.0, 0.25))
                 for height, center in zip((100.0, 80.0), truth, strict=True)), np.zeros_like(x))
        assert len(find_peaks(y)[0]) == 2
        y += rng.normal(0.0, 0.4, x.size)
        record = _record("A", row, voltage, x, y)
        records.append(record)
        truth_by_id[record.filepath] = truth
    payload, winner = _discover_and_fit(records, sigma=0.4, seed=seed)
    assert len(payload["detected_candidate_ids"]) == 2
    assert winner["component_count"] == 2
    errors = np.asarray([
        np.asarray(row["centers_cm1"]) - truth_by_id[record_id]
        for record_id, row in zip(payload["record_ids"], winner["rows"], strict=True)
    ])
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    assert rmse <= CENTER_RMSE_LIMIT
    record_property("protocol", "adaptive-recovery-v1-close-pair-seed730201")
    record_property("selected_choice", winner["choice_id"])
    record_property("center_rmse_cm1", rmse)


def test_multispot_peak_preserves_rows_and_recovers_injected_slope_diagnostics(record_property):
    seed = 730202
    rng = np.random.default_rng(seed)
    x = np.linspace(2200.0, 2280.0, 161)
    records = []
    truth_by_id = {}
    for spot, intercept, height in zip(("A", "B", "C"), (2239.6, 2240.0, 2240.4), (70.0, 100.0, 130.0), strict=True):
        for row, voltage in enumerate(VOLTAGES):
            center = intercept + TRUE_SLOPE * voltage
            y = evaluate("pseudo_voigt", x, (height, center, 8.0, 0.4))
            y += rng.normal(0.0, 0.5, x.size)
            record = _record(spot, row, voltage, x, y)
            records.append(record)
            truth_by_id[record.filepath] = center
    records = [records[index] for index in (8, 0, 4, 6, 2, 3, 7, 1, 5)]
    payload, winner = _discover_and_fit(records, sigma=0.5, seed=seed)
    assert len(payload["detected_candidate_ids"]) == 1
    assert winner["component_count"] == 1
    centers_by_id = {
        record_id: row["centers_cm1"][0]
        for record_id, row in zip(payload["record_ids"], winner["rows"], strict=True)
    }
    rmse = float(np.sqrt(np.mean([(centers_by_id[key] - value) ** 2 for key, value in truth_by_id.items()])))
    assert rmse <= CENTER_RMSE_LIMIT
    pooled_bias, pooled_rmse = _slope_diagnostics(_slopes_by_spot(records, centers_by_id))
    independent_centers = {}
    for spot in ("SPOT-A", "SPOT-B", "SPOT-C"):
        spot_records = [record for record in records if record.spot_folder == spot]
        spot_payload, spot_winner = _discover_and_fit(spot_records, sigma=0.5, seed=seed)
        assert len(spot_payload["detected_candidate_ids"]) == 1
        assert spot_winner["component_count"] == 1
        independent_centers.update({
            record_id: row["centers_cm1"][0]
            for record_id, row in zip(spot_payload["record_ids"], spot_winner["rows"], strict=True)
        })
        record_property(f"{spot}_selected_choice", spot_winner["choice_id"])
    independent_bias, independent_rmse = _slope_diagnostics(_slopes_by_spot(records, independent_centers))
    record_property("protocol", "adaptive-recovery-v1-multispot-seed730202")
    record_property("pooled_selected_choice", winner["choice_id"])
    record_property("pooled_center_rmse_cm1", rmse)
    record_property("pooled_slope_bias_cm1_per_V", pooled_bias)
    record_property("pooled_slope_rmse_cm1_per_V", pooled_rmse)
    record_property("independent_spot_slope_bias_cm1_per_V", independent_bias)
    record_property("independent_spot_slope_rmse_cm1_per_V", independent_rmse)
