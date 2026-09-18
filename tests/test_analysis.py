import unittest
from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest

from sers_core.config import AnalysisConfig
from sers_core.pipeline import run_analysis_on_records
from sers_core.models import pseudo_voigt
from sers_core.types import (
    AnalysisResult,
    RegionAnalysisResult,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    FitResult,
    FitStatus,
    MatrixFitProvenance,
    PeakComponentFit,
    SpectralRecord,
)


def _record(filepath: str, spot_folder: str, spot_letter: str) -> SpectralRecord:
    x = np.linspace(2200.0, 2205.0, 6)
    y = np.linspace(10.0, 12.0, 6)
    return SpectralRecord(
        filepath=filepath,
        datetime=datetime.now(),
        voltage=0.0,
        suffix=0,
        spot_folder=spot_folder,
        spot_letter=spot_letter,
        wavenumbers=x,
        intensities=y,
        metadata={},
    )


def _trend_fit_result(filepath: str, voltage: float, center_cm1: float) -> FitResult:
    return FitResult(
        filepath=filepath,
        region_id="region-cn",
        region_bounds_cm1=(2218.0, 2252.0),
        model_family="pseudo_voigt",
        components=(
            PeakComponentFit(
                component_id="component-0-candidate-1",
                candidate_id="candidate-1",
                height=100.0,
                center_cm1=center_cm1,
                sigma_cm1=2.0,
                eta=0.5,
                asymmetry=None,
                fwhm_cm1=4.0,
                standard_errors=(),
            ),
        ),
        parameter_order=(),
        covariance=None,
        success=True,
        error=None,
        voltage=voltage,
        is_voltage_applied=True,
    )


def test_component_linearity_requires_three_distinct_voltage_levels() -> None:
    from sers_core.analysis import summarize_group

    summary = summarize_group(
        [
            _trend_fit_result("one", 0.0, 2230.0),
            _trend_fit_result("two", 1.0, 2231.0),
        ]
    )

    linearity = summary["components"]["component-0-candidate-1"]["linearity"]
    assert linearity == {
        "status": "insufficient_distinct_voltage_levels",
        "sample_count": 2,
        "distinct_voltage_level_count": 2,
    }


def test_component_linearity_reports_counts_with_a_supported_trend() -> None:
    from sers_core.analysis import summarize_group

    summary = summarize_group(
        [
            _trend_fit_result("one", 0.0, 2230.0),
            _trend_fit_result("two", 1.0, 2231.0),
            _trend_fit_result("three", 2.0, 2232.0),
        ]
    )

    linearity = summary["components"]["component-0-candidate-1"]["linearity"]
    assert linearity["sample_count"] == 3
    assert linearity["distinct_voltage_level_count"] == 3
    assert linearity["r2"] == 1.0


def test_constant_centers_do_not_report_perfect_linearity() -> None:
    from sers_core.analysis import _center_trend_diagnostic, summarize_group

    voltages = np.asarray([0.0, 1.0, 2.0])
    centers = np.full(3, 2230.0)
    summary = summarize_group([
        _trend_fit_result(str(index), voltage, center)
        for index, (voltage, center) in enumerate(zip(voltages, centers))
    ])
    linearity = summary["components"]["component-0-candidate-1"]["linearity"]
    diagnostic = _center_trend_diagnostic(voltages, centers, None, None)
    assert np.isnan(linearity["r2"])
    assert np.isnan(diagnostic["r2"])
    assert linearity["slope"] == pytest.approx(0.0, abs=1e-10)
    assert linearity["rank"] == 2


def test_linearity_exposes_numerically_rank_deficient_voltages() -> None:
    from sers_core.analysis import summarize_group

    summary = summarize_group([
        _trend_fit_result(str(index), 1e16 + 2.0 * index, 2230.0 + index)
        for index in range(3)
    ])
    linearity = summary["components"]["component-0-candidate-1"]["linearity"]
    assert linearity["distinct_voltage_level_count"] == 3
    assert linearity["rank"] < 2
    assert np.isnan(linearity["slope"])
    assert np.isnan(linearity["r2"])


def test_weighted_linearity_needs_two_effective_voltage_levels() -> None:
    from sers_core.analysis import _linear_fit_with_scores

    scores = _linear_fit_with_scores(
        np.asarray([0.0, 1.0, 2.0]),
        np.asarray([2230.0, 2231.0, 2232.0]),
        weights=np.asarray([0.0, 0.0, 1.0]),
    )
    assert scores["rank"] == 1
    assert np.isnan(scores["slope"])
    assert np.isnan(scores["r2"])


def test_loader_potential_states_feed_only_three_applied_levels_to_regression(tmp_path: Path) -> None:
    from sers_core.analysis import summarize_group
    from sers_core.io import load_spectral_data
    from sers_core.nir_publication_protocol import read_protocol_json
    from sers_core.nir_publication_protocol_fields import mapping
    from sers_core.pipeline import _with_staged_record_metadata
    from sers_core.types import canonical_json_bytes

    filenames = (
        "unknown.asc",
        "mixed OCV 0_25V.asc",
        "sample OCV.asc",
        "sample -1V.asc",
        "sample 0V.asc",
        "sample +1V.asc",
    )
    for filename in filenames:
        _ = (tmp_path / filename).write_text("2200 1\n2201 2\n", encoding="utf-8")
    records = load_spectral_data(str(tmp_path)).require_complete().records
    fits = [
        _with_staged_record_metadata(
            _trend_fit_result(record.filepath, record.voltage, 2230.0 + record.voltage),
            record,
        )
        for record in records
    ]

    summary_path = tmp_path / "summary.json"
    _ = summary_path.write_bytes(canonical_json_bytes(summarize_group(fits)))
    summary, _ = read_protocol_json(summary_path, "summary")
    components = mapping(summary["components"], "summary.components")
    component = mapping(components["component-0-candidate-1"], "summary.component")
    linearity = mapping(component["linearity"], "summary.linearity")

    assert linearity["sample_count"] == 3
    assert linearity["distinct_voltage_level_count"] == 3
    assert linearity["r2"] == 1.0
    assert {
        Path(fit.filepath).name: (fit.voltage_label, fit.is_voltage_applied)
        for fit in fits
    } == {
        "unknown.asc": ("unknown", False),
        "mixed OCV 0_25V.asc": ("ambiguous", False),
        "sample OCV.asc": ("OCV", False),
        "sample -1V.asc": ("-1.00V", True),
        "sample 0V.asc": ("0.00V", True),
        "sample +1V.asc": ("1.00V", True),
    }


def test_staged_plan_consumer_refuses_every_changed_loader_identity(tmp_path: Path) -> None:
    from copy import deepcopy
    from sers_core.candidate_discovery import record_content_digests
    from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
    from sers_core.io import load_spectral_data
    from sers_core.pipeline import _validate_staged_record_identity
    from sers_core.types import CandidateSet

    profile = built_in_acquisition_profile()
    cases = (
        ("tokenless.asc", (0.0, 0, "none", "OCV", False), True),
        ("mixed OCV 0_10V.asc", (0.0, 0, "ocv", "OCV", False), True),
        ("different 0_10V 0_20V.asc", (0.1, 0, "applied", "0.10V", True), True),
        ("suffix -0_10V1 -0_10V2.asc", (-0.1, 1, "applied", "-0.10V", True), True),
        ("repeat -0_10V2 -0.10V2.asc", (-0.1, 2, "applied", "-0.10V", True), False),
    )
    for filename, _, _ in cases:
        _ = (tmp_path / filename).write_text("2200 1\n2201 2\n", encoding="utf-8")
    records = {Path(record.filepath).name: record for record in load_spectral_data(str(tmp_path)).records}

    for filename, baseline, stale in cases:
        current = records[filename]
        value, suffix, kind, label, applied = baseline
        old_metadata = deepcopy(current.metadata)
        old_metadata.update(
            voltage_kind=kind,
            voltage_label=label,
            voltage_type="V" if applied else "OCV",
            is_voltage_applied=applied,
        )
        old_metadata.pop("potential_tokens")
        old = replace(current, voltage=value, suffix=suffix, metadata=old_metadata)
        plan = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=profile,
            candidates=CandidateSet(
                search_range_cm1=profile.region_search.search_range_cm1,
                candidates=(),
                config=profile.discovery,
                record_ids=(current.filepath,),
                record_digests=record_content_digests([old]),
            ),
        )
        if stale:
            with pytest.raises(ValueError, match="candidate evidence"):
                _validate_staged_record_identity([current], plan)
        else:
            _validate_staged_record_identity([current], plan)


_SLOPE_MATRIX_ID = "a" * 64
_SLOPE_INPUT_SHA = "b" * 64
_SLOPE_ASSESSMENT_SHA = "c" * 64
_SLOPE_CHOICE_ID = "pseudo_voigt_1"
_SLOPE_INTERVAL_TYPE = "local-linear correlated-covariance 95% interval"


def _correlated_slope_fixture(
    *,
    spots: tuple[str, ...] = ("A", "B"),
    voltages: tuple[float, ...] = (0.0, 1.0, 2.0),
    covariance_kind: str = "valid",
    break_identity_for_spot: str | None = None,
) -> tuple[list[FitResult], tuple[MatrixFitProvenance, ...], np.ndarray | None]:
    rows: list[tuple[str, float, int]] = [
        (spot, voltage, replicate)
        for voltage in voltages
        for spot in spots
        for replicate in range(2)
    ]
    order = tuple(
        CenterCovarianceOrderEntry(
            _SLOPE_MATRIX_ID,
            spot,
            float(np.float64(voltage)).hex(),
            f"{spot}-{voltage:g}-r{replicate}",
            "candidate-1",
            "component-1",
        )
        for spot, voltage, replicate in rows
    )
    size = len(order)
    covariance: np.ndarray | None
    if covariance_kind == "missing":
        covariance = None
    elif covariance_kind == "rank_deficient":
        covariance = np.ones((size, size), dtype=float)
    elif covariance_kind == "ill_conditioned":
        covariance = np.diag(np.geomspace(1.0, 1.0e-13, size))
    else:
        diagonal = np.linspace(0.35, 1.45, size)
        shared = np.linspace(0.08, 0.23, size)
        covariance = np.diag(diagonal) + np.outer(shared, shared)

    center_covariance = (
        None
        if covariance is None
        else CenterCovariance(
            covariance,
            order,
            "winning_full_native_grid_weighted_jacobian",
            "dense",
            (
                float(np.linalg.cond(covariance))
                if np.isfinite(np.linalg.cond(covariance))
                else 1.0e12
            ),
        )
    )
    objective_row_ids = tuple(
        (
            entry.matrix_id,
            entry.spot_id,
            entry.voltage_hex,
            entry.record_id,
        )
        for entry in order
    )
    provenance = MatrixFitProvenance(
        matrix_id=_SLOPE_MATRIX_ID,
        matrix_input_sha256=_SLOPE_INPUT_SHA,
        assessment_input_sha256=_SLOPE_ASSESSMENT_SHA,
        choice_id=_SLOPE_CHOICE_ID,
        fit_status="fit_success",
        decision_status="recommended",
        objective_row_ids=objective_row_ids,
        center_covariance=center_covariance,
        covariance_method=None if center_covariance is None else "dense",
        covariance_source=(
            None
            if center_covariance is None
            else "winning_full_native_grid_weighted_jacobian"
        ),
        used_all_active_native_points=True,
        center_covariance_axis_ids=(
            () if center_covariance is None else center_covariance.scalar_identity
        ),
    )
    fits: list[FitResult] = []
    for row_index, (spot, voltage, replicate) in enumerate(rows):
        slope = 2.5 if spot == "A" else -1.25
        intercept = 20.0 if spot == "A" else 35.0
        replicate_shift = (0.45, -0.20)[replicate]
        candidate_id = (
            None
            if break_identity_for_spot == spot and replicate == 0 and voltage == voltages[0]
            else "candidate-1"
        )
        fits.append(
            FitResult(
                filepath=order[row_index].record_id,
                region_id="region-1",
                region_bounds_cm1=(2200.0, 2260.0),
                model_family="pseudo_voigt",
                components=(
                    PeakComponentFit(
                        component_id="component-1",
                        candidate_id=candidate_id,
                        height=100.0,
                        center_cm1=intercept + slope * voltage + replicate_shift,
                        sigma_cm1=2.0,
                        eta=0.5,
                        asymmetry=None,
                        fwhm_cm1=4.0,
                        standard_errors=(),
                    ),
                ),
                parameter_order=(),
                covariance=None,
                success=True,
                error=None,
                voltage=voltage,
                is_voltage_applied=True,
                spot_folder=f"SPOT {spot}",
                spot_letter=spot,
                fit_strategy="global_voltage_set",
                global_fit_id=_SLOPE_MATRIX_ID,
            )
        )
    return fits, (provenance,), covariance


def _reference_correlated_slopes(
    fits: list[FitResult], covariance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centers = np.asarray([fit.components[0].center_cm1 for fit in fits], dtype=float)
    groups: list[np.ndarray] = []
    for spot in ("A", "B"):
        for voltage in (0.0, 1.0, 2.0):
            groups.append(
                np.asarray(
                    [
                        index
                        for index, fit in enumerate(fits)
                        if fit.spot_letter == spot and fit.voltage == voltage
                    ],
                    dtype=int,
                )
            )
    transform = np.zeros((len(groups), len(fits)), dtype=float)
    for group_index, indices in enumerate(groups):
        ones = np.ones(indices.size, dtype=float)
        solved = np.linalg.solve(covariance[np.ix_(indices, indices)], ones)
        transform[group_index, indices] = solved / float(ones @ solved)
    collapsed = transform @ centers
    cell_covariance = transform @ covariance @ transform.T
    maps: list[np.ndarray] = []
    slopes: list[float] = []
    for indices in (np.arange(0, 3), np.arange(3, 6)):
        design = np.column_stack((np.ones(3), np.asarray((0.0, 1.0, 2.0))))
        covariance_slice = cell_covariance[np.ix_(indices, indices)]
        solved_design = np.linalg.solve(covariance_slice, design)
        coefficient_covariance = np.linalg.solve(design.T @ solved_design, np.eye(2))
        linear_map = coefficient_covariance @ solved_design.T
        slopes.append(float((linear_map @ collapsed[indices])[1]))
        row = np.zeros(6, dtype=float)
        row[indices] = linear_map[1]
        maps.append(row)
    slope_map = np.asarray(maps, dtype=float)
    slope_covariance = slope_map @ cell_covariance @ slope_map.T
    return collapsed, np.asarray(slopes), slope_covariance, transform


def test_same_voltage_replicates_collapse_by_full_gls_covariance() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, covariance = _correlated_slope_fixture()
    assert covariance is not None
    collapsed, expected_slopes, _expected_covariance, transform = _reference_correlated_slopes(
        fits, covariance
    )
    arithmetic_first = np.mean([fits[0].components[0].center_cm1, fits[1].components[0].center_cm1])
    assert not np.isclose(collapsed[0], arithmetic_first)
    assert not np.allclose(transform[0, :2], (0.5, 0.5))

    spot_slopes, _slope_covariance, _aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )

    np.testing.assert_allclose(
        [item.slope for item in spot_slopes], expected_slopes, rtol=1e-10, atol=1e-12
    )


def test_spot_slope_uses_full_center_covariance_not_diagonal_wls() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, covariance = _correlated_slope_fixture()
    assert covariance is not None
    _collapsed, expected_slopes, _expected_covariance, _transform = _reference_correlated_slopes(
        fits, covariance
    )
    diagonal_provenance = replace(
        provenance[0],
        center_covariance=CenterCovariance(
            np.diag(np.diag(covariance)),
            provenance[0].center_covariance.order,
            "winning_full_native_grid_weighted_jacobian",
            "dense",
            float(np.linalg.cond(np.diag(np.diag(covariance)))),
        ),
    )
    diagonal_provenance = replace(
        diagonal_provenance,
        center_covariance_axis_ids=diagonal_provenance.center_covariance.scalar_identity,
    )
    diagonal_slopes, _diagonal_covariance, _ = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, (diagonal_provenance,)
    )
    spot_slopes, _slope_covariance, _ = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )

    np.testing.assert_allclose(
        [item.slope for item in spot_slopes], expected_slopes, rtol=1e-10, atol=1e-12
    )
    assert not np.allclose(
        [item.slope for item in spot_slopes],
        [item.slope for item in diagonal_slopes],
        rtol=1e-10,
        atol=1e-12,
    )


def test_slope_diagnostics_preserve_inference_and_exact_correlated_gls_line() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, covariance = _correlated_slope_fixture()
    assert covariance is not None
    fits = [
        replace(
            fit,
            components=(replace(fit.components[0], center_cm1=fit.components[0].center_cm1 + 0.8),),
        )
        if fit.spot_letter == "A" and fit.voltage == 1.0 else fit
        for fit in fits
    ]
    baseline = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )
    diagnostics: dict = {}
    actual = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance,
        diagnostic_collector=diagnostics,
    )
    assert actual[0] == baseline[0]
    assert actual[2] == baseline[2]
    assert actual[1] is not None and baseline[1] is not None
    assert actual[1].scalar_identity == baseline[1].scalar_identity
    np.testing.assert_array_equal(actual[1].values, baseline[1].values)
    assert set(diagnostics) == {spot.identity for spot in actual[0]}

    collapsed, _, _, transform = _reference_correlated_slopes(fits, covariance)
    collapsed_covariance = transform @ covariance @ transform.T
    voltages = np.asarray((0.0, 1.0, 2.0))
    design = np.column_stack((np.ones(3), voltages))
    for spot_index, spot in enumerate(actual[0]):
        indices = np.arange(spot_index * 3, (spot_index + 1) * 3)
        centers = collapsed[indices]
        cell_covariance = collapsed_covariance[np.ix_(indices, indices)]
        cholesky = np.linalg.cholesky(cell_covariance)
        coefficients = np.linalg.lstsq(
            np.linalg.solve(cholesky, design),
            np.linalg.solve(cholesky, centers), rcond=None,
        )[0]
        predicted = design @ coefficients
        residuals = centers - predicted
        whitened_residuals = np.linalg.solve(cholesky, residuals)
        diagnostic = diagnostics[spot.identity]
        assert diagnostic["method"] == "correlated_gls"
        assert diagnostic["intercept"] == pytest.approx(coefficients[0], rel=1e-10, abs=1e-12)
        assert diagnostic["slope"] == spot.slope
        np.testing.assert_allclose(diagnostic["predicted"], predicted, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(diagnostic["residuals"], residuals, rtol=1e-10, atol=1e-12)
        assert diagnostic["rmse"] == pytest.approx(np.sqrt(np.mean(residuals ** 2)), abs=1e-12)
        assert diagnostic["trend_q_per_dof"] == pytest.approx(
            whitened_residuals @ whitened_residuals / (len(voltages) - 2), abs=1e-12
        )
        assert diagnostic["r2"] == pytest.approx(
            1.0 - np.sum(residuals ** 2) / np.sum((centers - np.mean(centers)) ** 2),
            abs=1e-12,
        )


def test_slope_diagnostics_use_covariance_collapsed_replicates_and_center_errors() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, covariance = _correlated_slope_fixture()
    assert covariance is not None
    collapsed, _, _, transform = _reference_correlated_slopes(fits, covariance)
    collapsed_covariance = transform @ covariance @ transform.T
    diagnostics: dict = {}
    spots, _, _ = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance,
        diagnostic_collector=diagnostics,
    )
    for spot_index, spot in enumerate(spots):
        indices = np.arange(spot_index * 3, (spot_index + 1) * 3)
        diagnostic = diagnostics[spot.identity]
        np.testing.assert_array_equal(diagnostic["voltages"], (0.0, 1.0, 2.0))
        np.testing.assert_allclose(diagnostic["centers"], collapsed[indices], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            diagnostic["center_standard_errors"],
            np.sqrt(np.diag(collapsed_covariance)[indices]), rtol=1e-10, atol=1e-12,
        )
        assert len(diagnostic["centers"]) == spot.voltage_count == 3
    first_arithmetic_center = np.mean([fit.components[0].center_cm1 for fit in fits[:2]])
    assert not np.isclose(diagnostics[spots[0].identity]["centers"][0], first_arithmetic_center)


@pytest.mark.parametrize("covariance_kind", ("missing", "rank_deficient", "ill_conditioned"))
def test_slope_diagnostics_fallback_has_no_covariance_errors_or_trend_chi_square(
    covariance_kind: str,
) -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, _ = _correlated_slope_fixture(covariance_kind=covariance_kind)
    baseline = compute_correlated_slope_inference("region-1", _SLOPE_CHOICE_ID, fits, provenance)
    diagnostics: dict = {}
    actual = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance,
        diagnostic_collector=diagnostics,
    )
    assert actual == baseline
    for spot in actual[0]:
        diagnostic = diagnostics[spot.identity]
        voltages = np.asarray((0.0, 1.0, 2.0))
        centers = np.asarray([
            np.mean([
                fit.components[0].center_cm1 for fit in fits
                if fit.spot_letter == spot.spot_id and fit.voltage == voltage
            ])
            for voltage in voltages
        ])
        design = np.column_stack((np.ones(3), voltages))
        coefficients = np.linalg.lstsq(design, centers, rcond=None)[0]
        assert diagnostic["method"] == "descriptive_ols"
        assert diagnostic["center_standard_errors"] is None
        assert diagnostic["trend_q_per_dof"] is None
        assert diagnostic["intercept"] == pytest.approx(coefficients[0], abs=1e-12)
        assert diagnostic["slope"] == spot.slope
        np.testing.assert_allclose(diagnostic["centers"], centers, atol=1e-12)
        np.testing.assert_allclose(diagnostic["predicted"], design @ coefficients, atol=1e-12)


def test_cross_spot_slope_covariance_propagates_shared_fit_correlation() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, covariance = _correlated_slope_fixture()
    assert covariance is not None
    _collapsed, _slopes, expected_covariance, _transform = _reference_correlated_slopes(
        fits, covariance
    )
    spot_slopes, slope_covariance, _aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )

    assert slope_covariance is not None
    assert tuple(item.identity for item in slope_covariance.order) == tuple(
        item.identity for item in spot_slopes
    )
    np.testing.assert_allclose(
        slope_covariance.values, expected_covariance, rtol=1e-10, atol=1e-12
    )
    assert abs(float(slope_covariance.values[0, 1])) > 1e-12


def test_aggregate_slope_uses_correlated_gls_not_pooled_centers() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, covariance = _correlated_slope_fixture()
    assert covariance is not None
    _collapsed, expected_slopes, expected_covariance, _transform = _reference_correlated_slopes(
        fits, covariance
    )
    ones = np.ones(2, dtype=float)
    solved = np.linalg.solve(expected_covariance, ones)
    expected_mean = float((solved @ expected_slopes) / (ones @ solved))
    expected_se = float(np.sqrt(1.0 / (ones @ solved)))
    pooled_raw = np.polyfit(
        np.asarray([fit.voltage for fit in fits]),
        np.asarray([fit.components[0].center_cm1 for fit in fits]),
        1,
    )[0]
    _spots, _covariance, aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )
    aggregate = aggregates[0]

    assert aggregate.status == "aggregate_slope_available"
    assert aggregate.method == "correlated_gls_spot_slopes"
    np.testing.assert_allclose(aggregate.mean_slope, expected_mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(aggregate.standard_error, expected_se, rtol=1e-10, atol=1e-12)
    assert not np.isclose(aggregate.mean_slope, pooled_raw)
    assert aggregate.between_spot_sd == pytest.approx(
        float(np.std(expected_slopes, ddof=1)), rel=1e-10, abs=1e-12
    )


def test_aggregate_slope_diagonal_covariance_reduces_to_inverse_variance() -> None:
    from sers_core.analysis import aggregate_spot_slopes
    from sers_core.types import SlopeCovariance, SlopeCovarianceOrderEntry, SpotSlopeResult

    order = tuple(
        SlopeCovarianceOrderEntry(
            "region-1", _SLOPE_MATRIX_ID, _SLOPE_CHOICE_ID, "candidate-1", "component-1", spot
        )
        for spot in ("A", "B")
    )
    variances = np.asarray((0.25, 1.0))
    slopes = tuple(
        SpotSlopeResult(
            *entry.identity,
            status="slope_included",
            method="correlated_gls",
            voltage_count=3,
            slope=value,
            standard_error=float(np.sqrt(variance)),
            interval_95=(value - 1.959963984540054 * np.sqrt(variance), value + 1.959963984540054 * np.sqrt(variance)),
            interval_type=_SLOPE_INTERVAL_TYPE,
        )
        for entry, value, variance in zip(order, (2.0, 5.0), variances)
    )
    covariance = SlopeCovariance(
        np.diag(variances), order, "center_covariance_gls_propagation", _SLOPE_INTERVAL_TYPE
    )

    aggregate = aggregate_spot_slopes(slopes, covariance)[0]
    weights = 1.0 / variances
    np.testing.assert_allclose(aggregate.mean_slope, np.average((2.0, 5.0), weights=weights), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(aggregate.standard_error, np.sqrt(1.0 / np.sum(weights)), rtol=1e-10, atol=1e-12)


def test_aggregate_slope_zero_valid_spots_is_explicitly_unavailable() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, _ = _correlated_slope_fixture(voltages=(0.0, 1.0))
    spots, covariance, aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )

    assert covariance is None
    assert all(item.status == "slope_ineligible_insufficient_voltage" for item in spots)
    assert aggregates[0].status == "aggregate_slope_unavailable_no_valid_spots"
    assert aggregates[0].valid_spot_count == 0
    assert aggregates[0].total_spot_count == 2


def test_aggregate_slope_one_valid_spot_is_labeled_single_spot() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, _ = _correlated_slope_fixture(spots=("A",))
    spots, covariance, aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )

    assert len(spots) == 1
    assert covariance is not None
    aggregate = aggregates[0]
    assert aggregate.status == "aggregate_slope_single_spot"
    assert aggregate.mean_slope == pytest.approx(spots[0].slope, rel=1e-10, abs=1e-12)
    assert aggregate.standard_error == pytest.approx(spots[0].standard_error, rel=1e-10, abs=1e-12)
    assert aggregate.between_spot_sd is None


@pytest.mark.parametrize("covariance_kind", ("missing", "rank_deficient", "ill_conditioned"))
def test_uncertainty_fails_closed_when_covariance_is_missing_rank_deficient_or_ill_conditioned(
    covariance_kind: str,
) -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, _ = _correlated_slope_fixture(covariance_kind=covariance_kind)
    spots, covariance, aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )

    assert covariance is None
    assert all(item.status == "slope_ci_unavailable" for item in spots)
    assert all(item.method == "descriptive_ols" for item in spots)
    assert all(item.standard_error is None and item.interval_95 is None for item in spots)
    assert aggregates[0].status == "aggregate_slope_ci_unavailable"
    assert aggregates[0].uncertainty_unavailable_reason == "correlated_covariance_unavailable"


def test_slope_ineligibility_covers_two_voltages_identity_and_unavailable_covariance() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    two_voltage_fits, two_voltage_provenance, _ = _correlated_slope_fixture(
        voltages=(0.0, 1.0)
    )
    two_voltage, _, _ = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, two_voltage_fits, two_voltage_provenance
    )
    broken_fits, broken_provenance, _ = _correlated_slope_fixture(
        break_identity_for_spot="A"
    )
    broken, _, _ = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, broken_fits, broken_provenance
    )
    missing_fits, missing_provenance, _ = _correlated_slope_fixture(
        covariance_kind="missing"
    )
    unavailable, _, _ = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, missing_fits, missing_provenance
    )

    assert {item.status for item in two_voltage} == {"slope_ineligible_insufficient_voltage"}
    assert next(item for item in broken if item.spot_id == "A").status == "slope_ineligible_candidate_identity"
    assert {item.status for item in unavailable} == {"slope_ci_unavailable"}


def test_invalid_spot_identity_does_not_poison_disjoint_valid_spot() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, _ = _correlated_slope_fixture(break_identity_for_spot="A")

    spots, covariance, aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, fits, provenance
    )

    assert next(item for item in spots if item.spot_id == "A").status == (
        "slope_ineligible_candidate_identity"
    )
    valid_spot = next(item for item in spots if item.spot_id == "B")
    assert valid_spot.status == "slope_included"
    assert valid_spot.slope == pytest.approx(-1.25, rel=0.1)
    assert covariance is not None
    assert tuple(item.spot_id for item in covariance.order) == ("B",)
    assert aggregates[0].status == "aggregate_slope_single_spot"
    assert (aggregates[0].valid_spot_count, aggregates[0].total_spot_count) == (1, 2)


def test_invalid_candidate_axis_does_not_poison_valid_candidate_slopes() -> None:
    from sers_core.analysis import compute_correlated_slope_inference

    fits, provenance, covariance = _correlated_slope_fixture()
    assert covariance is not None
    base_order = provenance[0].center_covariance.order
    dual_order = tuple(
        CenterCovarianceOrderEntry(
            entry.matrix_id,
            entry.spot_id,
            entry.voltage_hex,
            entry.record_id,
            candidate_id,
            component_id,
        )
        for entry in base_order
        for candidate_id, component_id in (
            ("candidate-good", "component-good"),
            ("candidate-bad", "component-bad"),
        )
    )
    dual_covariance = np.diag(np.linspace(0.4, 1.4, len(dual_order)))
    dual_center_covariance = CenterCovariance(
        dual_covariance,
        dual_order,
        "winning_full_native_grid_weighted_jacobian",
        "dense",
        float(np.linalg.cond(dual_covariance)),
    )
    dual_provenance = replace(
        provenance[0],
        center_covariance=dual_center_covariance,
        center_covariance_axis_ids=dual_center_covariance.scalar_identity,
    )
    invalid_record_id = base_order[0].record_id
    dual_fits = [
        replace(
            fit,
            components=(
                replace(
                    fit.components[0],
                    candidate_id="candidate-good",
                    component_id="component-good",
                ),
                replace(
                    fit.components[0],
                    candidate_id=(
                        None if fit.filepath == invalid_record_id else "candidate-bad"
                    ),
                    component_id="component-bad",
                    center_cm1=fit.components[0].center_cm1 + 40.0,
                ),
            ),
        )
        for fit in fits
    ]

    spots, slope_covariance, aggregates = compute_correlated_slope_inference(
        "region-1", _SLOPE_CHOICE_ID, dual_fits, (dual_provenance,)
    )

    good_spots = [item for item in spots if item.candidate_id == "candidate-good"]
    assert [item.status for item in good_spots] == ["slope_included", "slope_included"]
    assert slope_covariance is not None
    assert sum(
        item.candidate_id == "candidate-good" for item in slope_covariance.order
    ) == 2
    good_aggregate = next(
        item for item in aggregates if item.candidate_id == "candidate-good"
    )
    assert good_aggregate.status == "aggregate_slope_available"
    assert (good_aggregate.valid_spot_count, good_aggregate.total_spot_count) == (2, 2)


if __name__ == "__main__":
    unittest.main()


def _staged_config(
    profile,
    *,
    despike_enabled: bool = False,
    spectrum_normalization: str = "minmax",
):
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256

    return AnalysisConfig(
        base_dir="/tmp/staged-analysis",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        fit_attempts=2,
        refinement_iterations=1,
        despike_enabled=despike_enabled,
        spectrum_normalization=spectrum_normalization,
        verbose=False,
    )


def _canonical_staged_provenance(config) -> dict[str, object]:
    from sers_core.preprocess import full_range_preprocessing_provenance

    return {
        **full_range_preprocessing_provenance(config),
        "profile_id": config.acquisition_profile.profile_id,
        "profile_sha256": config.acquisition_profile_sha256,
        "profile_source_kind": config.profile_source_kind,
        "profile_base_id": config.profile_base_id,
        "fitting": {
            "assessment_fit_attempts": config.assessment_fit_attempts,
            "assessment_fit_maxfev": config.assessment_fit_maxfev,
            "assessment_fit_tolerance": config.assessment_fit_tolerance,
            "fit_attempts": config.fit_attempts,
            "fit_maxfev": config.fit_maxfev,
            "random_seed": config.random_seed,
            "likelihood": "estimated_noise_gaussian",
        },
    }


def _staged_records(
    *,
    centers: tuple[float, ...] = (2224.0,),
    count: int = 1,
) -> list[SpectralRecord]:
    x = np.linspace(2180.0, 2280.0, 301)
    records: list[SpectralRecord] = []
    for index in range(count):
        y = 40.0 + 0.08 * (x - x[0]) + 0.5 * np.sin((x - x[0]) / 2.0)
        for component_index, center in enumerate(centers):
            y = y + pseudo_voigt(
                x,
                180.0 - component_index * 25.0,
                center + 0.05 * index,
                2.7,
                0.4,
            )
        records.append(
            SpectralRecord(
                filepath=f"/tmp/staged-analysis/record-{index}.asc",
                datetime=datetime(2026, 1, 1, 12, 0, index),
                voltage=float(index),
                suffix=index,
                spot_folder="SPOT A1",
                spot_letter="A",
                wavenumbers=x.copy(),
                intensities=y.copy(),
                metadata={"is_voltage_applied": True},
            )
        )
    return records


def _candidate_set(profile, records: list[SpectralRecord], centers: tuple[float, ...]):
    from sers_core.candidate_discovery import record_content_digests
    from sers_core.types import CandidateSet, PeakCandidate, PeakObservation

    observations = tuple(
        PeakObservation(
            record_id=record.filepath,
            sample_index=int(np.searchsorted(record.wavenumbers, center)),
            center_cm1=center,
            prominence=150.0,
            width_cm1=6.0,
            left_base_cm1=center - 4.0,
            right_base_cm1=center + 4.0,
            plateau_width_cm1=None,
        )
        for center in centers
        for record in records
    )
    candidates = tuple(
        PeakCandidate(
            candidate_id=f"candidate-{index + 1}",
            center_cm1=center,
            prominence=150.0,
            width_cm1=6.0,
            support_record_count=len(records),
            total_record_count=len(records),
            support_fraction=1.0,
            observations=tuple(
                item for item in observations if item.center_cm1 == center
            ),
        )
        for index, center in enumerate(centers)
    )
    return CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=candidates,
        config=profile.discovery,
        record_ids=tuple(record.filepath for record in records),
        record_digests=record_content_digests(records),
    )


def _model_assessments(
    *,
    component_count: int,
    eligible: bool = True,
    fit_status: FitStatus | None = None,
):
    from sers_core.types import ModelAssessment, ModelChoice, ResidualDiagnostics

    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
        ModelChoice("pseudo_voigt", 2),
        ModelChoice("asymmetric_pseudo_voigt", 2),
    )
    diagnostics = ResidualDiagnostics(
        mean_standardized=0.0,
        std_standardized=1.0,
        lag1_autocorrelation=0.0,
        max_abs_standardized=1.0,
        unresolved_peak_count=0,
    )
    return tuple(
        ModelAssessment(
            choice=choice,
            record_count=1,
            n_points=120,
            n_parameters=(5 if choice.family == "asymmetric_pseudo_voigt" else 4)
            * choice.component_count,
            neg2_log_likelihood=100.0 + index,
            aic=110.0 + index,
            aicc=112.0 + index,
            bic=114.0 + index,
            covariance_condition=10.0,
            eligible=eligible and choice.component_count == component_count,
            rejection_reasons=()
            if eligible and choice.component_count == component_count
            else ("test_ineligible",),
            residuals=(diagnostics,),
            fit_status=(
                fit_status
                if eligible and choice.component_count == component_count
                else None
            ),
        )
        for index, choice in enumerate(choices)
    )


def _selected_region(
    region_id: str,
    bounds_cm1: tuple[float, float],
    candidate_ids: tuple[str, ...],
):
    from sers_core.types import SelectedRegion

    return SelectedRegion(
        region_id=region_id,
        bounds_cm1=bounds_cm1,
        candidate_ids=candidate_ids,
        selection_origin="cli_plan",
        rationale="Synthetic staged pipeline test region.",
    )


def _resolved_plan(
    profile,
    candidate_set,
    regions,
    counts: tuple[int, ...],
    *,
    records,
    config=None,
):
    from sers_core.config import build_analysis_plan_draft, resolve_analysis_plan
    from sers_core import pipeline
    from sers_core.fitters import build_region_assessment_scope
    from sers_core.types import (
        ComponentRecommendation,
        FinalRegionDecision,
        MatrixFitProvenance,
        ModelChoice,
    )

    effective_config = _staged_config(profile) if config is None else config
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=profile,
        candidates=candidate_set,
        selected_regions=tuple(regions),
        preprocessing_provenance=_canonical_staged_provenance(effective_config),
    )
    working_records = pipeline._prepare_staged_working_records(
        list(records),
        effective_config,
        profile,
        cancel_check=None,
    )
    region_inputs = pipeline._build_staged_region_inputs(
        working_records,
        selected,
        pipeline.ProjectBaselineProvider(),
        cancel_check=None,
    )
    records_by_id = {record.filepath: record for record in working_records}
    recommendations = tuple(
        _resolved_recommendation(
            region,
            count,
            profile,
            region_inputs[region.region_id],
            records_by_id,
            effective_config,
        )
        for region, count in zip(regions, counts, strict=True)
    )
    decisions = tuple(
        FinalRegionDecision(
            region_id=region.region_id,
            choice=ModelChoice("pseudo_voigt", count),
            origin="cli_plan",
            override_reason=None,
            decided_by="test",
            decided_at="2026-01-01T00:00:00Z",
        )
        for region, count in zip(regions, counts, strict=True)
    )
    return resolve_analysis_plan(
        build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=profile,
            candidates=candidate_set,
            selected_regions=tuple(regions),
            recommendations=recommendations,
            partial_decisions=decisions,
            preprocessing_provenance=_canonical_staged_provenance(effective_config),
        )
    )


def _resolved_recommendation(
    region,
    count,
    profile,
    region_input,
    records_by_id,
    config,
):
    from sers_core.fitters import build_region_assessment_scope
    from sers_core.types import ComponentRecommendation, MatrixFitProvenance, ModelChoice

    _matrices, eligible_matrices, assessment_hash = build_region_assessment_scope(
        region,
        region_input,
        profile,
        records_by_id,
        random_seed=config.random_seed,
        fit_attempts=config.assessment_fit_attempts,
        fit_tolerance=config.assessment_fit_tolerance,
        fit_maxfev=config.assessment_fit_maxfev,
    )
    choice = ModelChoice("pseudo_voigt", count)
    choice_id = f"{choice.family}_{choice.component_count}"
    matrix_provenance = tuple(
        MatrixFitProvenance(
            matrix_id=matrix.matrix_id,
            matrix_input_sha256=matrix.matrix_input_sha256,
            assessment_input_sha256=assessment_hash,
            choice_id=choice_id,
            fit_status="fit_success",
            decision_status="recommended",
            objective_row_ids=tuple(
                row.identity
                for row in matrix.rows
                if row.row_status in ("included_global", "duplicate_replicate")
            ),
            center_covariance=None,
            covariance_method=None,
            covariance_source=None,
            used_all_active_native_points=True,
        )
        for matrix in eligible_matrices
    )
    assessments = tuple(
        replace(assessment, matrix_fit_provenance=matrix_provenance)
        if assessment.choice == choice
        else assessment
        for assessment in _model_assessments(
            component_count=count,
            fit_status="fit_success",
        )
        if assessment.choice.component_count <= len(region.candidate_ids)
    )
    return ComponentRecommendation(
        region_id=region.region_id,
        status="recommended",
        recommendation=choice,
        assessments=assessments,
        rationale="Synthetic unambiguous recommendation.",
        assessment_input_sha256=assessment_hash,
    )


class StagedAnalysisPipelineTests(unittest.TestCase):
    def test_staged_baseline_review_returns_before_provider_or_discovery(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            BaselineSpec,
            build_analysis_plan_draft,
            built_in_acquisition_profile,
            derive_acquisition_profile,
            freeze_json_mapping,
        )

        run_staged = pipeline.run_analysis_on_records
        base = built_in_acquisition_profile()
        review_profile = derive_acquisition_profile(
            base,
            discovery=replace(
                base.discovery,
                baseline=BaselineSpec(
                    method="asls",
                    parameters=freeze_json_mapping(
                        {
                            "lam": 1e5,
                            "p": 0.01,
                            "tol": 0.0,
                            "max_iter": 50,
                            "diff_order": 2,
                        }
                    ),
                    context_pad_cm1=25.0,
                    provider="pybaselines",
                    provider_version="1.2.1",
                    irregular_grid_policy="uniform_baseline_interpolation",
                ),
            ),
        )
        review = build_analysis_plan_draft(
            lifecycle="needs_baseline_review",
            acquisition_profile=review_profile,
            preprocessing_provenance={"source": "migration"},
        )

        with patch("sers_core.pipeline.discover_peak_candidates") as discovery:
            result = run_staged(
                _staged_records(),
                _staged_config(review_profile),
                review,
            )

        discovery.assert_not_called()
        self.assertIs(result.draft, review)
        self.assertIsNone(result.plan)
        self.assertEqual(result.draft.lifecycle, "needs_baseline_review")
        self.assertEqual(result.region_results, ())

    def test_staged_plan_replay_rejects_profile_and_scientific_provenance_mismatches_before_preparation(
        self,
    ) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            built_in_acquisition_profile,
            derive_acquisition_profile,
        )

        profile = built_in_acquisition_profile()
        records = _staged_records()
        config = _staged_config(profile)
        candidates = _candidate_set(profile, records, (2224.0,))
        region = _selected_region(
            "region-1",
            (2210.0, 2240.0),
            ("candidate-1",),
        )
        plan = _resolved_plan(
            profile,
            candidates,
            (region,),
            (1,),
            records=records,
            config=config,
        )
        other_profile = derive_acquisition_profile(
            profile,
            discovery=replace(profile.discovery, smoothing_window_cm1=2.0),
        )
        mismatched_configs = (
            ("profile", _staged_config(other_profile)),
            (
                "normalization",
                replace(config, spectrum_normalization="background_match"),
            ),
            ("despike", replace(config, despike_enabled=True)),
            ("fitting", replace(config, fit_attempts=config.fit_attempts + 1)),
        )

        for mismatch, invalid_config in mismatched_configs:
            with self.subTest(mismatch=mismatch), patch(
                "sers_core.pipeline.prepare_despiked_records",
                side_effect=AssertionError("preprocessing must not start"),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "profile|preprocessing",
                ):
                    pipeline.run_analysis_on_records(
                        records,
                        invalid_config,
                        plan,
                    )

    def test_staged_empty_input_is_rejected_and_peakless_uses_review_fallback(self) -> None:
        from sers_core import pipeline
        from sers_core.config import built_in_acquisition_profile

        profile = built_in_acquisition_profile()
        x = np.linspace(2180.0, 2280.0, 301)
        peakless = SpectralRecord(
            filepath="/tmp/staged-analysis/peakless.asc",
            datetime=datetime(2026, 1, 1),
            voltage=0.0,
            suffix=0,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x,
            intensities=np.linspace(1.0, 2.0, x.size),
            metadata={},
        )

        with self.assertRaisesRegex(ValueError, "readable spectral record"):
            pipeline.run_analysis_on_records([], _staged_config(profile))

        result = pipeline.run_analysis_on_records(
            [peakless],
            _staged_config(profile),
        )

        self.assertIsNone(result.plan)
        self.assertEqual(result.draft.lifecycle, "discovered")
        self.assertEqual(result.draft.candidates.candidates, ())
        self.assertEqual(len(result.draft.suggested_regions), 1)
        fallback = result.draft.suggested_regions[0]
        self.assertEqual(fallback.candidate_ids, ())
        self.assertEqual(
            fallback.bounds_cm1,
            (2200.0, 2280.0),
        )
        self.assertEqual(result.region_results, ())

    def test_staged_discovery_without_plan_returns_a_non_executable_draft(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            build_analysis_plan_draft,
            built_in_acquisition_profile,
        )

        run_staged = pipeline.run_analysis_on_records
        profile = built_in_acquisition_profile()
        records = _staged_records()
        inputs = (
            None,
            build_analysis_plan_draft(
                lifecycle="needs_discovery",
                acquisition_profile=profile,
                preprocessing_provenance=_canonical_staged_provenance(
                    _staged_config(profile)
                ),
            ),
        )

        for plan in inputs:
            with self.subTest(plan_lifecycle=None if plan is None else plan.lifecycle):
                result = run_staged(records, _staged_config(profile), plan)

            self.assertIsNone(result.plan)
            self.assertIsNotNone(result.draft)
            assert result.draft is not None
            self.assertEqual(result.draft.lifecycle, "discovered")
            self.assertIsNotNone(result.draft.candidates)
            self.assertEqual(result.draft.recommendations, ())
            self.assertEqual(result.draft.partial_decisions, ())
            self.assertEqual(result.region_results, ())

    def test_staged_discovered_draft_exposes_automatic_suggested_regions(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            build_analysis_plan_draft,
            built_in_acquisition_profile,
        )

        run_staged = pipeline.run_analysis_on_records
        profile = built_in_acquisition_profile()
        records = _staged_records()
        discovered = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=profile,
            candidates=_candidate_set(profile, records, (2224.0,)),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(profile)
            ),
        )

        result = run_staged(records, _staged_config(profile), discovered)

        self.assertIsNone(result.plan)
        self.assertEqual(result.draft.lifecycle, "discovered")
        self.assertEqual(len(result.draft.suggested_regions), 1)
        suggested = result.draft.suggested_regions[0]
        self.assertEqual(suggested.selection_origin, "automatic")
        self.assertEqual(suggested.candidate_ids, ("candidate-1",))
        self.assertEqual(result.region_results, ())

    def test_staged_regions_selected_assesses_exactly_two_selected_peak_alternatives(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            build_analysis_plan_draft,
            built_in_acquisition_profile,
            derive_acquisition_profile,
        )

        run_staged = pipeline.run_analysis_on_records
        base = built_in_acquisition_profile()
        profile = derive_acquisition_profile(
            base,
            region_search=replace(base.region_search, selection_policy="explicit"),
        )
        records = _staged_records()
        candidates = _candidate_set(profile, records, (2224.0,))
        region = _selected_region(
            "region-1",
            (2210.0, 2240.0),
            ("candidate-1",),
        )
        selected = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=(region,),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(profile)
            ),
        )

        result = run_staged(records, _staged_config(profile), selected)

        self.assertIsNone(result.plan)
        self.assertIn(result.draft.lifecycle, {"assessed", "awaiting_decisions"})
        self.assertEqual(len(result.draft.recommendations), 1)
        assessments = result.draft.recommendations[0].assessments
        self.assertEqual(
            tuple(
                (item.choice.family, item.choice.component_count)
                for item in assessments
            ),
            (
                ("pseudo_voigt", 1),
                ("asymmetric_pseudo_voigt", 1),
            ),
        )
        self.assertEqual(result.region_results, ())

    def test_staged_automatic_policy_promotes_every_recommended_region(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            BaselineSpec,
            build_analysis_plan_draft,
            built_in_acquisition_profile,
            derive_acquisition_profile,
            freeze_json_mapping,
        )
        from sers_core.fitters import build_region_assessment_scope
        from sers_core.types import ComponentRecommendation, ModelChoice

        run_staged = pipeline.run_analysis_on_records
        base = built_in_acquisition_profile()
        profile = derive_acquisition_profile(
            base,
            discovery=replace(
                base.discovery,
                baseline=BaselineSpec(
                    method="endpoint",
                    parameters=freeze_json_mapping({}),
                    context_pad_cm1=25.0,
                    provider="project_endpoint",
                    provider_version="project-endpoint/v1",
                    irregular_grid_policy="uniform_baseline_interpolation",
                ),
            ),
        )
        records = _staged_records()
        candidates = _candidate_set(profile, records, (2224.0,))
        region = _selected_region(
            "region-1",
            (2210.0, 2240.0),
            ("candidate-1",),
        )
        selected = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=(region,),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(profile)
            ),
        )
        recommendation = replace(
            _resolved_plan(
                profile,
                candidates,
                (region,),
                (1,),
                records=records,
            ).recommendations[0],
            rationale="Unambiguous synthetic evidence.",
        )
        progress: list[tuple[str, int, int]] = []

        with patch(
            "sers_core.pipeline.assess_region_models",
            return_value=recommendation,
        ):
            result = run_staged(
                records,
                _staged_config(profile),
                selected,
                progress_callback=lambda stage, completed, total: progress.append(
                    (stage, completed, total)
                ),
            )

        self.assertIsNone(result.draft)
        self.assertIsNotNone(result.plan)
        assert result.plan is not None
        self.assertEqual(
            [(item.origin, item.choice.component_count) for item in result.plan.final_decisions],
            [("cli_auto_unambiguous", 1)],
        )
        self.assertEqual(len(result.region_results), 1)
        self.assertEqual(
            [stage for stage, _completed, _total in progress],
            ["prepare", "assess", "final_fit", "finalize"],
        )

    def test_staged_assessment_only_stops_before_decisions_and_final_fits(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            BaselineSpec,
            build_analysis_plan_draft,
            built_in_acquisition_profile,
            derive_acquisition_profile,
            freeze_json_mapping,
        )
        from sers_core.fitters import build_region_assessment_scope
        from sers_core.types import ComponentRecommendation, ModelChoice

        base = built_in_acquisition_profile()
        profile = derive_acquisition_profile(
            base,
            discovery=replace(
                base.discovery,
                baseline=BaselineSpec(
                    method="endpoint",
                    parameters=freeze_json_mapping({}),
                    context_pad_cm1=25.0,
                    provider="project_endpoint",
                    provider_version="project-endpoint/v1",
                    irregular_grid_policy="uniform_baseline_interpolation",
                ),
            ),
        )
        records = _staged_records()
        candidates = _candidate_set(profile, records, (2224.0,))
        region = _selected_region(
            "region-1",
            (2210.0, 2240.0),
            ("candidate-1",),
        )
        selected = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=(region,),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(profile)
            ),
        )

        for status, expected_lifecycle in (
            ("recommended", "assessed"),
            ("ambiguous", "awaiting_decisions"),
        ):
            with self.subTest(status=status):
                recommendation = replace(
                    _resolved_plan(
                        profile,
                        candidates,
                        (region,),
                        (1,),
                        records=records,
                    ).recommendations[0],
                    status=status,
                    rationale=f"{status} synthetic evidence.",
                )
                progress: list[tuple[str, int, int]] = []
                with (
                    patch(
                        "sers_core.pipeline.assess_region_models",
                        return_value=recommendation,
                    ),
                    patch("sers_core.pipeline._run_staged_final_fits") as final_fits,
                ):
                    result = pipeline.run_analysis_on_records(
                        records,
                        _staged_config(profile),
                        selected,
                        assessment_only=True,
                        progress_callback=lambda stage, completed, total: progress.append(
                            (stage, completed, total)
                        ),
                    )

                final_fits.assert_not_called()
                self.assertIsNone(result.plan)
                self.assertEqual(result.draft.lifecycle, expected_lifecycle)
                self.assertEqual(result.draft.partial_decisions, ())
                self.assertEqual(len(result.draft.recommendations[0].assessments), 2)
                self.assertEqual(result.region_results, ())
                self.assertEqual(
                    [stage for stage, _completed, _total in progress],
                    ["prepare", "assess"],
                )

    def test_staged_assessment_only_preserves_existing_partial_decisions(self) -> None:
        from sers_core import pipeline
        from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
        from sers_core.types import (
            ComponentRecommendation,
            FinalRegionDecision,
            ModelChoice,
        )

        profile = built_in_acquisition_profile()
        records = _staged_records()
        candidates = _candidate_set(profile, records, (2224.0, 2240.0))
        regions = (
            _selected_region("region-1", (2205.0, 2230.0), ("candidate-1",)),
            _selected_region("region-2", (2230.0, 2255.0), ("candidate-2",)),
        )
        recommendations = tuple(
            replace(
                _resolved_plan(
                    profile,
                    candidates,
                    (region,),
                    (1,),
                    records=records,
                ).recommendations[0],
                status=status,
                rationale=rationale,
            )
            for region, status, rationale in (
                (regions[0], "recommended", "Recommended synthetic evidence."),
                (regions[1], "ambiguous", "Ambiguous synthetic evidence."),
            )
        )
        partial = FinalRegionDecision(
            region_id="region-1",
            choice=ModelChoice("pseudo_voigt", 1),
            origin="analyst_accept",
            override_reason=None,
            decided_by="test",
            decided_at=None,
        )
        awaiting = build_analysis_plan_draft(
            lifecycle="awaiting_decisions",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=regions,
            recommendations=recommendations,
            partial_decisions=(partial,),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(profile)
            ),
        )

        result = pipeline.run_analysis_on_records(
            records,
            _staged_config(profile),
            awaiting,
            assessment_only=True,
        )

        self.assertIs(result.draft, awaiting)
        self.assertEqual(result.draft.partial_decisions, (partial,))
        self.assertIsNone(result.plan)
        self.assertEqual(result.region_results, ())

    def test_staged_resolved_plan_replays_each_component_count_without_rediscovery(self) -> None:
        from sers_core import pipeline
        from sers_core.config import built_in_acquisition_profile

        run_staged = pipeline.run_analysis_on_records
        profile = built_in_acquisition_profile()

        for count, centers, bounds, candidate_ids in (
            (1, (2224.0,), (2210.0, 2240.0), ("candidate-1",)),
            (
                2,
                (2220.0, 2228.0),
                (2208.0, 2240.0),
                ("candidate-1", "candidate-2"),
            ),
        ):
            with self.subTest(component_count=count):
                records = _staged_records(centers=centers)
                candidates = _candidate_set(profile, records, centers)
                region = _selected_region("region-1", bounds, candidate_ids)
                plan = _resolved_plan(
                    profile,
                    candidates,
                    (region,),
                    (count,),
                    records=records,
                )

                with patch("sers_core.pipeline.discover_peak_candidates") as discovery:
                    result = run_staged(records, _staged_config(profile), plan)

                discovery.assert_not_called()
                self.assertIsNone(result.draft)
                self.assertIs(result.plan, plan)
                self.assertEqual(len(result.region_results), 1)
                fits = result.region_results[0].fits
                self.assertEqual(
                    {(fit.filepath, fit.region_id) for fit in fits},
                    {(records[0].filepath, "region-1")},
                )
                self.assertTrue(all(fit.success for fit in fits))
                self.assertEqual([len(fit.components) for fit in fits], [count])

    def test_staged_mixed_regions_are_isolated_by_filepath_and_region_id(self) -> None:
        from sers_core import pipeline
        from sers_core.config import built_in_acquisition_profile

        run_staged = pipeline.run_analysis_on_records
        profile = built_in_acquisition_profile()
        records = _staged_records(centers=(2215.0, 2245.0, 2253.0), count=2)
        candidates = _candidate_set(profile, records, (2215.0, 2245.0, 2253.0))
        regions = (
            _selected_region(
                "region-one",
                (2202.0, 2228.0),
                ("candidate-1",),
            ),
            _selected_region(
                "region-two",
                (2234.0, 2264.0),
                ("candidate-2", "candidate-3"),
            ),
        )
        plan = _resolved_plan(profile, candidates, regions, (1, 2), records=records)

        result = run_staged(records, _staged_config(profile), plan)

        self.assertEqual([item.region.region_id for item in result.region_results], ["region-one", "region-two"])
        self.assertEqual(
            {
                (fit.filepath, fit.region_id)
                for region_result in result.region_results
                for fit in region_result.fits
            },
            {
                (record.filepath, region.region_id)
                for record in records
                for region in regions
            },
        )
        self.assertEqual(
            [
                (item.final_decision.choice.component_count, item.summaries["all"]["All"]["fit_count"])
                for item in result.region_results
            ],
            [(1, len(records)), (2, len(records))],
        )

    def test_staged_ambiguity_no_eligible_and_hash_tampering_remain_non_executable(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            BaselineSpec,
            build_analysis_plan_draft,
            built_in_acquisition_profile,
            derive_acquisition_profile,
            freeze_json_mapping,
        )
        from sers_core.fitters import build_region_assessment_scope
        from sers_core.types import ComponentRecommendation, ModelChoice

        run_staged = pipeline.run_analysis_on_records
        base = built_in_acquisition_profile()
        profile = derive_acquisition_profile(
            base,
            discovery=replace(
                base.discovery,
                baseline=BaselineSpec(
                    method="endpoint",
                    parameters=freeze_json_mapping({}),
                    context_pad_cm1=25.0,
                    provider="project_endpoint",
                    provider_version="project-endpoint/v1",
                    irregular_grid_policy="uniform_baseline_interpolation",
                ),
            ),
        )
        records = _staged_records()
        candidates = _candidate_set(profile, records, (2224.0,))
        region = _selected_region(
            "region-1",
            (2210.0, 2240.0),
            ("candidate-1",),
        )
        selected = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=(region,),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(profile)
            ),
        )
        for (
            expected_status,
            expected_lifecycle,
            eligible,
            recommendation_choice,
            rationale,
        ) in (
            (
                "ambiguous",
                "awaiting_decisions",
                True,
                ModelChoice("pseudo_voigt", 1),
                "Synthetic ambiguity.",
            ),
            (
                "no_eligible_model",
                "assessed",
                False,
                None,
                "Synthetic no-eligible evidence.",
            ),
        ):
            def assess(_inputs, region, _profile, **_kwargs):
                (
                    _matrices,
                    _eligible_matrices,
                    assessment_hash,
                ) = build_region_assessment_scope(
                    region,
                    _inputs,
                    _profile,
                    _kwargs["records_by_id"],
                    random_seed=_kwargs["random_seed"],
                    fit_attempts=_kwargs["fit_attempts"],
                    fit_tolerance=_kwargs["fit_tolerance"],
                    fit_maxfev=_kwargs["fit_maxfev"],
                )
                return ComponentRecommendation(
                    region_id=region.region_id,
                    status=expected_status,
                    recommendation=recommendation_choice,
                    assessments=tuple(
                        assessment
                        for assessment in _model_assessments(
                            component_count=1,
                            eligible=eligible,
                            fit_status="fit_success" if eligible else None,
                        )
                        if assessment.choice.component_count == 1
                    ),
                    rationale=rationale,
                    assessment_input_sha256=assessment_hash,
                )

            with self.subTest(status=expected_status), patch(
                "sers_core.pipeline.assess_region_models",
                side_effect=assess,
            ):
                result = run_staged(records, _staged_config(profile), selected)
            self.assertIsNone(result.plan)
            self.assertEqual(result.draft.lifecycle, expected_lifecycle)
            self.assertEqual(result.draft.recommendations[0].status, expected_status)
            self.assertEqual(result.region_results, ())

        tampered = replace(
            _resolved_plan(profile, candidates, (region,), (1,), records=records),
            content_sha256="0" * 64,
        )
        with patch("sers_core.pipeline.discover_peak_candidates") as discovery:
            with self.assertRaisesRegex(ValueError, "sha256"):
                run_staged(records, _staged_config(profile), tampered)
        discovery.assert_not_called()

    def test_staged_final_fit_reuses_the_unsmoothed_assessment_arrays(self) -> None:
        from sers_core import pipeline
        from sers_core.config import (
            build_analysis_plan_draft,
            built_in_acquisition_profile,
            derive_acquisition_profile,
        )

        run_staged = pipeline.run_analysis_on_records
        base = built_in_acquisition_profile()
        explicit_profile = derive_acquisition_profile(
            base,
            region_search=replace(base.region_search, selection_policy="explicit"),
        )
        records = _staged_records(count=3)
        candidates = _candidate_set(explicit_profile, records, (2224.0,))
        region = _selected_region(
            "region-1",
            (2210.0, 2240.0),
            ("candidate-1",),
        )
        selected = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=explicit_profile,
            candidates=candidates,
            selected_regions=(region,),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(explicit_profile)
            ),
        )
        resolved = _resolved_plan(
            explicit_profile,
            candidates,
            (region,),
            (1,),
            records=records,
        )
        assessment_inputs = []
        final_inputs = []
        original_fit_matrix = pipeline.StagedRegionFitter.fit_voltage_matrix
        original_fit = pipeline.StagedRegionFitter.fit_voltage_sets

        def capture_matrix(
            fitter,
            matrix,
            inputs,
            choice,
            *,
            assessment_input_sha256=None,
            expected_selected_choice_id=None,
            assessment_matrices=None,
            decision_status="ambiguous",
            cancel_check=None,
        ):
            assessment_inputs.append((choice, inputs))
            return original_fit_matrix(
                fitter,
                matrix,
                inputs,
                choice,
                assessment_input_sha256=assessment_input_sha256,
                expected_selected_choice_id=expected_selected_choice_id,
                assessment_matrices=assessment_matrices,
                decision_status=decision_status,
                cancel_check=cancel_check,
            )

        def capture_final(
            fitter,
            inputs,
            choice,
            records_by_id,
            *,
            assessment=None,
            assessment_input_sha256=None,
            decision_status="ambiguous",
            cancel_check=None,
        ):
            final_inputs.append(inputs)
            return original_fit(
                fitter,
                inputs,
                choice,
                records_by_id,
                assessment=assessment,
                assessment_input_sha256=assessment_input_sha256,
                decision_status=decision_status,
                cancel_check=cancel_check,
            )

        with patch.object(
            pipeline.StagedRegionFitter,
            "fit_voltage_matrix",
            side_effect=capture_matrix,
            autospec=True,
        ):
            assessed = run_staged(records, _staged_config(explicit_profile), selected)
        self.assertIsNone(assessed.plan)
        self.assertEqual(
            [choice for choice, _inputs in assessment_inputs],
            [
                assessment.choice
                for assessment in assessed.draft.recommendations[0].assessments
            ],
        )

        with patch.object(
            pipeline.StagedRegionFitter,
            "fit_voltage_sets",
            side_effect=capture_final,
            autospec=True,
        ):
            result = run_staged(records, _staged_config(explicit_profile), resolved)

        self.assertIsNone(result.draft)
        self.assertEqual(len(final_inputs), 1)
        assessed_input = assessment_inputs[0][1]
        for _choice, alternative_input in assessment_inputs[1:]:
            for expected, actual in zip(
                assessed_input.corrected_y_values,
                alternative_input.corrected_y_values,
                strict=True,
            ):
                np.testing.assert_array_equal(actual, expected)
        for expected, actual in zip(
            assessed_input.x_values,
            final_inputs[0].x_values,
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)
        for expected, actual in zip(
            assessed_input.corrected_y_values,
            final_inputs[0].corrected_y_values,
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)
        for x_values, fit_mask in zip(
            final_inputs[0].x_values,
            final_inputs[0].fit_masks,
            strict=True,
        ):
            assert np.all(x_values[fit_mask] >= region.bounds_cm1[0])
            assert np.all(x_values[fit_mask] <= region.bounds_cm1[1])
            assert np.any(~fit_mask)
        self.assertFalse(
            np.array_equal(
                final_inputs[0].corrected_y_values[0][1:-1],
                (
                    final_inputs[0].corrected_y_values[0][:-2]
                    + final_inputs[0].corrected_y_values[0][1:-1]
                    + final_inputs[0].corrected_y_values[0][2:]
                )
                / 3.0,
            )
        )

    def test_staged_preserves_raw_records_and_preprocesses_before_discovery(self) -> None:
        from sers_core import pipeline
        from sers_core.config import built_in_acquisition_profile

        run_staged = pipeline.run_analysis_on_records
        profile = built_in_acquisition_profile()
        records = _staged_records()
        raw_x = [record.wavenumbers.copy() for record in records]
        raw_y = [record.intensities.copy() for record in records]
        events: list[str] = []
        original_despike = pipeline.prepare_despiked_records
        original_normalize = pipeline.prepare_full_range_record
        original_discover = pipeline.discover_peak_candidates

        def capture_despike(*args, **kwargs):
            events.append("despike")
            return original_despike(*args, **kwargs)

        def capture_normalize(*args, **kwargs):
            events.append("normalization")
            return original_normalize(*args, **kwargs)

        def capture_discovery(*args, **kwargs):
            events.append("discovery")
            return original_discover(*args, **kwargs)

        with (
            patch(
                "sers_core.pipeline.prepare_despiked_records",
                side_effect=capture_despike,
            ),
            patch(
                "sers_core.pipeline.prepare_full_range_record",
                side_effect=capture_normalize,
            ),
            patch(
                "sers_core.pipeline.discover_peak_candidates",
                side_effect=capture_discovery,
            ),
        ):
            result = run_staged(
                records,
                _staged_config(profile, despike_enabled=True, spectrum_normalization="none"),
            )

        self.assertEqual(result.draft.lifecycle, "discovered")
        for record, expected_x, expected_y in zip(records, raw_x, raw_y, strict=True):
            np.testing.assert_array_equal(record.wavenumbers, expected_x)
            np.testing.assert_array_equal(record.intensities, expected_y)
        self.assertLess(events.index("despike"), events.index("discovery"))
        self.assertNotIn("normalization", events)

    def test_staged_cancellation_boundaries_do_not_publish_partial_results(self) -> None:
        from sers_core import candidate_discovery, pipeline
        from sers_core.config import (
            build_analysis_plan_draft,
            built_in_acquisition_profile,
        )
        from sers_core.types import ComponentRecommendation, ModelChoice

        run_staged = pipeline.run_analysis_on_records
        profile = built_in_acquisition_profile()
        records = _staged_records()
        candidates = _candidate_set(profile, records, (2224.0,))
        region = _selected_region(
            "region-1",
            (2210.0, 2240.0),
            ("candidate-1",),
        )
        selected = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=(region,),
            preprocessing_provenance=_canonical_staged_provenance(
                _staged_config(profile)
            ),
        )
        plan = _resolved_plan(profile, candidates, (region,), (1,), records=records)
        recommendation = replace(
            plan.recommendations[0],
            rationale="Synthetic recommendation.",
        )

        with self.subTest(boundary="prepare"), patch(
            "sers_core.pipeline.prepare_despiked_records",
            side_effect=CancelledError(),
        ):
            with self.assertRaises(CancelledError):
                run_staged(records, _staged_config(profile))

        with self.subTest(boundary="provider"), patch.object(
            candidate_discovery.ProjectBaselineProvider,
            "estimate",
            side_effect=CancelledError(),
        ):
            with self.assertRaises(CancelledError):
                run_staged(records, _staged_config(profile))

        original_discover = pipeline.discover_peak_candidates

        def cancel_after_discovery(*args, **kwargs):
            original_discover(*args, **kwargs)
            raise CancelledError()

        with self.subTest(boundary="discovery"), patch(
            "sers_core.pipeline.discover_peak_candidates",
            side_effect=cancel_after_discovery,
        ):
            with self.assertRaises(CancelledError):
                run_staged(records, _staged_config(profile))

        with self.subTest(boundary="assessment"), patch(
            "sers_core.pipeline.assess_region_models",
            side_effect=CancelledError(),
        ):
            with self.assertRaises(CancelledError):
                run_staged(records, _staged_config(profile), selected)

        with self.subTest(boundary="final_fit"), patch(
            "sers_core.pipeline.assess_region_models",
            return_value=recommendation,
        ), patch.object(
            pipeline.StagedRegionFitter,
            "fit_voltage_sets",
            side_effect=CancelledError(),
            autospec=True,
        ):
            with self.assertRaises(CancelledError):
                run_staged(records, _staged_config(profile), selected)

        with self.subTest(boundary="finalization"), patch(
            "sers_core.pipeline.build_summaries",
            side_effect=CancelledError(),
        ):
            with self.assertRaises(CancelledError):
                run_staged(records, _staged_config(profile), plan)

    def test_migrated_v1_v2_drafts_reach_pipeline_with_config_aligned_provenance(
        self,
    ) -> None:
        from sers_core import pipeline
        from sers_core.config import AnalysisConfig, acquisition_profile_sha256
        from sers_core.scenarios import migrate_legacy_workspace_to_staged_draft
        from sers_core.types import CandidateSet

        records = _staged_records()
        for schema_version in (1, 2):
            with self.subTest(schema_version=schema_version):
                draft = migrate_legacy_workspace_to_staged_draft(
                    {
                        "schema_version": schema_version,
                        "background_method": "endpoint",
                        "use_als": False,
                        "peak_mode": "auto",
                        "roi_mode": "fixed",
                        "roi_start": 2210.0,
                        "roi_end": 2250.0,
                        "search_start": 2200.0,
                        "search_end": 2280.0,
                        "normalization": "minmax",
                        "despike_enabled": False,
                        "fit_maxfev": 6000,
                        "fit_attempts": 2,
                        "refinement_iterations": 1,
                        "random_seed": 0,
                        "io_workers": 1,
                    }
                )
                config = AnalysisConfig(
                    base_dir="/tmp/migrated",
                    acquisition_profile=draft.acquisition_profile,
                    acquisition_profile_sha256=acquisition_profile_sha256(
                        draft.acquisition_profile
                    ),
                    profile_source_kind="workspace",
                    profile_base_id="nir-cn-v1",
                    fit_maxfev=6000,
                    fit_attempts=2,
                    refinement_iterations=1,
                    spectrum_normalization="minmax",
                    despike_enabled=False,
                    despike_max_width_cm1=1.0,
                    random_seed=0,
                    io_workers=1,
                )
                candidates = CandidateSet(
                    search_range_cm1=draft.acquisition_profile.region_search.search_range_cm1,
                    candidates=(),
                    config=draft.acquisition_profile.discovery,
                    record_ids=tuple(record.filepath for record in records),
                )

                with (
                    patch(
                        "sers_core.pipeline._prepare_staged_working_records",
                        return_value=records,
                    ),
                    patch(
                        "sers_core.pipeline.discover_peak_candidates",
                        return_value=candidates,
                    ),
                ):
                    result = pipeline.run_analysis_on_records(records, config, draft)

                self.assertIsNotNone(result.draft)
                self.assertEqual(result.draft.lifecycle, "discovered")

    def test_migrated_fixed_region_and_requested_count_wait_for_eligible_assessment(
        self,
    ) -> None:
        from sers_core import pipeline
        from sers_core.config import AnalysisConfig, acquisition_profile_sha256
        from sers_core.scenarios import migrate_legacy_workspace_to_staged_draft
        from sers_core.types import ComponentRecommendation, ModelChoice

        records = _staged_records()
        draft = migrate_legacy_workspace_to_staged_draft(
            {
                "schema_version": 2,
                "background_method": "endpoint",
                "use_als": False,
                "peak_mode": "dual",
                "roi_mode": "fixed",
                "roi_start": 2210.0,
                "roi_end": 2250.0,
                "search_start": 2200.0,
                "search_end": 2280.0,
                "normalization": "minmax",
                "despike_enabled": False,
                "fit_maxfev": 6000,
                "fit_attempts": 2,
                "refinement_iterations": 1,
                "random_seed": 0,
                "io_workers": 1,
            }
        )
        config = AnalysisConfig(
            base_dir="/tmp/migrated",
            acquisition_profile=draft.acquisition_profile,
            acquisition_profile_sha256=acquisition_profile_sha256(
                draft.acquisition_profile
            ),
            profile_source_kind="workspace",
            profile_base_id="nir-cn-v1",
            fit_maxfev=6000,
            fit_attempts=2,
            refinement_iterations=1,
            spectrum_normalization="minmax",
            despike_enabled=False,
            despike_max_width_cm1=1.0,
            random_seed=0,
            io_workers=1,
        )
        candidates = _candidate_set(
            draft.acquisition_profile,
            records,
            (2224.0, 2240.0),
        )

        def finish(_raw, _working, _config, plan, **_kwargs):
            return AnalysisResult(
                records=tuple(_working), raw_records=tuple(_raw),
                draft=None, plan=plan, diagnostics={},
                region_results=tuple(
                    RegionAnalysisResult(region, recommendation, decision, (), {})
                    for region, recommendation, decision in zip(
                        plan.selected_regions, plan.recommendations,
                        plan.final_decisions, strict=True,
                    )
                ),
            )

        def assess(_inputs, region, _profile, **_kwargs):
            from sers_core.fitters import build_region_assessment_scope

            (
                _matrices,
                eligible_matrices,
                assessment_hash,
            ) = build_region_assessment_scope(
                region,
                _inputs,
                _profile,
                _kwargs["records_by_id"],
                random_seed=_kwargs["random_seed"],
                fit_attempts=_kwargs["fit_attempts"],
                fit_tolerance=_kwargs["fit_tolerance"],
                fit_maxfev=_kwargs["fit_maxfev"],
            )
            choice = ModelChoice("pseudo_voigt", 2)
            choice_id = f"{choice.family}_{choice.component_count}"
            matrix_provenance = tuple(
                MatrixFitProvenance(
                    matrix_id=matrix.matrix_id,
                    matrix_input_sha256=matrix.matrix_input_sha256,
                    assessment_input_sha256=assessment_hash,
                    choice_id=choice_id,
                    fit_status="fit_success",
                    decision_status="recommended",
                    objective_row_ids=tuple(
                        row.identity
                        for row in matrix.rows
                        if row.row_status
                        in ("included_global", "duplicate_replicate")
                    ),
                    center_covariance=None,
                    covariance_method=None,
                    covariance_source=None,
                    used_all_active_native_points=True,
                )
                for matrix in eligible_matrices
            )
            assessments = tuple(
                replace(assessment, matrix_fit_provenance=matrix_provenance)
                if assessment.choice == choice
                else assessment
                for assessment in _model_assessments(
                    component_count=2,
                    fit_status="fit_success",
                )
                if assessment.choice.component_count == 2
            )
            return ComponentRecommendation(
                region_id=region.region_id,
                status="recommended",
                recommendation=choice,
                assessments=assessments,
                rationale="The migrated dual alternative is eligible.",
                assessment_input_sha256=assessment_hash,
            )

        with (
            patch(
                "sers_core.pipeline._prepare_staged_working_records",
                return_value=records,
            ),
            patch(
                "sers_core.pipeline.discover_peak_candidates",
                return_value=candidates,
            ),
            patch(
                "sers_core.pipeline.assess_region_models",
                side_effect=assess,
            ),
            patch(
                "sers_core.pipeline._run_staged_final_fits",
                side_effect=finish,
            ),
        ):
            discovered = pipeline.run_analysis_on_records(records, config, draft)
            assert discovered.draft is not None
            result = pipeline.run_analysis_on_records(
                records,
                config,
                discovered.draft,
            )

        assert result.plan is not None
        assert result.plan.selected_regions[0].bounds_cm1 == (2210.0, 2250.0)
        assert result.plan.final_decisions[0].choice == ModelChoice(
            "pseudo_voigt",
            2,
        )
        assert result.plan.final_decisions[0].origin == "migrated"

    def test_migrated_fixed_roi_with_zero_candidates_reaches_no_eligible_assessment(
        self,
    ) -> None:
        from sers_core import pipeline
        from sers_core.config import AnalysisConfig, acquisition_profile_sha256
        from sers_core.scenarios import migrate_legacy_workspace_to_staged_draft
        from sers_core.types import CandidateSet, ComponentRecommendation

        records = _staged_records()
        draft = migrate_legacy_workspace_to_staged_draft(
            {
                "schema_version": 2,
                "background_method": "endpoint",
                "use_als": False,
                "peak_mode": "single",
                "roi_mode": "fixed",
                "roi_start": 2210.0,
                "roi_end": 2250.0,
                "search_start": 2200.0,
                "search_end": 2280.0,
                "normalization": "minmax",
                "fit_maxfev": 6000,
                "fit_attempts": 2,
                "refinement_iterations": 1,
                "random_seed": 0,
                "io_workers": 1,
            }
        )
        config = AnalysisConfig(
            base_dir="/tmp/migrated-empty",
            acquisition_profile=draft.acquisition_profile,
            acquisition_profile_sha256=acquisition_profile_sha256(
                draft.acquisition_profile
            ),
            profile_source_kind="workspace",
            profile_base_id="nir-cn-v1",
            fit_maxfev=6000,
            fit_attempts=2,
            refinement_iterations=1,
            spectrum_normalization="minmax",
            despike_enabled=False,
            despike_max_width_cm1=1.0,
            random_seed=0,
            io_workers=1,
        )
        candidates = CandidateSet(
            search_range_cm1=draft.acquisition_profile.region_search.search_range_cm1,
            candidates=(),
            config=draft.acquisition_profile.discovery,
            record_ids=tuple(record.filepath for record in records),
        )

        def assess(_inputs, region, _profile, **_kwargs):
            return ComponentRecommendation(
                region_id=region.region_id,
                status="no_eligible_model",
                recommendation=None,
                assessments=_model_assessments(
                    component_count=1,
                    eligible=False,
                ),
                rationale="No eligible model is available for the migrated region.",
            )

        with (
            patch(
                "sers_core.pipeline._prepare_staged_working_records",
                return_value=records,
            ),
            patch(
                "sers_core.pipeline.discover_peak_candidates",
                return_value=candidates,
            ),
            patch(
                "sers_core.pipeline.assess_region_models",
                side_effect=assess,
            ),
        ):
            selected = pipeline.run_analysis_on_records(records, config, draft)
            assert selected.draft is not None
            assert selected.draft.lifecycle == "regions_selected"
            formal = pipeline.run_analysis_on_records(
                records,
                config,
                selected.draft,
                assessment_only=True,
            )

        assert formal.plan is None
        assert formal.draft is not None
        assert formal.draft.lifecycle == "assessed"
        assert formal.draft.selected_regions[0].bounds_cm1 == (2210.0, 2250.0)
        assert formal.draft.selected_regions[0].candidate_ids == ()
        assert formal.draft.selected_regions[0].selection_origin == "migrated"
        assert formal.draft.recommendations[0].status == "no_eligible_model"
