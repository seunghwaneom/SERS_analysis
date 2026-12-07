"""Per-SPOT projections preserve missingness, native grids and component ranks."""

from dataclasses import replace

import numpy as np
import pytest

from sers_core.multicohort_types import CohortEntry
from sers_core.multicohort_summary import (
    _summarize_region, capture_projection_inputs, project_comparison_inputs,
    region_window_values, shape_voltage_rows, summarize_cohort,
)
from sers_core.types import (
    AnalysisResult, FitResult, ModelChoice, PeakComponentFit, RegionAnalysisResult,
    ResolvedAnalysisPlan, SelectedRegion, SpotSlopeResult,
)
from test_staged_plan import decision, recommendation


def _fit(record_id: str, voltage: float, height: float = 1.0, *, spot_folder: str = "") -> FitResult:
    x = np.linspace(2200, 2280, 81)
    y = height * np.exp(-((x - 2240 - voltage) / 8) ** 2)
    return FitResult(
        record_id, "region", (2200.0, 2280.0), "pseudo_voigt",
        (PeakComponentFit("z", "z", height, 2240 + voltage, 8, 0.5, None, 16, ()),),
        (), None, True, None, voltage=voltage, spot_letter="A",
        x_corrected=x, y_corrected=y, fit_mask=np.ones(x.size, dtype=bool),
        x_roi=x, y_roi=y, fitted_y=y.copy(), fit_strategy="global_voltage_set", spot_folder=spot_folder,
    )


def _region(
    fits: list[FitResult], slopes: tuple[SpotSlopeResult, ...] = (), count: int = 1,
) -> RegionAnalysisResult:
    choice = ModelChoice("pseudo_voigt", count)
    return RegionAnalysisResult(
        region=SelectedRegion("region", (2200.0, 2280.0), ("z",), "automatic", "Synthetic selected region"),
        recommendation=recommendation("region", choice=choice),
        final_decision=decision("region", choice),
        fits=tuple(fits), summaries={}, spot_slopes=slopes,
    )


def _slope(component_id: str, value: float) -> SpotSlopeResult:
    return SpotSlopeResult(
        region_id="region", matrix_id="a" * 64, selected_choice_id="synthetic-choice",
        candidate_id=component_id, component_id=component_id, spot_id="A",
        status="slope_included", method="correlated_gls", voltage_count=3,
        slope=value, standard_error=0.125, interval_95=(value - 0.245, value + 0.245),
        interval_type="local-linear correlated-covariance 95% interval",
    )


def test_two_potentials_have_estimate_but_no_standard_error() -> None:
    spot = _summarize_region(_region([_fit("a", 0), _fit("b", 1)]), "replicate_first").spots[0]
    assert spot.c_slope_ols is not None
    assert spot.c_slope_ols_se is None
    assert spot.c_slope_wls_se is None
    assert spot.c_slope_reason == "fewer_than_three_potentials"


def test_failed_fit_is_unavailable_not_zero() -> None:
    fit = _fit("bad", 0)
    fit.success = False
    spot = _summarize_region(_region([fit]), "replicate_first").spots[0]
    row = spot.observables[0]
    assert (row.c_cm1, row.a, row.a_rel) == (None, None, None)
    assert row.reason == "fit_failed"
    assert spot.rel_a_denominator is None
    assert spot.rel_a_denominator_members == ("bad",)
    assert spot.rel_a_n_valid == 0
    assert spot.shape_reason is not None


@pytest.mark.parametrize("convention", ["replicate_first", "record_mean"])
def test_unequal_replicates_obey_explicit_denominator(convention) -> None:
    fits = [_fit("a", 0, 1), _fit("b", 0, 1), _fit("c", 1, 3), _fit("d", 2, 5)]
    spot = _summarize_region(_region(fits), convention).spots[0]
    assert all(row.a is not None for row in spot.observables)
    areas = np.asarray([row.a for row in spot.observables], dtype=float)
    expected = np.mean([np.mean(areas[:2]), areas[2], areas[3]]) if convention == "replicate_first" else np.mean(areas)
    assert spot.rel_a_denominator == expected
    assert all(row.a_rel is not None for row in spot.observables)
    rel = np.asarray([row.a_rel for row in spot.observables], dtype=float)
    mean = np.mean([np.mean(rel[:2]), rel[2], rel[3]]) if convention == "replicate_first" else np.mean(rel)
    assert mean == pytest.approx(1, abs=1e-12)
    assert spot.rel_a_n_valid == 4


def test_all_components_rank_by_median_center_and_copy_slopes_exactly() -> None:
    fits = [_fit(str(v), v) for v in (0, 1, 2)]
    for fit in fits:
        low = replace(fit.components[0], candidate_id="zz", component_id="zz", center_cm1=2210 + fit.voltage)
        high = replace(fit.components[0], candidate_id="aa", component_id="aa", center_cm1=2260 + fit.voltage)
        fit.components = (high, low)
    slopes = tuple(_slope(key, value) for key, value in (("aa", 3.124), ("zz", -1.117)))
    spot = _summarize_region(_region(fits, slopes, 2), "replicate_first").spots[0]
    assert [row.component_id for row in spot.centre_slopes] == ["zz", "aa"]
    assert [row.rank for row in spot.centre_slopes] == [1, 2]
    copied = spot.centre_slopes[0].slope_cm1_per_v
    assert slopes[1].slope is not None
    assert copied is not None and copied.hex() == slopes[1].slope.hex()
    assert spot.centre_slopes[1].standard_error == slopes[0].standard_error


def test_references_never_enter_applied_quantities() -> None:
    fits = [_fit(str(v), v) for v in (0, 1, 2)]
    baseline = _summarize_region(_region(fits), "replicate_first")
    reference = _fit("ocv", 0, 100000)
    reference.fit_strategy = "individual"
    reference.is_voltage_applied = False
    assert _summarize_region(_region(fits + [reference]), "replicate_first") == baseline


def test_shape_native_grid_mismatch_refused() -> None:
    a, b = _fit("a", 0), _fit("b", 1)
    assert b.x_roi is not None
    b.x_roi = b.x_roi + 0.01
    rows, _scales, reasons = shape_voltage_rows(_region([a, b]))
    assert rows == {}
    assert "no interpolation" in reasons["A"]


def test_nonfinite_native_data_rejected() -> None:
    fit = _fit("nan", 0)
    assert fit.y_corrected is not None
    fit.y_corrected[40] = float("nan")
    with pytest.raises(ValueError):
        region_window_values(fit, (2200, 2280))


def test_shape_is_replicate_first_mean_over_potentials() -> None:
    region = _region([_fit("a", 0), _fit("b", 0), _fit("c", 1, 3)])
    rows, scales, _reasons = shape_voltage_rows(region)
    spot = _summarize_region(region, "replicate_first").spots[0]
    expected = np.mean([rows[(0, "A")][1], rows[(1, "A")][1]], axis=0)
    assert np.array_equal(np.asarray(spot.shape_y), expected)
    assert spot.shape_scale == scales["A"]


def test_matrix_local_component_ids_do_not_increase_component_count() -> None:
    a = [_fit(f"a{v}", v) for v in (0, 1, 2)]
    b = [_fit(f"b{v}", v, spot_folder="SPOTB1") for v in (0, 1, 2)]
    for fit in b:
        fit.spot_letter = "B"
        fit.components = (replace(fit.components[0], component_id="matrix-b-component"),)
    projection = _summarize_region(_region(a + b), "replicate_first")
    assert projection.component_count == 1
    assert [s.centre_slopes[0].rank for s in projection.spots] == [1, 1]


@pytest.mark.parametrize("count", [1, 3])
def test_unassigned_candidates_keep_one_row_per_component_and_withhold_slopes(count) -> None:
    fits = [_fit(str(v), v) for v in (0, 1, 2)]
    for fit in fits:
        fit.components = tuple(replace(
            fit.components[0], candidate_id=None, component_id=f"component-{index}-unassigned",
            center_cm1=2210 + 20 * index + fit.voltage,
        ) for index in range(count))
    slopes = tuple(SpotSlopeResult(
        region_id="region", matrix_id="a" * 64, selected_choice_id="synthetic-choice",
        candidate_id="unassigned", component_id=f"component-{index}-unassigned", spot_id="A",
        status="slope_ineligible_candidate_identity", method="none", voltage_count=3,
        uncertainty_unavailable_reason="candidate_component_identity_unavailable",
    ) for index in range(count))

    projection = _summarize_region(_region(fits, slopes, count), "replicate_first")
    rows = projection.spots[0].centre_slopes
    assert projection.component_count == len(rows) == count
    for index, (row, slope) in enumerate(zip(rows, slopes, strict=True)):
        assert row.rank == index + 1
        assert row.median_center_cm1 == 2211 + 20 * index
        assert (row.candidate_id, row.component_id) == (slope.candidate_id, slope.component_id)
        assert (row.status, row.voltage_count, row.reason) == (
            slope.status, slope.voltage_count, slope.uncertainty_unavailable_reason,
        )
        assert row.slope_cm1_per_v is None and row.standard_error is None


@pytest.mark.parametrize("alias_differs", [False, True])
def test_repeated_spot_matrices_keep_model_count_without_pooling_slopes(alias_differs) -> None:
    fits, slopes = [], []
    for repeat, matrix in enumerate(("a" * 64, "b" * 64), 1):
        keys = ("low", "middle", f"high-{repeat}" if alias_differs else "high")
        for voltage in (0, 1, 2):
            fit = _fit(f"SPOT A{repeat}/{voltage}.asc", voltage, spot_folder=f"SPOT A{repeat}")
            fit.global_fit_id = matrix
            fit.components = tuple(replace(
                fit.components[0], candidate_id=key, component_id=key,
                center_cm1=2210 + 20 * index + voltage,
            ) for index, key in enumerate(keys))
            fits.append(fit)
        slopes.extend(replace(_slope(key, float(repeat + index)), matrix_id=matrix)
                      for index, key in enumerate(keys))
    region = _region(fits, tuple(slopes), 3)
    projection = _summarize_region(region, "replicate_first")
    assert projection.component_count == 3
    assert len(projection.spots) == 1  # A1/A2 remain repeats of physical SPOT A.
    spot = projection.spots[0]
    assert spot.spot_id == "A" and spot.record_count == 6
    assert len(spot.observables) == spot.rel_a_n_valid == 6
    assert spot.c_slope_n == 6
    assert [row.rank for row in spot.centre_slopes] == [1, 2, 3]
    assert [row.median_center_cm1 for row in spot.centre_slopes] == [2211, 2231, 2251]
    for index, row in enumerate(spot.centre_slopes):
        expected = ("candidate_identity_differs_between_matrices" if alias_differs and index == 2
                    else "multiple_matrix_slopes_require_review")
        assert row.reason == expected
        assert row.slope_cm1_per_v is None and row.standard_error is None
    # The source inference retains every separate slope and its uncertainty.
    assert region.spot_slopes == tuple(slopes)
    assert all(slope.status == "slope_included" for slope in region.spot_slopes)


def _resolved_comparison_plan(
    regions: tuple[SelectedRegion, ...], record_ids: tuple[str, ...],
) -> ResolvedAnalysisPlan:
    """A real archived-plan contract, with deterministic synthetic assessments."""
    from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile, resolve_analysis_plan
    from sers_core.types import CandidateSet, PeakCandidate, PeakObservation, SelectedRegion

    profile = built_in_acquisition_profile()
    candidates, selected = [], []
    for region in regions:
        lower, upper = (float(value) for value in region.bounds_cm1)
        center = (lower + upper) / 2
        candidate_id = f"candidate-{region.region_id}"
        candidates.append(PeakCandidate(
            candidate_id, center, 12.0, 4.0, 1, len(record_ids), 1 / len(record_ids),
            (PeakObservation(record_ids[0], 0, center, 12.0, 4.0, lower, upper, None),),
        ))
        selected.append(SelectedRegion(
            region.region_id, (lower, upper), (candidate_id,), "automatic", "Synthetic selected region",
        ))
    return resolve_analysis_plan(build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile,
        candidates=CandidateSet((2200.0, 2280.0), tuple(candidates), profile.discovery, record_ids),
        selected_regions=tuple(selected),
        recommendations=tuple(recommendation(region.region_id) for region in selected),
        partial_decisions=tuple(decision(region.region_id) for region in selected),
    ))


def comparison_fixture(
    item_id: str = "first", bounds: tuple[float, float] = (2200.0, 2280.0),
    molecule: str = "BN EG", metal: str | None = "Au",
) -> tuple[AnalysisResult, CohortEntry]:
    """Finite native per-record data with unequal replicates and an OCV lane."""
    from hashlib import sha256
    from sers_core.types import ProducerAdmissionBinding, SPECTRAL_RECORD_CONTENT_SCHEMA, SpectralRecord

    fits = [_fit(f"{item_id}/{i}.asc", v, h) for i, (v, h) in enumerate(((0, 1), (0, 3), (1, 5), (2, 7)))]
    reference = _fit(f"{item_id}/reference.asc", 0, 100000)
    reference.is_voltage_applied = False
    reference.voltage_label = "OCV"
    reference.fit_strategy = "individual"
    fits.append(reference)
    slope = _slope("z", 1.23456789)
    region = _region(fits, (slope,))
    region.region = replace(region.region, bounds_cm1=bounds)
    records = []
    for fit in fits:
        assert fit.x_corrected is not None and fit.y_corrected is not None
        digest = sha256(fit.filepath.encode()).hexdigest()
        records.append(SpectralRecord(
            fit.filepath, None, fit.voltage, 0, "SPOTA1", "A", fit.x_corrected.copy(), fit.y_corrected.copy(),
            metadata={"is_voltage_applied": fit.is_voltage_applied,
                      "voltage_kind": "applied" if fit.is_voltage_applied else "ocv"},
            admission_binding=ProducerAdmissionBinding(fit.filepath, digest, 0, SPECTRAL_RECORD_CONTENT_SCHEMA, digest),
        ))
    plan = _resolved_comparison_plan((region.region,), tuple(record.filepath for record in records))
    result = AnalysisResult(
        plan=plan,
        draft=None, region_results=(region,), records=tuple(records), raw_records=tuple(records),
        source_records=tuple(records), input_admission=None, diagnostics={},
    )
    entry = CohortEntry(item_id, molecule, metal, "20260804", item_id,
                        tuple(r.filepath for r in records), "automatic")
    return result, entry


def test_keyword_bounds_and_detached_capsule_are_exact_and_preserve_fit_domains():
    import pickle
    from sers_core.band_observables import centroid, band_area
    from sers_core.preprocess import first_difference_mad_sigma
    from sers_core.reference_records import reference_rows

    result, entry = comparison_fixture()
    region = result.region_results[0]
    fit = region.fits[0]
    assert fit.x_corrected is not None and fit.y_corrected is not None and fit.fit_mask is not None
    # Noise outside the new descriptor mask must still enter the conditional SE.
    fit.y_corrected[:20] += np.cos(np.arange(20)) * 0.5
    original = summarize_cohort(result, entry)
    references = reference_rows(result, "region", owner_id=entry.cohort_id)
    inputs = capture_projection_inputs(result, owner_id=entry.cohort_id, projection=original, references=references)
    clone = pickle.loads(pickle.dumps(inputs))
    bounds = (2220.0, 2260.0)
    projected, rows = project_comparison_inputs(clone, ca_bounds_cm1=bounds)
    assert projected is not None
    assert projected == summarize_cohort(result, entry, ca_bounds_cm1=bounds)
    assert rows == reference_rows(result, "region", owner_id=entry.cohort_id, ca_bounds_cm1=bounds)
    assert clone.content_sha256() == inputs.content_sha256()
    captured_y = inputs.regions[0].records[0].y
    assert captured_y is not None
    assert not hasattr(clone, "result") and not captured_y.flags.writeable
    assert projected.regions[0].window_cm1 == bounds
    old, spot = original.regions[0].spots[0], projected.regions[0].spots[0]
    assert (spot.centre_slopes, spot.shape_x_cm1, spot.shape_y, spot.shape_scale) == (
        old.centre_slopes, old.shape_x_cm1, old.shape_y, old.shape_scale,
    )
    assert (projected.plan_sha256, projected.profile_sha256, projected.source_raw_sha256,
            projected.source_record_ids) == (
        original.plan_sha256, original.profile_sha256, original.source_raw_sha256, original.source_record_ids,
    )
    assert region.region.bounds_cm1 == (2200.0, 2280.0)
    assert rows[0].potential_v is None
    assert (rows[0].centre_cm1, rows[0].centre_se_cm1, rows[0].native_x_cm1, rows[0].normalised_y) == (
        references[0].centre_cm1, references[0].centre_se_cm1,
        references[0].native_x_cm1, references[0].normalised_y,
    )
    selected = (fit.x_corrected >= bounds[0]) & (fit.x_corrected <= bounds[1])
    sigma = first_difference_mad_sigma(fit.y_corrected[fit.fit_mask])
    c, a = centroid(fit.x_corrected[selected], fit.y_corrected[selected], sigma), band_area(
        fit.x_corrected[selected], fit.y_corrected[selected], sigma,
    )
    row = spot.observables[0]
    assert (row.c_cm1, row.c_se_cm1, row.a, row.a_se) == (c.value, c.se, a.value, a.se)
    values: list[float] = []
    for observable in spot.observables:
        assert observable.a_rel is not None
        values.append(observable.a_rel)
    assert np.mean([float(np.mean(values[:2])), values[2], values[3]]) == pytest.approx(1, abs=1e-12)
    assert rows[0].a is not None and spot.rel_a_denominator is not None
    assert rows[0].a_rel == rows[0].a / spot.rel_a_denominator
    fit.y_corrected[:] = 1
    assert clone.content_sha256() == inputs.content_sha256()


@pytest.mark.parametrize("defect", ["coverage", "masked", "discarded", "nonfinite"])
def test_shared_window_refuses_unsupported_native_observations(defect):
    result, entry = comparison_fixture()
    original = summarize_cohort(result, entry)
    fit = result.region_results[0].fits[0]
    assert fit.x_corrected is not None and fit.y_corrected is not None and fit.fit_mask is not None
    if defect == "coverage":
        selected = fit.x_corrected >= 2230
    elif defect == "discarded":
        selected = fit.x_corrected != 2240
    else:
        selected = np.ones(fit.x_corrected.size, dtype=bool)
        if defect == "masked":
            fit.fit_mask[40] = False
        else:
            fit.y_corrected[40] = np.nan
    fit.x_corrected, fit.y_corrected, fit.fit_mask = (
        fit.x_corrected[selected], fit.y_corrected[selected], fit.fit_mask[selected],
    )
    if defect == "coverage":
        result.source_records[0].wavenumbers = result.source_records[0].wavenumbers[selected]
    inputs = capture_projection_inputs(result, owner_id=entry.cohort_id, projection=original, references=())
    projected, _ = project_comparison_inputs(inputs, ca_bounds_cm1=(2220, 2260))
    assert projected is not None
    row = projected.regions[0].spots[0].observables[0]
    assert (row.c_cm1, row.c_se_cm1, row.a, row.a_se, row.a_rel) == (None,) * 5
    assert row.reason == "unsupported_native_coverage"


@pytest.mark.parametrize("bounds", [(2220, 2220), (2260, 2220), (2190, 2260), (2220, float("nan"))])
def test_explicit_bounds_are_finite_increasing_and_contained(bounds):
    result, entry = comparison_fixture()
    with pytest.raises(ValueError, match="C/A bounds"):
        summarize_cohort(result, entry, ca_bounds_cm1=bounds)
