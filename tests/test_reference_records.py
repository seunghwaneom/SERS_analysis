from dataclasses import replace
from hashlib import sha256

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core import plotting
from sers_core.band_observables import band_area, centroid
from sers_core.preprocess import first_difference_mad_sigma
from sers_core.reference_records import (
    reference_coverage, reference_peak_repeat_summary, reference_peak_rows, reference_rows,
)
from sers_core.types import (
    ParameterUncertainty, ProducerAdmissionBinding, SPECTRAL_RECORD_CONTENT_SCHEMA, SpectralRecord,
)
from test_plot_quality_rendering import scientific_result


def reference_result(label="OCV"):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    x = np.linspace(2195.0, 2260.0, 261)
    fits = []
    for fit in region.fits:
        y = (2.0 + fit.voltage) * np.exp(-((x - 2218.0 - fit.voltage) / 4.0)**2)
        fits.append(replace(
            fit, components=fit.components[:1], x_corrected=x, y_corrected=y,
            fit_mask=np.ones(x.size, dtype=bool),
        ))
    reference = replace(
        fits[0], filepath="C:/synthetic/A/reference.asc", voltage=0.0,
        voltage_label=label, is_voltage_applied=False, fit_strategy="individual",
        y_corrected=fits[0].y_corrected * 100.0,
    )
    records = []
    for fit in (*fits, reference):
        digest = sha256(fit.filepath.encode()).hexdigest()
        records.append(SpectralRecord(
            fit.filepath, None, fit.voltage, 0, fit.spot_folder, fit.spot_letter,
            x.copy(), fit.y_corrected.copy(),
            admission_binding=ProducerAdmissionBinding(
                fit.filepath, digest, 0, SPECTRAL_RECORD_CONTENT_SCHEMA, digest,
            ),
        ))
    region.fits = (*fits, reference)
    return replace(result, records=tuple(records), raw_records=tuple(records),
                   source_records=(), input_admission=None)


def test_reference_is_not_applied_zero_and_projection_does_not_modify_fits_or_slopes():
    result = reference_result()
    region = result.region_results[0]
    before = tuple((np.asarray(fit.y_corrected).tobytes(), fit.components) for fit in region.fits)
    slopes = region.spot_slopes
    rows = reference_rows(result, region.region.region_id, owner_id="cohort")
    assert len(rows) == 1
    row = rows[0]
    assert row.kind == "ocv" and row.potential_v is None
    assert row.centre_cm1 == region.fits[-1].components[0].center_cm1
    assert any(fit.is_voltage_applied and fit.voltage == 0.0 for fit in region.fits)
    assert region.spot_slopes == slopes
    assert before == tuple((np.asarray(fit.y_corrected).tobytes(), fit.components) for fit in region.fits)
    without = replace(region, fits=region.fits[:-1])
    np.testing.assert_equal(
        plotting._protocol_rows(result, region), plotting._protocol_rows(result, without),
    )
    assert without.spot_slopes == slopes
    assert max(row.normalised_y) == 1.0


def test_region_window_uses_applied_noise_sigma_before_cropping_to_region():
    result = reference_result()
    region = result.region_results[0]
    fit = region.fits[-1]
    assert fit.fit_mask is not None and fit.x_corrected is not None and fit.y_corrected is not None
    low, high = region.region.bounds_cm1
    selected = fit.fit_mask & (fit.x_corrected >= low) & (fit.x_corrected <= high)
    fit.y_corrected = fit.y_corrected.copy()
    fit.y_corrected[~selected] = 1e8 * np.cos(np.arange(np.count_nonzero(~selected)))
    sigma = first_difference_mad_sigma(fit.y_corrected[fit.fit_mask])
    assert sigma != first_difference_mad_sigma(fit.y_corrected[selected])
    c = centroid(fit.x_corrected[selected], fit.y_corrected[selected], sigma)
    a = band_area(fit.x_corrected[selected], fit.y_corrected[selected], sigma)
    row, = reference_rows(result, region.region.region_id, owner_id="cohort")
    assert (row.c_cm1, row.c_se_cm1, row.a, row.a_se) == (c.value, c.se, a.value, a.se)
    assert row.native_x_cm1 == tuple(fit.x_corrected[selected])


def test_reference_relative_area_uses_applied_replicate_first_denominator_only():
    result = reference_result()
    region = result.region_results[0]
    first = region.fits[0]
    assert first.y_corrected is not None
    replicate = replace(first, filepath="C:/synthetic/A/repeat.asc",
                        y_corrected=first.y_corrected * 5)
    region.fits = (*region.fits, replicate)
    row, = reference_rows(result, region.region.region_id, owner_id="cohort")
    bounds = region.region.bounds_cm1

    def area(fit):
        assert fit.fit_mask is not None and fit.x_corrected is not None and fit.y_corrected is not None
        selected = fit.fit_mask & (fit.x_corrected >= bounds[0]) & (fit.x_corrected <= bounds[1])
        value = band_area(fit.x_corrected[selected], fit.y_corrected[selected], 0).value
        assert value is not None
        return value

    applied = [fit for fit in region.fits if fit.is_voltage_applied and fit.spot_letter == "A"]
    means = [np.mean([area(fit) for fit in applied if fit.voltage == voltage])
             for voltage in sorted({fit.voltage for fit in applied})]
    assert row.a is not None
    assert row.a_rel == row.a / np.mean(means)
    assert row.a_rel != row.a / np.mean([area(fit) for fit in applied])


def test_none_only_has_no_relative_area_or_slope_and_failed_fit_is_excluded():
    result = reference_result("unknown")
    region = result.region_results[0]
    reference = region.fits[-1]
    region.fits = (reference, replace(reference, filepath="failed.asc", success=False))
    region.spot_slopes = ()
    row, = reference_rows(result, region.region.region_id, owner_id="references")
    assert row.kind == "none" and row.potential_v is None
    assert row.a_rel is None and row.a_rel_reason == "no_applied_series"
    assert region.spot_slopes == ()
    figure = plotting.build_protocol_observables_figure(result, region.region.region_id)
    try:
        FigureCanvasAgg(figure).draw()
        assert not figure.axes[2].lines
        assert len(figure.axes[5].lines) == 1
    finally:
        plt.close(figure)


def test_protocol_figure_separates_reference_and_keeps_applied_area_scale():
    result = reference_result()
    region = result.region_results[0]
    applied = plotting._protocol_rows(result, region)
    refs = plotting._protocol_rows(result, region, references=True)
    figure = plotting.build_protocol_observables_figure(result, region.region.region_id)
    try:
        FigureCanvasAgg(figure).draw()
        main = figure.axes[:3]
        reference = figure.axes[3:]
        assert len(reference) == 3
        assert sum(np.asarray(line.get_xdata()).size for line in main[2].lines) == 6
        assert sum(np.asarray(line.get_xdata()).size for line in reference[2].lines) == 1
        assert all(axis.get_gid() == "potential" for axis in main)
        assert all(axis.get_gid() == "reference" for axis in reference)
        for axis, ref_axis in zip(main, reference, strict=True):
            assert axis.get_shared_y_axes().joined(axis, ref_axis)
            assert all(line.get_marker() == "D" and line.get_linestyle() == "None"
                       and line.get_markerfacecolor() == "none" for line in ref_axis.lines)
        scale = np.mean([row["A"] for row in applied if row["spot"] == "A"])
        assert np.asarray(reference[1].lines[0].get_ydata())[0] == refs[0]["A"] / scale
        assert 0.0 in np.asarray(main[2].lines[0].get_xdata())
    finally:
        plt.close(figure)


def test_legacy_representative_fallback_never_selects_non_applied_zero():
    result = reference_result()
    region = result.region_results[0]
    region.fits = (region.fits[-1],)
    region.voltage_matrices = ()
    region.final_fit_provenance = ()
    assert plotting._display_representative_rows(region) == ()


def test_reference_coverage_is_per_member_and_preserves_exclusion_reason():
    records = reference_result().records[:3]
    records = tuple(replace(record, wavenumbers=np.asarray(bounds))
                    for record, bounds in zip(records, ((1211, 2328), (500, 1800), (1200, 1375))))
    coverage = reference_coverage(records, (2200, 2280))
    assert coverage.covering == records[:1]
    assert [item.reason for item in coverage.excluded] == ["window_not_covering_search_range"] * 2
    with pytest.raises(ValueError, match="listed twice"):
        reference_coverage((records[0], records[0]), (2200, 2280))


def test_reference_multicomponent_centre_is_unavailable_without_hiding_band_descriptors():
    result = reference_result()
    region = result.region_results[0]
    fit = region.fits[-1]
    fit.components = (*fit.components, replace(fit.components[0], center_cm1=2224))
    row, = reference_rows(result, region.region.region_id, owner_id="cohort")
    assert row.centre_cm1 is None and row.reason is not None and "multiple_components" in row.reason
    assert row.c_cm1 is not None and row.a is not None


def test_reference_peak_projection_distinguishes_fit_se_and_repeat_sample_scatter():
    result = reference_result()
    region = result.region_results[0]
    reference = region.fits[-1]
    original = reference.components[0]
    refs = tuple(replace(
        reference, filepath=f"C:/synthetic/A/repeat{index}.asc", warnings=(),
        components=(replace(
            original, center_cm1=centre,
            standard_errors=(ParameterUncertainty(f"{original.component_id}.center_cm1", 0.25),),
        ),),
    ) for index, centre in enumerate((2210.0, 2212.0, 2214.0)))
    region.fits = (*region.fits[:-1], *refs)
    before = tuple((fit.filepath, fit.components, fit.warnings) for fit in region.fits)
    slopes = region.spot_slopes
    rows = reference_peak_rows(result, region.region.region_id, owner_id="cohort")
    assert len(rows) == 3 and all(row.kind == "ocv" for row in rows)
    assert [row.centre_se_cm1 for row in rows] == [0.25] * 3
    summary, = reference_peak_repeat_summary(rows)
    assert (summary.total, summary.n, summary.n_failed, summary.n_unavailable) == (3, 3, 0, 0)
    assert summary.mean_centre_cm1 == 2212.0
    assert summary.sample_sd_cm1 == 2.0
    assert (summary.min_centre_cm1, summary.max_centre_cm1, summary.range_cm1) == (2210, 2214, 4)
    assert region.spot_slopes == slopes
    assert before == tuple((fit.filepath, fit.components, fit.warnings) for fit in region.fits)
    assert all(not fit.is_voltage_applied and fit.fit_strategy == "individual" for fit in refs)


def test_reference_peak_missing_se_failure_and_withheld_centres_are_not_zero():
    result = reference_result()
    region = result.region_results[0]
    reference = replace(region.fits[-1], warnings=())
    component = replace(reference.components[0], center_cm1=2210.0, standard_errors=())
    reference = replace(reference, components=(component,))
    region.fits = (
        reference,
        replace(reference, filepath="C:/synthetic/A/fail.asc", success=False, error="synthetic failure"),
        replace(reference, filepath="C:/synthetic/A/withheld.asc",
                warnings=("component_identity_ambiguous",)),
        replace(reference, filepath="C:/synthetic/A/nonfinite.asc",
                components=(replace(component, center_cm1=float("nan")),)),
    )
    rows = reference_peak_rows(result, region.region.region_id, owner_id="cohort")
    assert rows[0].centre_cm1 == 2210 and rows[0].centre_se_cm1 is None
    assert rows[0].centre_se_reason == "centre_standard_error_unavailable"
    assert rows[1].reason == "fit_failed" and rows[1].fit_error == "synthetic failure"
    assert rows[2].reason == "component_identity_ambiguous" and rows[2].centre_cm1 is None
    assert rows[3].reason == "non_finite_centre" and rows[3].centre_cm1 is None
    summary, = reference_peak_repeat_summary(rows)
    assert (summary.total, summary.n, summary.n_failed, summary.n_unavailable) == (4, 1, 1, 2)
    assert summary.sample_sd_cm1 is None and summary.mean_centre_cm1 == 2210
    assert (summary.min_centre_cm1, summary.max_centre_cm1, summary.range_cm1) == (2210, 2210, 0)
    failed, = reference_peak_repeat_summary(rows[1:2])
    assert failed.n == 0 and failed.n_failed == 1
    assert failed.mean_centre_cm1 is None and failed.range_cm1 is None
    assert failed.sample_sd_cm1 is None
    with pytest.raises(ValueError, match="listed twice"):
        reference_peak_repeat_summary((rows[0], rows[0]))


@pytest.mark.parametrize("warning", [
    "multi_start_no_common_basin", "ill_conditioned_covariance", "covariance_unavailable",
    "insufficient_component_separation", "active_parameter_bound",
])
def test_reference_peak_uses_existing_quantification_withholding_policy(warning):
    result = reference_result()
    region = result.region_results[0]
    reference = replace(region.fits[-1], warnings=(warning,))
    region.fits = (reference,)
    row, = reference_peak_rows(result, region.region.region_id, owner_id="cohort")
    assert row.centre_cm1 is None and row.centre_se_cm1 is None and row.reason == warning
    existing, = reference_rows(result, region.region.region_id, owner_id="cohort")
    assert existing.centre_cm1 is None and existing.reason is not None
    assert warning in existing.reason


@pytest.mark.parametrize("se", [-1.0, float("nan"), float("inf")])
def test_reference_peak_invalid_se_is_unavailable_but_not_a_fabricated_zero(se):
    result = reference_result()
    region = result.region_results[0]
    fit = region.fits[-1]
    component = fit.components[0]
    region.fits = (replace(fit, warnings=(), components=(replace(
        component, standard_errors=(ParameterUncertainty(f"{component.component_id}.center_cm1", se),),
    ),)),)
    row, = reference_peak_rows(result, region.region.region_id, owner_id="cohort")
    assert row.centre_cm1 is not None and row.centre_se_cm1 is None
    assert row.centre_se_reason == "invalid_centre_standard_error"


def test_reference_peak_components_and_contexts_are_not_pooled():
    result = reference_result()
    region = result.region_results[0]
    reference = replace(region.fits[-1], warnings=())
    components = (reference.components[0], replace(
        reference.components[0], component_id="other", candidate_id="other-candidate", center_cm1=2224,
    ))
    region.fits = (
        replace(reference, components=components),
        replace(reference, filepath="C:/synthetic/A/fail.asc", success=False, components=()),
        replace(reference, filepath="C:/synthetic/A/global-reference.asc", fit_strategy="global_voltage_set"),
        *region.fits[:-1],
    )
    rows = reference_peak_rows(result, region.region.region_id, owner_id="cohort")
    assert len(rows) == 3
    assert [row.component_id for row in rows] == [components[0].component_id, "other", None]
    assert rows[-1].reason == "fit_failed"
    base = rows[0]
    other_contexts = (
        replace(base, owner_id="another-cohort"),
        replace(base, region_id="other-region"),
        replace(base, region_bounds_cm1=(2200, 2250)),
        replace(base, spot_id="B"),
        replace(base, source_folder="C:/another/A"),
        replace(base, spot_folder="other-A"),
        replace(base, kind="none"),
        replace(base, model_family="asymmetric_pseudo_voigt"),
        replace(base, component_count=1),
        replace(base, component_id="different-component"),
        replace(base, candidate_id="different-candidate"),
        replace(base, metal_group="different-metal"),
        replace(base, compound="different-compound"),
        replace(base, background_method="different-background"),
        replace(base, likelihood="different-likelihood"),
    )
    summaries = reference_peak_repeat_summary((base, *other_contexts))
    assert len(summaries) == 16
    assert all(summary.n == 1 and summary.sample_sd_cm1 is None for summary in summaries)


def test_standalone_ocv_folder_discovers_assesses_and_runs_final_individual_fits(tmp_path):
    from sers_core.models import pseudo_voigt
    from sers_core.session_workflow import SessionWorkflow

    source = tmp_path / "OCV" / "Spot A"
    source.mkdir(parents=True)
    x = np.linspace(2160, 2320, 321)
    for index in range(3):
        y = 80 + pseudo_voigt(x, 160, 2240 + index * 0.1, 4, 0.45)
        y += np.random.default_rng(index).normal(0, 0.08, x.size)
        np.savetxt(source / f"sample 633nm repeat{index}.asc", np.c_[x, y])
    hashes = {path: sha256(path.read_bytes()).hexdigest() for path in source.glob("*.asc")}
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(source), 2200, 2280, "endpoint")
        discovered = workflow.discover()
        assert len(workflow.records) == 3
        assert all(record.metadata["voltage_kind"] == "ocv" for record in workflow.records)
        candidate = min(discovered.candidates.candidates, key=lambda item: abs(item.center_cm1 - 2240))
        workflow.select_candidates((candidate.candidate_id,))
        assessed = workflow.assess()
        recommendation, = assessed.recommendations
        fitted = [item for item in recommendation.assessments if item.fit_status == "fit_success"]
        assert fitted
        workflow.decide(
            assessed.selected_regions[0].region_id,
            recommendation.recommendation or fitted[0].choice,
        )
        result = workflow.run_final()
        assert result.plan is not None and result.draft is None
        region, = result.region_results
        assert len(region.fits) == 3
        assert all(fit.success and fit.fit_strategy == "individual" and not fit.is_voltage_applied
                   for fit in region.fits)
        assert not region.spot_slopes and not region.aggregate_slopes
        assert all(row.row_status == "individual_only_non_applied"
                   for matrix in region.voltage_matrices for row in matrix.rows)
        rows = reference_peak_rows(result, region.region.region_id, owner_id="standalone")
        assert len(rows) == 3 and all(row.kind == "ocv" for row in rows)
        summary, = reference_peak_repeat_summary(rows)
        assert summary.n == 3
        assert summary.sample_sd_cm1 == pytest.approx(0.1, abs=0.01)
        assert all(path.read_bytes() and sha256(path.read_bytes()).hexdigest() == digest
                   for path, digest in hashes.items())
    finally:
        workflow.close()


@pytest.mark.parametrize("reference_only", [False, True])
def test_protocol_empty_panels_preserve_coverage_reason_without_zero_values(reference_only):
    result = reference_result("unknown" if reference_only else "OCV")
    region = result.region_results[0]
    for fit in region.fits:
        assert fit.x_corrected is not None and fit.y_corrected is not None and fit.fit_mask is not None
        selected = fit.x_corrected <= 2240
        fit.x_corrected = fit.x_corrected[selected]
        fit.y_corrected = fit.y_corrected[selected]
        fit.fit_mask = fit.fit_mask[selected]
    records = tuple(replace(
        record, wavenumbers=record.wavenumbers[record.wavenumbers <= 2240],
        intensities=record.intensities[record.wavenumbers <= 2240],
    ) for record in result.records)
    result = replace(result, records=records, raw_records=records)
    if reference_only:
        region.fits = (region.fits[-1],)
    projected = (
        plotting._protocol_rows(result, region)
        + plotting._protocol_rows(result, region, references=True)
    )
    assert projected and all(row["C"] is None and row["A"] is None for row in projected)
    assert all(row["C_reason"] == row["A_reason"] == "incomplete_window_support" for row in projected)
    before = tuple(np.asarray(fit.y_corrected).tobytes() for fit in region.fits)
    slopes = region.spot_slopes
    figure = plotting.build_protocol_observables_figure(result, region.region.region_id)
    try:
        FigureCanvasAgg(figure).draw()
        status = "no_applied_series" if reference_only else "unavailable"
        for axis in figure.axes[:2]:
            assert any(text.get_gid() == f"{status}:incomplete_window_support" for text in axis.texts)
            assert axis.get_yticks().size == 0
            assert not any(np.isfinite(np.asarray(line.get_ydata(), dtype=float)).any()
                           for line in axis.lines)
        if reference_only:
            assert all(axis.get_xticks().size == 0 for axis in figure.axes[:3])
            assert any(text.get_gid() == "no_applied_series:" for text in figure.axes[2].texts)
            assert len(figure.axes[5].lines) == 1
        else:
            np.testing.assert_array_equal(figure.axes[0].get_xlim(), (-1.0, 1.0))
        assert before == tuple(np.asarray(fit.y_corrected).tobytes() for fit in region.fits)
        assert region.spot_slopes == slopes
    finally:
        plt.close(figure)
