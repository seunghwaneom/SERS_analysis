from dataclasses import replace
from hashlib import sha256

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core import plotting
from sers_core.band_observables import band_area, centroid
from sers_core.preprocess import first_difference_mad_sigma
from sers_core.reference_records import reference_coverage, reference_rows
from sers_core.types import (
    ProducerAdmissionBinding, SPECTRAL_RECORD_CONTENT_SCHEMA, SpectralRecord,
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
