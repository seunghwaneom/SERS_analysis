from dataclasses import replace
import hashlib
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core.stark_fit_figures import (
    StarkFigureProfile, build_stark_fit_figures, export_stark_fit_assets, stark_fit_source_tables,
)
from sers_core.types import SpectralRecord
from test_plot_quality_rendering import scientific_result


def measured_scale_fixture():
    result = scientific_result()
    raw, working = [], []
    for fit in result.region_results[0].fits:
        fit.baseline = np.full_like(fit.x_roi, .15)
        fit.sigma = np.full_like(fit.x_roi, .02)
        fit.covariance = None
        fit.fit_mask = np.ones(len(fit.x_roi), dtype=bool)
        signal = fit.y_roi + fit.baseline
        values = dict(filepath=fit.filepath, datetime=None, voltage=fit.voltage, suffix=0,
                      spot_folder=fit.spot_folder or fit.spot_letter, spot_letter=fit.spot_letter,
                      wavenumbers=fit.x_roi.copy())
        raw.append(SpectralRecord(**values, intensities=100 * signal + 55))
        working.append(SpectralRecord(**values, intensities=signal.copy(), metadata={"normalization": "test_affine_scale"}))
    return replace(result, raw_records=tuple(raw), records=tuple(working))


def test_exact_raw_and_analysis_scales_and_artist_rows():
    result = measured_scale_fixture()
    assets = build_stark_fit_figures(result, include_atlas=False)
    assert [asset.panel_id for asset in assets] == ["M1", "M2", "M2-shape"]
    raw = next(row for row in assets[0].source_rows if row["row_kind"] == "raw_native")
    record = next(r for r in result.raw_records if r.filepath == raw["record_id"])
    assert raw["y"] == record.intensities[raw["native_index"]]
    m2 = assets[1]
    for axis in m2.figure.axes:
        for line in axis.lines:
            if line.get_gid() is None:
                continue
            rows = [row for row in m2.source_rows if row.get("artist_gid") == line.get_gid()]
            np.testing.assert_array_equal(line.get_xdata(), [row["x"] for row in rows])
            np.testing.assert_array_equal(line.get_ydata(), [row["y"] for row in rows])
    fit = result.region_results[0].fits[-1]
    rows = [row for row in m2.source_rows if row["record_id"] == fit.filepath and row["row_kind"] == "model_plus_baseline_analysis_scale"]
    np.testing.assert_array_equal([row["y"] for row in rows], fit.fitted_y + fit.baseline)
    assert all(row["preprocessing_difference"] for row in m2.source_rows if row["row_kind"] == "fit_status")
    assert "shown separately" in m2.caption
    for asset in assets:
        np.testing.assert_allclose(asset.figure.get_size_inches()[0] * 25.4, 180)
        FigureCanvasAgg(asset.figure).draw()


def test_median_worst_selection_is_deterministic_and_atlas_keeps_all_failures():
    result = measured_scale_fixture()
    region = result.region_results[0]
    region.fits[0].success, region.fits[0].error = False, "fit_failed_test"
    assets = build_stark_fit_figures(result)
    assert assets[1].metadata["selection_eligible_count"] == len(region.fits) - 1
    scores = [(float(np.sqrt(np.mean(((f.y_roi-f.fitted_y)/f.sigma)**2))), f.filepath) for f in region.fits if f.success]
    scores.sort()
    assert assets[1].metadata["record_ids"] == [scores[(len(scores)-1)//2][1], scores[-1][1]]
    statuses = [row for asset in assets if asset.panel_id.startswith("S1-") for row in asset.source_rows if row["row_kind"] == "fit_status"]
    assert len(statuses) == len(region.fits)
    assert sum(row["status"] == "fit_failed" for row in statuses) == 1
    unknown = [row for row in assets[0].source_rows if row["row_kind"] == "acquisition_metadata"]
    assert all(row["electrode_id"] is None and row["acquisition_time"] is None and row["reference_scale"] is None for row in unknown)


def test_all_failed_keeps_raw_baseline_and_no_fabricated_residual():
    result = measured_scale_fixture()
    for fit in result.region_results[0].fits:
        fit.success, fit.error = False, "optimizer_failure"
        fit.x_roi = fit.y_roi = fit.fitted_y = fit.sigma = None
    assets = build_stark_fit_figures(result)
    assert assets[1].metadata["selection_eligible_count"] == 0
    assert any(row["row_kind"] == "raw_native_roi" for row in assets[1].source_rows)
    assert not any(row["row_kind"] in ("standardized_residual", "unstandardized_residual") for row in assets[1].source_rows)
    assert all(row["row_kind"] == "shape_unavailable" for row in assets[2].source_rows)
    FigureCanvasAgg(assets[1].figure).draw()


def test_missing_covariance_and_noise_are_not_zero_and_shape_definitions_present():
    result = measured_scale_fixture()
    for fit in result.region_results[0].fits:
        fit.sigma = None
    assets = build_stark_fit_figures(result, include_atlas=False)
    assert assets[1].metadata["selection_eligible_count"] == 0
    assert any(row["row_kind"] == "unstandardized_residual" for row in assets[1].source_rows)
    shapes = [row for row in assets[2].source_rows if row["row_kind"] == "shape_quantity"]
    assert shapes and all(row["standard_error"] is None for row in shapes)
    assert all(row["definition"] and row["roi_lower_cm1"] < row["roi_upper_cm1"] for row in shapes)
    assert all(row["uncertainty_kind"] == "unavailable" for row in shapes)


def test_non_native_fit_grid_rejected():
    result = measured_scale_fixture()
    result.region_results[0].fits[0].x_roi = result.region_results[0].fits[0].x_roi + .00001
    with pytest.raises(ValueError, match="exact native-grid subset"):
        build_stark_fit_figures(result)


def test_source_tables_share_fit_and_shape_numbers_with_figures():
    result = measured_scale_fixture()
    tables = stark_fit_source_tables(result)
    assets = build_stark_fit_figures(result, include_atlas=False)
    assert len(tables["native_spectra"]) == sum(len(r.wavenumbers) for r in result.raw_records)
    for row in assets[1].source_rows:
        if row["row_kind"] == "fit_status":
            continue
        matched = [r for r in tables["fit_spectra"] if r["fit_id"] == row["fit_id"] and r["row_kind"] == row["row_kind"] and r["native_index"] == row["native_index"]]
        assert len(matched) == 1 and matched[0]["y"] == row["y"]
    shape_keys = ("record_id", "component_id", "quantity", "value", "standard_error", "definition")
    assert [{k:r[k] for k in shape_keys} for r in assets[2].source_rows] == [{k:r[k] for k in shape_keys} for r in tables["centers_shape"]]


def test_export_final_dimensions_exact_csv_hashes_and_no_replace(tmp_path):
    assets = build_stark_fit_figures(measured_scale_fixture(), include_atlas=False)[:1]
    profile = StarkFigureProfile(dpi=80)
    manifest_path = export_stark_fit_assets(assets, tmp_path / "export", profile=profile)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["figures"][0]["physical_size_mm"] == [180., 145.]
    assert manifest["figures"][0]["table_sha256"] == assets[0].table_sha256
    assert {Path(item["path"]).suffix for item in manifest["assets"]} == {".csv", ".txt", ".pdf", ".svg", ".png"}
    for item in manifest["assets"]:
        assert hashlib.sha256((manifest_path.parent / item["path"]).read_bytes()).hexdigest() == item["sha256"]
    with pytest.raises(FileExistsError):
        export_stark_fit_assets(assets, manifest_path.parent)


def test_nonfinite_raw_values_are_null_with_reason():
    result = measured_scale_fixture()
    result.raw_records[0].intensities[0] = np.nan
    tables = stark_fit_source_tables(result)
    row = next(row for row in tables["native_spectra"] if row["record_id"] == result.raw_records[0].filepath and row["native_index"] == 0)
    assert row["y"] is None and row["unavailable_reason"] == "nonfinite_source_value"
    json.dumps(tables, allow_nan=False)


def test_selective_panels_match_full_build_and_reject_unknown_ids():
    result = measured_scale_fixture()
    all_assets = build_stark_fit_figures(result)
    selected = build_stark_fit_figures(result, panel_ids=("M2-shape", "S1-001"))
    assert [asset.panel_id for asset in selected] == ["M2-shape", "S1-001"]
    assert [asset.table_sha256 for asset in selected] == [asset.table_sha256 for asset in all_assets if asset.panel_id in {"M2-shape", "S1-001"}]
    assert build_stark_fit_figures(result, panel_ids=()) == ()
    with pytest.raises(ValueError, match="Unknown fit figure"):
        build_stark_fit_figures(result, panel_ids=("M5",))


def test_single_eligible_record_is_not_duplicated_in_representatives():
    result = measured_scale_fixture()
    for fit in result.region_results[0].fits[1:]:
        fit.success, fit.error = False, "failure"
    asset = build_stark_fit_figures(result, panel_ids=("M2",))[0]
    assert len(asset.metadata["fit_ids"]) == 1
    assert len([row for row in asset.source_rows if row["row_kind"] == "fit_status"]) == 1


def test_challenger_shape_panel_preserves_native_definition_and_failed_state():
    from test_stark_spectral_benchmark import spectra, variant
    from sers_core.stark_spectral_benchmark import fit_spectral_variant
    result = measured_scale_fixture()
    challenger = fit_spectral_variant(spectra(), variant()).summary()
    challenger["region_id"] = result.region_results[0].region.region_id
    challenger["fit_success"] = False
    challenger["failure_reasons"] = ["retained_ineligible_for_display_test"]
    asset = build_stark_fit_figures(result, challenger_rows=(challenger,), panel_ids=("M2-challenger",))[0]
    assert asset.panel_id == "M2-challenger-001"
    assert asset.metadata["fit_success"] is False
    assert "not the primary continuous-model ROI integrals" in asset.caption
    shapes = [row for row in asset.source_rows if row["row_kind"] == "challenger_shape"]
    assert [row["area"] for row in shapes] == [row["area"] for row in challenger["shapes"]]
    assert all(row["standard_error"] is None for row in shapes)
    FigureCanvasAgg(asset.figure).draw()
    missing = {**challenger, "shapes": [{**row, "area_definition": "different"} for row in challenger["shapes"]]}
    with pytest.raises(ValueError, match="quantity definition"):
        build_stark_fit_figures(result, challenger_rows=(missing,), panel_ids=("M2-challenger",))
    failed = {**challenger, "shapes": []}
    asset = build_stark_fit_figures(result, challenger_rows=(failed,), panel_ids=("M2-challenger",))[0]
    assert not any(axis.lines for axis in asset.figure.axes)
    FigureCanvasAgg(asset.figure).draw()


def test_asymmetric_uncertainty_uses_full_covariance_parameter_order():
    from sers_core.types import ParameterUncertainty
    result = measured_scale_fixture()
    fit = result.region_results[0].fits[0]
    fit.model_family = "asymmetric_pseudo_voigt"
    fit.components = tuple(replace(c, asymmetry=.1, standard_errors=(
        ParameterUncertainty(name=f"component_{i}.asymmetry", standard_error=.03),
    )) for i, c in enumerate(fit.components))
    fit.parameter_order = tuple(f"component_{i}.{name}" for i in range(len(fit.components))
        for name in ("height", "center_cm1", "sigma_cm1", "eta", "asymmetry"))
    fit.covariance = np.eye(len(fit.parameter_order)) * .03**2
    table = stark_fit_source_tables(result)["centers_shape"]
    rows = [row for row in table if row["record_id"] == fit.filepath and row.get("quantity") == "asymmetry"]
    assert len(rows) == len(fit.components)
    assert all(row["standard_error"] == pytest.approx(.03) for row in rows)
    assert all(row["uncertainty_kind"] == "conditional_local_1se" for row in rows)


@pytest.mark.parametrize("cancel_at", ("Preparing publication figures", "Saved M1 PDF", "Publishing publication figures"))
def test_export_cancellation_stops_before_publish_and_cleans_own_staging(tmp_path, cancel_at):
    assets = build_stark_fit_figures(measured_scale_fixture(), panel_ids=("M1",))
    destination = tmp_path / "cancelled"
    marker = tmp_path / "existing-user-file.txt"
    marker.write_text("keep", encoding="utf-8")
    cancelled = False
    events = []
    def on_progress(message, done, total):
        nonlocal cancelled
        events.append((message, done, total))
        if message == cancel_at:
            cancelled = True
    with pytest.raises(InterruptedError, match="Figure export cancelled"):
        export_stark_fit_assets(assets, destination, profile=StarkFigureProfile(dpi=60),
                                cancel_check=lambda: cancelled, progress_callback=on_progress)
    assert not destination.exists()
    assert not list(tmp_path.glob(".cancelled.stark-*"))
    assert marker.read_text(encoding="utf-8") == "keep"
    assert events[-1][0] == cancel_at
    assert all(0 <= done <= total and total == 5 for _, done, total in events)
    if cancel_at == "Saved M1 PDF":
        assert not any("SVG" in message for message, _, _ in events)


def test_export_progress_reports_each_format_with_unchanged_default_result(tmp_path):
    assets = build_stark_fit_figures(measured_scale_fixture(), panel_ids=("M1",))
    events = []
    path = export_stark_fit_assets(assets, tmp_path / "complete", profile=StarkFigureProfile(dpi=60),
        cancel_check=lambda: False, progress_callback=lambda message, done, total: events.append((message, done, total)))
    assert path.is_file()
    assert [done for message, done, _ in events if message.startswith("Saved")] == [1, 2, 3, 4, 5]
    assert events[-1] == ("Publishing publication figures", 5, 5)
