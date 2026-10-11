from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from io import BytesIO, StringIO
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from sers_core.types import BaselineSpec, SpectralRecord, freeze_json_mapping


def _record(
    spot: str,
    voltage: float,
    values: list[float] | np.ndarray,
    *,
    repeat: int = 0,
    x: list[float] | np.ndarray = (0, 1, 2, 3, 4, 5, 6),
    kind: str = "applied",
    base: str = "C:/experiment",
    metadata: dict | None = None,
) -> SpectralRecord:
    folder = Path(base) / f"Spot {spot}"
    supplied = {
        "voltage_kind": kind,
        "is_voltage_applied": kind == "applied",
        "experiment_id": "experiment-1",
        "electrode_id": "electrode-1",
        "compound": "analyte",
        "excitation_wavelength_nm": 785,
        "integration_time_s": 1.0,
        "laser_power_mw": 2.0,
        "intensity_units": "counts",
    }
    supplied.update(metadata or {})
    return SpectralRecord(
        str(folder / f"{spot}_{kind}_{voltage}_{repeat}.asc"),
        None,
        voltage,
        repeat,
        folder.name,
        spot,
        np.asarray(x, dtype=float),
        np.asarray(values, dtype=float),
        supplied,
    )


def _balanced_records() -> list[SpectralRecord]:
    return [
        _record("A", 0.0, [1, 2, 3, 4, 5, 6, 7]),
        _record("A", 0.0, [3, 4, 5, 6, 7, 8, 9], repeat=1),
        _record("B", 0.0, [10, 11, 12, 13, 14, 15, 16]),
        _record("A", 1.0, [2, 3, 4, 5, 6, 7, 8]),
        _record("B", 1.0, [6, 7, 8, 9, 10, 11, 12]),
    ]


def test_discovery_background_spot_mean_uses_only_selected_corrected_contributors(monkeypatch) -> None:
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile
    from sers_core.discovery_background import prepare_discovery_background, summarize_discovery_background
    from sers_core.spot_combination import spot_record_id
    from sers_core.preprocess import ProjectBaselineProvider

    x = np.linspace(2100.0, 2400.0, 301)
    records = [
        _record("A", 0, 10 + 0.02 * x + np.sin(x / 10), x=x),
        _record("A", 0, 15 + 0.02 * x + np.sin(x / 10), repeat=1, x=x),
        _record("B", 0, 20 + 0.03 * x + np.sin(x / 10), x=x),
    ]
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(base_dir="C:/experiment", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id,
                            verbose=False)
    calls = []
    original = ProjectBaselineProvider.estimate

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ProjectBaselineProvider, "estimate", counted)
    background = prepare_discovery_background(records, config)
    prepared_calls = len(calls)
    chosen = spot_record_id(records[0])
    summary = summarize_discovery_background(background, [chosen])
    assert len(calls) == prepared_calls == len(records)
    assert summary.provenance["selected_spot_ids"] == [chosen]
    assert summary.provenance["contributor_record_ids"] == sorted([records[0].filepath, records[1].filepath])
    assert summary.curves[0].replicate_counts == (2,)
    corrected = [trace.corrected_context[trace.search_mask] for trace in background.traces
                 if trace.spot_id == chosen]
    np.testing.assert_allclose(summary.curves[0].mean, np.mean(corrected, axis=0))
    assert summary.curves[0].x[0] >= background.effective_search_range_cm1[0]
    assert summary.curves[0].x[-1] <= background.effective_search_range_cm1[1]


def test_discovery_background_checks_acquisition_metadata_and_reports_units() -> None:
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile
    from sers_core.discovery_background import prepare_discovery_background, summarize_discovery_background
    from sers_core.spot_summary import summarize_spots

    x = np.linspace(2100.0, 2400.0, 301)
    values = 20 + 0.02 * x + np.sin(x / 10)
    records = [
        _record("A", 0, values, x=x, metadata={"intensity_units": "detector units"}),
        _record("B", 0, values, x=x, metadata={"intensity_units": "detector units", "laser_power_mw": 20}),
    ]
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(base_dir="C:/experiment", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id,
                            verbose=False)
    background = prepare_discovery_background(records, config)
    with pytest.raises(ValueError) as expected:
        summarize_spots(records)
    with pytest.raises(ValueError) as actual:
        summarize_discovery_background(background)
    assert str(actual.value) == str(expected.value)
    comparable = [replace(records[1], metadata={**records[1].metadata, "laser_power_mw": 2.0})]
    clean = prepare_discovery_background([records[0], *comparable], config)
    assert summarize_discovery_background(clean).provenance["intensity_units"] == "detector units"
    normalized = prepare_discovery_background([records[0], *comparable],
                                               replace(config, spectrum_normalization="minmax"))
    assert "normalized" in summarize_discovery_background(normalized).provenance["intensity_units"]


def test_discovery_background_display_interpolation_never_extrapolates() -> None:
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile
    from sers_core.discovery_background import prepare_discovery_background, summarize_discovery_background

    x_a = np.linspace(2180.0, 2300.0, 481)
    x_b = np.linspace(2192.0, 2286.0, 189)
    records = [
        _record("A", 0, 10 + 0.1 * x_a + np.sin(x_a / 10), x=x_a),
        _record("B", 0, 20 + 0.1 * x_b + np.sin(x_b / 10), x=x_b),
    ]
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(base_dir="C:/experiment", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id,
                            verbose=False)
    background = prepare_discovery_background(records, config)
    summary = summarize_discovery_background(background)
    curve = summary.curves[0]
    assert summary.provenance["grid_rule"] == "common_overlap_coarsest_median_spacing_linear_display_only"
    assert curve.x[0] >= max(trace.x_context[trace.search_mask][0] for trace in background.traces)
    assert curve.x[-1] <= min(trace.x_context[trace.search_mask][-1] for trace in background.traces)
    np.testing.assert_allclose(curve.mean, np.mean([
        np.interp(curve.x, trace.x_context[trace.search_mask],
                  trace.corrected_context[trace.search_mask])
        for trace in background.traces
    ], axis=0))


def test_feature_seam_and_hierarchical_equal_spot_weighting() -> None:
    from sers_core.spot_summary import summary_cohort_id, summarize_spots

    records = _balanced_records()
    before = deepcopy(records)
    summary = summarize_spots(records)

    assert len(summary.curves) == 2
    zero = next(curve for curve in summary.curves if curve.condition == ("applied", True, 0.0))
    np.testing.assert_array_equal(zero.spot_means[0], [2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(zero.spot_means[1], [10, 11, 12, 13, 14, 15, 16])
    np.testing.assert_array_equal(zero.mean, [6, 7, 8, 9, 10, 11, 12])
    np.testing.assert_allclose(zero.sd, np.full(7, np.sqrt(32)))
    assert zero.replicate_counts == (2, 1)
    assert summary.provenance["averaging"] == "replicate_mean_within_spot_then_equal_spot_mean"
    assert summary.provenance["cohort"] == summary_cohort_id(records[0])
    for actual, original in zip(records, before, strict=True):
        np.testing.assert_array_equal(actual.wavenumbers, original.wavenumbers)
        np.testing.assert_array_equal(actual.intensities, original.intensities)
        assert actual.metadata == original.metadata


def test_single_spot_has_no_fabricated_sd_and_tracks_exclusions() -> None:
    from sers_core.spot_combination import spot_record_id
    from sers_core.spot_summary import summarize_spots

    records = _balanced_records()
    selected = spot_record_id(records[0])
    summary = summarize_spots(records, [selected])

    assert all(curve.sd is None for curve in summary.curves)
    assert summary.provenance["selected_spot_ids"] == [selected]
    assert len(summary.provenance["excluded_spot_ids"]) == 1
    assert {member["selection"] for member in summary.provenance["members"]} == {"selected", "excluded"}


def test_ocv_and_applied_zero_are_distinct_conditions_and_labels() -> None:
    from sers_core.spot_summary import build_spot_mean_figure, summarize_spots

    records = [
        _record(spot, 0.0, np.arange(7) + offset, kind=kind, repeat=index)
        for index, (kind, offset) in enumerate((("applied", 1), ("ocv", 10)))
        for spot in ("A", "B")
    ]
    summary = summarize_spots(records)
    assert {curve.condition for curve in summary.curves} == {
        ("applied", True, 0.0), ("ocv", False, 0.0)
    }
    labels = {line.get_label() for line in build_spot_mean_figure(summary).axes[0].lines}
    assert labels == {"0 V", "OCV"}


def test_none_and_unknown_conditions_have_non_numeric_display_outputs() -> None:
    from sers_core.spot_summary import _summary_ko_csv, build_spot_mean_figure, summarize_spots

    records = [
        _record(spot, 0.0, np.arange(7) + offset, kind=kind, repeat=index)
        for index, (kind, offset) in enumerate((("none", 1), ("unknown", 10)))
        for spot in ("A", "B")
    ]
    summary = summarize_spots(records)
    labels = {line.get_label() for line in build_spot_mean_figure(summary).axes[0].lines}
    assert labels == {"No applied potential", "Unknown potential"}
    assert all("V" not in label for label in labels)

    rows = list(csv.DictReader(StringIO(_summary_ko_csv(summary).decode("utf-8-sig"))))
    assert {(row["조건"], row["전위 (V)"]) for row in rows} == {
        ("인가 전위 없음", "해당 없음"),
        ("전위 미상", "미상"),
    }


@pytest.mark.parametrize("problem", ["missing", "duplicate-path", "mixed-cohort", "metadata", "synthetic"])
def test_rejects_invalid_or_unbalanced_inputs(problem: str) -> None:
    from sers_core.spot_summary import summarize_spots

    records = _balanced_records()
    if problem == "missing":
        records.pop()
    elif problem == "duplicate-path":
        records[1] = replace(records[1], filepath=records[0].filepath)
    elif problem == "mixed-cohort":
        records[0] = replace(records[0], filepath="C:/other/Spot A/a.asc")
    elif problem == "metadata":
        records[0].metadata["laser_power_mw"] = 99
    elif problem == "synthetic":
        records[0].metadata["spot_summary"] = {}

    with pytest.raises(ValueError):
        summarize_spots(records)


def test_common_overlap_grid_is_coarsest_without_extrapolation() -> None:
    from sers_core.spot_summary import summarize_spots

    records = [
        _record("A", 0, [0, 1, 2, 3, 4], x=[0, 1, 2, 3, 4]),
        _record("B", 0, [12, 14, 16], x=[1, 3, 5]),
    ]
    curve = summarize_spots(records).curves[0]
    np.testing.assert_array_equal(curve.x, [1, 3])
    np.testing.assert_array_equal(curve.spot_means, [[1, 3], [12, 14]])
    assert curve.x[0] >= 1 and curve.x[-1] <= 4


def test_descending_native_arrays_are_sorted_but_large_gaps_are_rejected() -> None:
    from sers_core.spot_summary import summarize_spots

    records = [_record("A", 0, np.arange(7)[::-1], x=np.arange(7)[::-1])]
    np.testing.assert_array_equal(summarize_spots(records).curves[0].mean, np.arange(7))
    records[0] = replace(records[0], wavenumbers=np.array([0, 1, 2, 20], dtype=float),
                         intensities=np.arange(4, dtype=float))
    with pytest.raises(ValueError, match="gap"):
        summarize_spots(records)


def test_endpoint_matching_is_one_positive_display_scale() -> None:
    from sers_core.spot_summary import match_endpoint_intensities

    x = np.arange(7, dtype=float)
    y = np.array([400, 400, 400, 300, 200, 200, 200], dtype=float)
    scaled, audit = match_endpoint_intensities(x, y, (300, 150), window_cm1=2)
    np.testing.assert_array_equal(scaled, y * 0.75)
    assert audit["scale"] == pytest.approx(0.75)
    assert audit["scale_fit_objective"] == "ordinary_least_squares_intensity_residuals_through_origin"
    assert audit["axis_changed"] is False and audit["used_for_inference"] is False

    near_y = np.array([100, 100, 100, 75, 50, 50, 50], dtype=float)
    _, near_audit = match_endpoint_intensities(x, near_y, (102, 49), window_cm1=2)
    assert near_audit["scale"] == pytest.approx((100 * 102 + 50 * 49) / (100**2 + 50**2))

    with pytest.raises(ValueError) as exc_info:
        match_endpoint_intensities(x, y, (300, 300), window_cm1=2)
    message = str(exc_info.value)
    assert "ratio 0.75" in message
    assert "ratio 1.5" in message
    assert "unknown record" in message


def test_endpoint_failure_names_record_observations_and_ratios() -> None:
    from sers_core.spot_summary import summarize_spots

    record = _record("A", 0, [400, 400, 400, 300, 200, 200, 200])
    with pytest.raises(ValueError) as exc_info:
        summarize_spots([record], endpoint_targets=(300, 300), endpoint_window_cm1=2)

    message = str(exc_info.value)
    assert "Endpoint ratios do not agree" in message
    assert record.filepath in message
    assert "low end observed 400 counts -> target 300, ratio 0.75" in message
    assert "high end observed 200 counts -> target 300, ratio 1.5" in message


def test_endpoint_failure_names_record_observations_and_ratios_in_korean(
    korean_interface,
) -> None:
    from sers_core.spot_summary import match_endpoint_intensities, summarize_spots

    record = _record("A", 0, [400, 400, 400, 300, 200, 200, 200])
    with pytest.raises(ValueError) as exc_info:
        summarize_spots([record], endpoint_targets=(300, 300), endpoint_window_cm1=2)

    message = str(exc_info.value)
    assert "끝점 비율이 서로 맞지 않습니다" in message
    assert record.filepath in message
    assert "낮은 끝 관측 400 counts -> 목표 300, 비율 0.75" in message
    assert "높은 끝 관측 200 counts -> 목표 300, 비율 1.5" in message
    x = np.arange(7, dtype=float)
    y = np.array([400, 400, 400, 300, 200, 200, 200], dtype=float)
    with pytest.raises(ValueError, match="알 수 없는 기록"):
        match_endpoint_intensities(x, y, (300, 300), window_cm1=2)


def _nonconverged_baseline(monkeypatch: pytest.MonkeyPatch) -> BaselineSpec:
    monkeypatch.setattr(
        "sers_core.preprocess.estimate_baseline",
        lambda *_args, **_kwargs: SimpleNamespace(converged=False),
    )
    return BaselineSpec(
        method="endpoint", parameters=freeze_json_mapping({}), context_pad_cm1=0,
        provider="project_endpoint", provider_version="project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )


def test_baseline_failure_names_record(monkeypatch: pytest.MonkeyPatch) -> None:
    from sers_core.spot_summary import summarize_spots

    record = _record("A", 0, np.arange(7, dtype=float))
    spec = _nonconverged_baseline(monkeypatch)

    with pytest.raises(ValueError) as exc_info:
        summarize_spots([record], baseline=spec)

    assert str(exc_info.value) == f"Baseline correction did not converge: {record.filepath}"


def test_baseline_failure_names_record_in_korean(
    monkeypatch: pytest.MonkeyPatch, korean_interface,
) -> None:
    from sers_core.spot_summary import summarize_spots

    record = _record("A", 0, np.arange(7, dtype=float))
    spec = BaselineSpec(
        method="endpoint", parameters=freeze_json_mapping({}), context_pad_cm1=0,
        provider="project_endpoint", provider_version="project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    monkeypatch.setattr(
        "sers_core.preprocess.estimate_baseline",
        lambda *_args, **_kwargs: SimpleNamespace(converged=False),
    )

    with pytest.raises(ValueError) as exc_info:
        summarize_spots([record], baseline=spec)

    assert str(exc_info.value) == f"배경 보정이 수렴하지 않았습니다: {record.filepath}"


@pytest.mark.parametrize("kwargs", [
    {"targets": (0, 1)}, {"targets": (1, 1, 1)}, {"window_cm1": -1},
    {"window_cm1": 3}, {"relative_tolerance": 1}, {"bounds": (-1, 6)},
])
def test_endpoint_matching_rejects_invalid_boundaries(kwargs: dict) -> None:
    from sers_core.spot_summary import match_endpoint_intensities

    values = {"targets": (2, 2), **kwargs}
    targets = values.pop("targets")
    with pytest.raises(ValueError):
        match_endpoint_intensities(np.arange(7.0), np.ones(7), targets, **values)


def test_baseline_is_estimated_on_each_native_spectrum_before_averaging() -> None:
    from sers_core.spot_summary import summarize_spots

    x = np.arange(7, dtype=float)
    peak = np.array([0, 0, 1, 3, 1, 0, 0], dtype=float)
    records = [
        _record("A", 0, 100 + 2 * x + peak),
        _record("A", 0, 200 + 4 * x + 3 * peak, repeat=1),
    ]
    spec = BaselineSpec(
        method="endpoint", parameters=freeze_json_mapping({}), context_pad_cm1=0,
        provider="project_endpoint", provider_version="project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    curve = summarize_spots(records, baseline=spec).curves[0]
    np.testing.assert_allclose(curve.mean, 2 * peak, atol=1e-12)
    with pytest.raises(ValueError, match="either"):
        summarize_spots(records, baseline=spec, endpoint_targets=(1, 1))


def test_curves_are_immutable_and_provenance_attests_native_inputs() -> None:
    from sers_core.spot_summary import summarize_spots

    summary = summarize_spots(_balanced_records())
    curve = summary.curves[0]
    assert not curve.x.flags.writeable
    assert not curve.mean.flags.writeable
    assert not curve.spot_means.flags.writeable
    with pytest.raises(ValueError):
        curve.mean[0] = 0
    member = summary.provenance["members"][0]
    assert set(("native_x_sha256", "native_y_sha256", "native_xy_sha256", "metadata_sha256")) <= set(member)
    assert member["native_sample_count"] == 7


def test_figure_displays_exact_means_with_distinct_lines_and_sd_bands() -> None:
    from sers_core.spot_summary import build_spot_mean_figure, summarize_spots

    summary = summarize_spots(_balanced_records())
    figure = build_spot_mean_figure(summary)
    axis = figure.axes[0]
    assert {line.get_linestyle() for line in axis.lines} == {"-", "--"}
    assert len(axis.collections) == 2
    for line, curve in zip(axis.lines, summary.curves, strict=True):
        np.testing.assert_array_equal(line.get_xdata(), curve.x)
        np.testing.assert_array_equal(line.get_ydata(), curve.mean)


def test_exports_are_complete_exact_and_never_overwrite(tmp_path: Path) -> None:
    from sers_core.spot_summary import export_spot_summary, spot_summary_zip, summarize_spots

    summary = summarize_spots(_balanced_records())
    destination = export_spot_summary(summary, tmp_path / "summary")
    expected = {
        "spot_mean.png", "spot_mean.pdf", "spot_mean.svg", "spot_mean.csv", "summary_ko.csv",
        "provenance.json",
    }
    assert {path.name for path in destination.iterdir()} == expected
    assert (destination / "spot_mean.png").read_bytes().startswith(b"\x89PNG")
    assert (destination / "spot_mean.pdf").read_bytes().startswith(b"%PDF")
    assert b"<svg" in (destination / "spot_mean.svg").read_bytes()[:500]
    with (destination / "spot_mean.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected_rows = sum(len(curve.x) for curve in summary.curves)
    assert len(rows) == expected_rows
    assert float(rows[0]["mean"]) == summary.curves[0].mean[0]
    summary_ko = (destination / "summary_ko.csv").read_bytes()
    assert summary_ko.startswith(b"\xef\xbb\xbf")
    summary_ko_rows = list(csv.DictReader(StringIO(summary_ko.decode("utf-8-sig"))))
    assert len(summary_ko_rows) == expected_rows
    assert summary_ko_rows[0] == {
        "조건": "인가 전위",
        "전위 (V)": "0.000",
        "라만 이동 (cm⁻¹)": "0.00",
        "평균 세기 (counts)": "6.000",
        "SPOT 간 SD (counts)": "5.657",
        "SPOT 수 (개)": "2",
    }
    single_spot_summary = summarize_spots(
        _balanced_records(), [summary.provenance["selected_spot_ids"][0]],
    )
    with zipfile.ZipFile(BytesIO(spot_summary_zip(single_spot_summary))) as archive:
        single_rows = list(csv.DictReader(StringIO(archive.read("summary_ko.csv").decode("utf-8-sig"))))
    assert {row["SPOT 간 SD (counts)"] for row in single_rows} == {"계산 불가"}
    provenance = json.loads((destination / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["summary_sha256"] == summary.provenance["summary_sha256"]
    with pytest.raises(FileExistsError):
        export_spot_summary(summary, destination)
    with zipfile.ZipFile(BytesIO(spot_summary_zip(summary))) as archive:
        assert set(archive.namelist()) == expected
        assert archive.read("summary_ko.csv") == summary_ko


def test_preview_api_returns_png() -> None:
    from sers_core.spot_summary import summarize_spots
    from sers_core.spot_summary_ui import summary_preview_png

    image = summary_preview_png(summarize_spots(_balanced_records()))
    assert image.startswith(b"\x89PNG")
