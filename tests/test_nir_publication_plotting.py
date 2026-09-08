from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Final

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pytest

from sers_core import plotting
from sers_core.nir_publication_result import PublicationQuantificationResult
from sers_core.visuals import get_visual_style
from nir_publication_plot_fixtures import build_plot_fixture

if TYPE_CHECKING:
    from sers_core.nir_publication_plot_types import PublicationFigureAsset, PublicationPlotRow
    Rendered = tuple[PublicationQuantificationResult, tuple[PublicationFigureAsset, ...]]

GROUP_IDS: Final = {
    "potential-overlays-heatmaps", "fit-diagnostics", "quantities-vs-potential",
    "relative-comparisons", "model-baseline-sensitivity",
}


@pytest.fixture(scope="module")
def rendered() -> Iterator[Rendered]:
    # Given: compatible scan cohorts, an unrelated experiment/band, and failures.
    aggregate = build_plot_fixture()

    # When: publication figures are built through the existing plotting surface.
    assets = plotting.build_nir_publication_figures(
        aggregate,
        style=get_visual_style("paper", "dark", export=True),
    )
    try:
        yield aggregate, assets
    finally:
        for asset in assets:
            plt.close(asset.figure)


def _line_map(figure: Figure) -> dict[str, Line2D]:
    return {
        gid: line
        for axis in figure.axes
        for line in axis.lines
        if (gid := line.get_gid()) is not None
    }


def _asset_for_record(assets: Sequence[PublicationFigureAsset], group_id: str, record_id: str) -> PublicationFigureAsset:
    return next(
        asset
        for asset in assets
        if asset.group_id == group_id
        and any(row.record_id == record_id for row in asset.table_rows)
    )


def _series_rows(asset: PublicationFigureAsset, record_id: str, series_kind: str) -> list[PublicationPlotRow]:
    return [
        row
        for row in asset.table_rows
        if row.record_id == record_id and row.series_kind == series_kind
    ]


def test_group_assets_bind_true_source_scopes_without_pooling(rendered: Rendered) -> None:
    aggregate, assets = rendered

    # Then: all groups exist and every non-failure row belongs to declared sources.
    assert {asset.group_id for asset in assets} == GROUP_IDS
    for asset in assets:
        assert isinstance(asset.figure, Figure)
        assert asset.scope_id
        assert tuple(sorted(set(asset.cohort_ids))) == tuple(sorted(asset.cohort_ids))
        assert tuple(sorted(set(asset.region_ids))) == tuple(sorted(asset.region_ids))
        for row in asset.table_rows:
            if row.cohort_id is not None:
                assert row.cohort_id in asset.cohort_ids
                assert row.region_id in asset.region_ids

    unrelated = {"cohort-unrelated"}
    for asset in assets:
        assert not (
            unrelated < set(asset.cohort_ids)
            and set(asset.cohort_ids) & {"cohort-a1", "cohort-a2", "cohort-b1"}
        )

    failure_assets = [
        asset
        for asset in assets
        if any(row.record_id == aggregate.failures[0].record_id for row in asset.table_rows)
    ]
    assert len(failure_assets) == 1
    assert failure_assets[0].cohort_ids == ()
    assert failure_assets[0].region_ids == ()


def test_overlay_and_heatmap_values_match_real_corrected_spectra(rendered: Rendered) -> None:
    aggregate, assets = rendered
    records = [
        record
        for record in aggregate.records
        if record.cohort_id == "cohort-a1"
    ]
    asset = _asset_for_record(
        assets,
        "potential-overlays-heatmaps",
        records[0].record_id,
    )

    # Then: plotted overlays, table rows, and heatmap cells use the 81-point fits.
    lines = _line_map(asset.figure)
    for record in records:
        fit = record.variants[0].fit
        rows = _series_rows(asset, record.record_id, "corrected_spectrum")
        assert len(rows) == 81
        np.testing.assert_array_equal([row.x for row in rows], fit.x_corrected)
        np.testing.assert_array_equal([row.y for row in rows], fit.y_corrected)
        np.testing.assert_array_equal(
            lines[rows[0].artist_gid].get_ydata(),
            fit.y_corrected,
        )
    expected = np.vstack([record.variants[0].fit.y_corrected for record in records])
    assert any(
        np.array_equal(np.asarray(image.get_array()), expected)
        for axis in asset.figure.axes
        for image in axis.images
    )


def test_fit_diagnostic_curves_and_rows_match_core_objects(rendered: Rendered) -> None:
    aggregate, assets = rendered
    record = aggregate.records[0]
    fit = record.variants[0].fit
    asset = _asset_for_record(assets, "fit-diagnostics", record.record_id)
    expected = {
        "raw_spectrum": record.record.intensities,
        "corrected_spectrum": fit.y_corrected,
        "baseline": fit.baseline,
        "fit": fit.fitted_y,
        "residual": fit.y_corrected - fit.fitted_y,
    }

    # Then: every diagnostic series has identical plotted and tabulated values.
    lines = _line_map(asset.figure)
    for series_kind, values in expected.items():
        rows = _series_rows(asset, record.record_id, series_kind)
        np.testing.assert_array_equal([row.y for row in rows], values)
        np.testing.assert_array_equal(
            lines[rows[0].artist_gid].get_ydata(),
            values,
        )


def test_quantity_rows_plot_only_supported_published_components(rendered: Rendered) -> None:
    aggregate, assets = rendered
    record = aggregate.records[1]
    selected = record.variants[0]
    quantity = selected.quantities.components[0]
    asset = _asset_for_record(
        assets,
        "quantities-vs-potential",
        record.record_id,
    )
    rows = [row for row in asset.table_rows if row.record_id == record.record_id]

    # Then: all four values and uncertainties come through quantity_index zero.
    assert {(row.variant_id, row.component_id) for row in rows} == {
        (record.published_variant_id, "component-0"),
    }
    assert {row.quantity: row.value for row in rows} == {
        "center": quantity.center_cm1,
        "fwhm": quantity.fwhm_cm1,
        "height": quantity.height,
        "area": quantity.area,
    }
    assert {row.quantity: row.standard_error for row in rows} == dict(
        zip(
            ("center", "fwhm", "height", "area"),
            quantity.standard_errors,
            strict=True,
        )
    )
    assert all(row.publication_status == "supported" for row in rows)
    lines = _line_map(asset.figure)
    for row in rows:
        assert row.value in lines[row.artist_gid].get_ydata()


def test_relative_comparisons_span_only_compatible_source_cohorts(rendered: Rendered) -> None:
    aggregate, assets = rendered
    compatible = {"cohort-a1", "cohort-a2", "cohort-b1"}
    asset = next(
        asset
        for asset in assets
        if asset.group_id == "relative-comparisons"
        and set(asset.cohort_ids) == compatible
        and asset.region_ids == ("band-1",)
    )
    rows = [
        row
        for row in asset.table_rows
        if row.quantity == "relative_height"
    ]

    # Then: each ratio uses its own scan reference while preserving all source IDs.
    assert {row.cohort_id for row in rows} == compatible
    assert not any(row.cohort_id == "cohort-unrelated" for row in rows)
    lines = _line_map(asset.figure)
    for target in (
        record
        for record in aggregate.records
        if record.cohort_id in compatible
        and record.identity.potential_value_v == 1.0
    ):
        reference = next(
            record
            for record in aggregate.records
            if record.cohort_id == target.cohort_id
            and record.identity.potential_value_v == 0.0
        )
        row = next(row for row in rows if row.record_id == target.record_id)
        target_height = target.variants[0].quantities.components[0].height
        reference_height = reference.variants[0].quantities.components[0].height
        assert row.value == pytest.approx(target_height / reference_height)
        assert row.units == "1"
        assert (
            row.reference_record_id,
            row.reference_variant_id,
            row.reference_component_id,
        ) == (
            reference.record_id,
            reference.published_variant_id,
            "component-0",
        )
        assert row.value in lines[row.artist_gid].get_ydata()


def test_sensitivity_plots_withheld_values_and_failed_evidence(rendered: Rendered) -> None:
    aggregate, assets = rendered
    record = aggregate.records[0]
    alternative = record.variants[1]
    asset = _asset_for_record(
        assets,
        "model-baseline-sensitivity",
        record.record_id,
    )
    row = next(
        row
        for row in asset.table_rows
        if row.record_id == record.record_id
        and row.variant_id == alternative.variant_id
        and row.quantity == "center"
    )

    # Then: withheld diagnostics remain visible but never enter main summaries.
    assert row.value == alternative.quantities.components[0].center_cm1
    assert row.publication_status == "withheld"
    assert row.uncertainty_kind == "unavailable"
    assert row.standard_error is None
    assert row.value in _line_map(asset.figure)[row.artist_gid].get_ydata()
    assert not any(
        table_row.variant_id == alternative.variant_id
        for candidate in assets
        if candidate.group_id in {
            "quantities-vs-potential",
            "relative-comparisons",
        }
        for table_row in candidate.table_rows
    )

    failed = next(
        table_row
        for table_row in asset.table_rows
        if table_row.record_id == record.record_id
        and table_row.variant_id == "iarpls-failed"
    )
    artist_gids = {
        artist.get_gid()
        for axis in asset.figure.axes
        for artist in (*axis.lines, *axis.collections)
        if artist.get_gid() is not None
    }
    assert failed.operational_status == "fit_failed"
    assert failed.value is None
    assert failed.artist_gid in artist_gids
