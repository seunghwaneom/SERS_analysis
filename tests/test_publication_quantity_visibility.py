from __future__ import annotations

from dataclasses import replace

from matplotlib.container import ErrorbarContainer
import matplotlib.pyplot as plt
import numpy as np

from nir_publication_result_fixtures import record_result
from sers_core.nir_publication_plot_common import RecordGroup
from sers_core.nir_publication_plot_quantities import QUANTITIES, build_quantities
from sers_core.nir_publication_result import (
    PublicationQuantificationResult,
    PublicationValidity,
)
from sers_core.visuals import get_visual_style


HASH = "0" * 64
STYLE = get_visual_style("paper", "light", export=True)


def _missing_potential(record):
    return replace(
        record,
        identity=replace(
            record.identity,
            potential_kind="unknown",
            potential_value_v=None,
            potential_label="not recorded",
        ),
    )


def _with_quantities(record, values, errors):
    variant = record.variants[0]
    assert variant.quantities is not None
    quantity = replace(
        variant.quantities.components[0],
        center_cm1=values[0],
        fwhm_cm1=values[1],
        height=values[2],
        area=values[3],
        standard_errors=errors,
    )
    quantities = replace(
        variant.quantities,
        components=(quantity,),
        derived_covariance=None,
    )
    return replace(record, variants=(replace(variant, quantities=quantities),))


def _withheld(record):
    variant = record.variants[0]
    component = replace(
        variant.components[0],
        validity=PublicationValidity("withheld", ("support_envelope_mismatch",)),
    )
    return replace(
        record,
        variants=(replace(variant, components=(component,)),),
        published_variant_id=None,
    )


def _build(records):
    result = PublicationQuantificationResult(HASH, HASH, HASH, HASH, records, ())
    group = RecordGroup(records[0].cohort_id, records[0].region.region_id, records)
    asset = build_quantities(result, group, STYLE)
    assert asset is not None
    return asset


def _categorical_container(asset, artist_gid):
    return next(
        container
        for axis in asset.figure.axes
        for container in axis.containers
        if isinstance(container, ErrorbarContainer)
        and container.lines[0] is not None
        and container.lines[0].get_gid() == artist_gid
    )


def _assert_categorical_row_visible(asset, record, values, errors):
    rows = [row for row in asset.table_rows if row.record_id == record.record_id]
    assert len(rows) == 4
    assert [row.quantity for row in rows] == list(QUANTITIES)
    assert [row.value for row in rows] == list(values)
    assert [row.standard_error for row in rows] == list(errors)
    assert all(row.potential_v is None for row in rows)
    assert all(row.comparison_status == "unsupported" for row in rows)
    assert all(row.failure_reasons == ("potential_metadata_unavailable",) for row in rows)

    identity = f"{record.record_id} / {record.region.region_id} / component-0"
    labels = {
        label.get_text()
        for axis in asset.figure.axes
        for label in axis.get_yticklabels()
    }
    assert identity in labels
    annotations = {
        text.get_text()
        for axis in asset.figure.axes
        for text in axis.texts
    }
    assert {
        f"{value:.6g} +/- {error:.3g}"
        for value, error in zip(values, errors, strict=True)
    } <= annotations

    for row, value, error in zip(rows, values, errors, strict=True):
        container = _categorical_container(asset, row.artist_gid)
        data_line = container.lines[0]
        matches = np.flatnonzero(np.isclose(data_line.get_xdata(), value))
        assert len(matches) == 1
        y_position = float(data_line.get_ydata()[matches[0]])
        expected_segment = np.asarray(
            [[value - error, y_position], [value + error, y_position]],
        )
        segments = [
            segment
            for collection in container.lines[2]
            for segment in collection.get_segments()
        ]
        assert any(np.allclose(segment, expected_segment) for segment in segments)


def test_mixed_potential_keeps_trends_and_missing_record_quantities_visible() -> None:
    applied = _with_quantities(
        record_result(spot="C", potential=1.0, cohort="mixed"),
        (101.8, 5.25, 14.0, 82.0),
        (0.02, 0.08, 0.05, 0.7),
    )
    missing_values = (103.25, 4.75, 23.5, 140.25)
    missing_errors = (0.03, 0.09, 0.06, 0.8)
    missing = _with_quantities(
        _missing_potential(record_result(spot="B", potential=0.0, cohort="mixed")),
        missing_values,
        missing_errors,
    )
    asset = _build((applied, missing))
    try:
        assert len(asset.figure.axes) == 8
        applied_rows = [row for row in asset.table_rows if row.record_id == applied.record_id]
        line_gids = {
            line.get_gid()
            for axis in asset.figure.axes
            for line in axis.lines
            if line.get_gid() is not None
        }
        assert all(row.artist_gid in line_gids for row in applied_rows)
        _assert_categorical_row_visible(asset, missing, missing_values, missing_errors)
    finally:
        plt.close(asset.figure)


def test_all_missing_potential_shows_values_beside_honest_unavailable_trends() -> None:
    first_values = (99.25, 3.5, 17.0, 63.0)
    first_errors = (0.04, 0.10, 0.07, 0.9)
    second_values = (104.75, 6.5, 31.0, 181.0)
    second_errors = (0.05, 0.11, 0.08, 1.0)
    first = _with_quantities(
        _missing_potential(record_result(spot="A", potential=0.0, cohort="missing")),
        first_values,
        first_errors,
    )
    second = _with_quantities(
        _missing_potential(record_result(spot="B", potential=1.0, cohort="missing")),
        second_values,
        second_errors,
    )
    asset = _build((first, second))
    try:
        assert len(asset.figure.axes) == 8
        assert all(not axis.axison for axis in asset.figure.axes[:4])
        assert all(axis.axison for axis in asset.figure.axes[4:])
        _assert_categorical_row_visible(asset, first, first_values, first_errors)
        _assert_categorical_row_visible(asset, second, second_values, second_errors)
        assert all(
            row.x is None and row.potential_v is None
            for row in asset.table_rows
        )
    finally:
        plt.close(asset.figure)


def test_ordinary_potential_figure_retains_original_trend_only_layout() -> None:
    records = tuple(
        record_result(spot="A", potential=potential, cohort="ordinary")
        for potential in (0.0, 1.0)
    )
    asset = _build(records)
    try:
        assert len(asset.figure.axes) == 4
        assert all(axis.axison for axis in asset.figure.axes)
        assert all(axis.get_xlabel() == "Applied potential (V)" for axis in asset.figure.axes)
        line_gids = {
            line.get_gid()
            for axis in asset.figure.axes
            for line in axis.lines
            if line.get_gid() is not None
        }
        assert all(row.artist_gid in line_gids for row in asset.table_rows)
    finally:
        plt.close(asset.figure)


def test_withheld_missing_potential_component_is_not_drawn_as_supported() -> None:
    supported_values = (102.5, 4.25, 19.0, 96.0)
    supported_errors = (0.06, 0.12, 0.09, 1.1)
    supported = _with_quantities(
        _missing_potential(record_result(spot="B", potential=0.0, cohort="status")),
        supported_values,
        supported_errors,
    )
    withheld = _withheld(_with_quantities(
        _missing_potential(record_result(spot="D", potential=1.0, cohort="status")),
        (108.5, 8.25, 47.0, 290.0),
        (0.7, 0.8, 0.9, 2.0),
    ))
    asset = _build((supported, withheld))
    try:
        _assert_categorical_row_visible(
            asset, supported, supported_values, supported_errors,
        )
        assert not any(row.record_id == withheld.record_id for row in asset.table_rows)
        labels = {
            label.get_text()
            for axis in asset.figure.axes
            for label in axis.get_yticklabels()
        }
        assert not any(withheld.record_id in label for label in labels)
        plotted = np.concatenate([
            np.asarray(line.get_xdata(), dtype=float)
            for axis in asset.figure.axes
            for line in axis.lines
            if len(line.get_xdata())
        ])
        assert not np.any(np.isclose(plotted, 290.0))
    finally:
        plt.close(asset.figure)
