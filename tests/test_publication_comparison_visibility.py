from __future__ import annotations

from dataclasses import replace

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pytest

from nir_publication_result_fixtures import record_result
from sers_core.general_sers_publication_types import PublicationRatioCovariance
from sers_core.models import pseudo_voigt, publication_quantities
from sers_core.nir_publication_plot_comparisons import (
    ComparisonScope,
    build_relative_comparison,
    comparison_scopes,
)
from sers_core.nir_publication_result import PublicationQuantificationResult
from sers_core.visuals import get_visual_style


def _result(records) -> PublicationQuantificationResult:
    return PublicationQuantificationResult(
        "a" * 64,
        "b" * 64,
        "c" * 64,
        "d" * 64,
        tuple(records),
        (),
    )


def _region_height(record, region_id: str, height: float):
    variant = record.variants[0]
    assert variant.fit is not None
    component = replace(variant.fit.components[0], height=height)
    fitted = pseudo_voigt(
        variant.fit.x_roi,
        component.height,
        component.center_cm1,
        component.sigma_cm1,
        component.eta,
    )
    fit = replace(
        variant.fit,
        region_id=region_id,
        components=(component,),
        fitted_y=fitted,
        y_corrected=fitted,
    )
    region = replace(record.region, region_id=region_id)
    return replace(
        record,
        region=region,
        recommendation=replace(record.recommendation, region_id=region_id),
        variants=(
            replace(
                variant,
                fit=fit,
                quantities=publication_quantities(fit, region.bounds_cm1),
            ),
        ),
    )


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


def _renamed_component(record, component_id: str):
    variant = record.variants[0]
    assert variant.fit is not None
    fit = replace(
        variant.fit,
        components=(
            replace(
                variant.fit.components[0],
                component_id=component_id,
            ),
        ),
    )
    return replace(
        record,
        variants=(
            replace(
                variant,
                fit=fit,
                quantities=publication_quantities(
                    fit,
                    record.region.bounds_cm1,
                ),
                components=(
                    replace(
                        variant.components[0],
                        component_id=component_id,
                    ),
                ),
            ),
        ),
    )


def _line_map(figure) -> dict[str, Line2D]:
    return {
        gid: line
        for axis in figure.axes
        for line in axis.lines
        if (gid := line.get_gid()) is not None
    }


def _status_text_map(figure):
    return {
        gid: text
        for axis in figure.axes
        for text in axis.texts
        if (gid := text.get_gid()) is not None
    }


def test_compatible_regions_keep_distinct_series_and_same_region_ratios() -> None:
    records = (
        _region_height(
            record_result(potential=0.0, cohort="cohort-a"),
            "band-1",
            10.0,
        ),
        _region_height(
            record_result(potential=1.0, cohort="cohort-a"),
            "band-1",
            20.0,
        ),
        _region_height(
            record_result(potential=0.0, cohort="cohort-a"),
            "band-2",
            4.0,
        ),
        _region_height(
            record_result(potential=1.0, cohort="cohort-a"),
            "band-2",
            12.0,
        ),
    )
    result = _result(records)

    scopes = comparison_scopes(result)
    assert len(scopes) == 1
    assert scopes[0].region_ids == ("band-1", "band-2")

    asset = build_relative_comparison(
        result,
        scopes[0],
        get_visual_style("paper", "light", export=True),
    )
    try:
        lines = _line_map(asset.figure)
        expected = {
            "relative-comparisons:comparison:0:cohort-a:band-1:"
            "component-0:relative_height": (1.0, 2.0),
            "relative-comparisons:comparison:0:cohort-a:band-2:"
            "component-0:relative_height": (1.0, 3.0),
        }
        for gid, values in expected.items():
            np.testing.assert_allclose(lines[gid].get_ydata(), values)

        target_rows = [
            row
            for row in asset.table_rows
            if row.quantity == "relative_height"
            and row.potential_v == 1.0
        ]
        assert {
            row.region_id: row.value
            for row in target_rows
        } == pytest.approx({"band-1": 2.0, "band-2": 3.0})
        assert all(
            f":{row.region_id}:" in row.artist_gid
            for row in target_rows
        )
        assert all(row.reference_potential_v == 0.0 for row in target_rows)
    finally:
        plt.close(asset.figure)


def test_mixed_missing_potential_keeps_supported_curve_and_visible_identity() -> None:
    missing = _missing_potential(
        record_result(
            spot="B",
            potential=0.0,
            cohort="cohort-b",
        )
    )
    supported = record_result(
        spot="C",
        potential=1.0,
        cohort="cohort-b",
    )
    result = _result((missing, supported))
    asset = build_relative_comparison(
        result,
        ComparisonScope("mixed-potential", result.records),
        get_visual_style("paper", "light", export=True),
    )
    try:
        unavailable = [
            row
            for row in asset.table_rows
            if row.record_id == missing.record_id
        ]
        assert {row.quantity for row in unavailable} == {
            "relative_height",
            "relative_area",
        }
        assert all(row.region_id == "band-1" for row in unavailable)
        assert all(row.variant_id == missing.published_variant_id
                   for row in unavailable)
        assert all(row.component_id == "component-0"
                   for row in unavailable)
        assert all(row.publication_status == "supported"
                   for row in unavailable)
        assert all(row.comparison_status == "unsupported"
                   for row in unavailable)
        assert all(
            row.failure_reasons == ("potential_metadata_unavailable",)
            for row in unavailable
        )

        texts = _status_text_map(asset.figure)
        assert {row.artist_gid for row in unavailable} <= texts.keys()
        for row in unavailable:
            visible = texts[row.artist_gid].get_text()
            assert missing.record_id in visible
            assert "region=band-1" in visible
            assert "component=component-0" in visible
            assert "reason=potential_metadata_unavailable" in visible

        supported_rows = [
            row
            for row in asset.table_rows
            if row.record_id == supported.record_id
        ]
        assert {row.value for row in supported_rows} == {1.0}
        assert all(
            row.comparison_status == "supported"
            for row in supported_rows
        )
    finally:
        plt.close(asset.figure)


def test_all_missing_potential_preserves_every_record_region_status_artist() -> None:
    records = (
        _missing_potential(
            record_result(
                spot="A",
                potential=0.0,
                cohort="cohort-a",
            )
        ),
        _missing_potential(
            record_result(
                spot="B",
                potential=1.0,
                cohort="cohort-a",
            )
        ),
    )
    result = _result(records)
    asset = build_relative_comparison(
        result,
        ComparisonScope("all-missing", result.records),
        get_visual_style("paper", "light", export=True),
    )
    try:
        assert len(asset.table_rows) == 4
        assert {
            (row.record_id, row.region_id, row.component_id, row.quantity)
            for row in asset.table_rows
        } == {
            (record.record_id, "band-1", "component-0", quantity)
            for record in records
            for quantity in ("relative_height", "relative_area")
        }
        assert all(
            row.failure_reasons == ("potential_metadata_unavailable",)
            for row in asset.table_rows
        )
        texts = _status_text_map(asset.figure)
        assert {row.artist_gid for row in asset.table_rows} == texts.keys()
        assert len(asset.figure.axes) == 3
    finally:
        plt.close(asset.figure)


def test_no_common_reference_is_visible_for_every_cohort_identity() -> None:
    records = (
        record_result(potential=0.0, cohort="cohort-a"),
        record_result(spot="B", potential=1.0, cohort="cohort-b"),
    )
    result = _result(records)
    asset = build_relative_comparison(
        result,
        ComparisonScope("no-common-reference", result.records),
        get_visual_style("paper", "light", export=True),
    )
    try:
        assert len(asset.table_rows) == 4
        assert all(
            row.failure_reasons == ("no_common_validated_reference",)
            for row in asset.table_rows
        )
        assert all(row.reference_record_id is None
                   for row in asset.table_rows)
        assert {
            (row.cohort_id, row.region_id, row.record_id)
            for row in asset.table_rows
        } == {
            (record.cohort_id, "band-1", record.record_id)
            for record in records
        }
        texts = _status_text_map(asset.figure)
        assert {row.artist_gid for row in asset.table_rows} == texts.keys()
    finally:
        plt.close(asset.figure)


def test_missing_component_reference_does_not_hide_valid_component() -> None:
    reference = record_result(potential=0.0, cohort="cohort-a")
    target = _renamed_component(
        record_result(potential=1.0, cohort="cohort-a"),
        "component-1",
    )
    result = _result((reference, target))
    asset = build_relative_comparison(
        result,
        ComparisonScope("component-reference", result.records),
        get_visual_style("paper", "light", export=True),
    )
    try:
        valid = [
            row
            for row in asset.table_rows
            if row.component_id == "component-0"
        ]
        unavailable = [
            row
            for row in asset.table_rows
            if row.component_id == "component-1"
        ]
        assert {row.value for row in valid} == {1.0}
        assert all(row.record_id == reference.record_id for row in valid)
        assert all(row.reference_record_id == reference.record_id
                   for row in valid)
        assert all(row.standard_error == 0.0 for row in valid)
        assert all(row.uncertainty_kind == "conditional_local"
                   for row in valid)

        assert {row.quantity for row in unavailable} == {
            "relative_height",
            "relative_area",
        }
        assert all(row.record_id == target.record_id
                   for row in unavailable)
        assert all(row.reference_record_id is None
                   for row in unavailable)
        assert all(
            row.failure_reasons
            == ("matching_within_region_reference_unavailable",)
            for row in unavailable
        )
        assert {row.artist_gid for row in unavailable} <= _status_text_map(
            asset.figure
        ).keys()
    finally:
        plt.close(asset.figure)


def test_covariance_no_covariance_and_self_reference_stay_independent() -> None:
    records = (
        record_result(potential=0.0, cohort="cohort-a"),
        record_result(potential=1.0, cohort="cohort-a"),
    )
    result = _result(records)
    scope = ComparisonScope("covariance", result.records)
    style = get_visual_style("paper", "light", export=True)

    absent = build_relative_comparison(result, scope, style)
    try:
        self_rows = [
            row
            for row in absent.table_rows
            if row.record_id == row.reference_record_id
        ]
        target_rows = [
            row
            for row in absent.table_rows
            if row.record_id != row.reference_record_id
        ]
        assert {row.standard_error for row in self_rows} == {0.0}
        assert {row.uncertainty_kind for row in self_rows} == {
            "conditional_local",
        }
        assert all(row.uncertainty_unavailable_reason is None
                   for row in self_rows)
        assert all(row.standard_error is None for row in target_rows)
        assert all(row.uncertainty_kind is None for row in target_rows)
        assert all(
            row.uncertainty_unavailable_reason
            == "cross_record_quantity_covariance_unavailable"
            for row in target_rows
        )
        assert all(row.publication_status == "supported"
                   for row in absent.table_rows)
        assert all(row.comparison_status == "supported"
                   for row in absent.table_rows)
    finally:
        plt.close(absent.figure)

    reference, target = records
    reference_variant = reference.variants[0]
    target_variant = target.variants[0]
    covariances = tuple(
        PublicationRatioCovariance(
            target.record_id,
            target_variant.variant_id,
            "component-0",
            reference.record_id,
            reference_variant.variant_id,
            "component-0",
            quantity,
            1.0e-6,
        )
        for quantity in ("height", "area")
    )
    known = build_relative_comparison(
        result,
        scope,
        style,
        covariances,
    )
    try:
        target_rows = [
            row
            for row in known.table_rows
            if row.record_id == target.record_id
        ]
        numerator = target_variant.quantities.components[0]
        denominator = reference_variant.quantities.components[0]
        for row in target_rows:
            quantity = (
                "height"
                if row.quantity == "relative_height"
                else "area"
            )
            index = 2 if quantity == "height" else 3
            numerator_value = getattr(numerator, quantity)
            denominator_value = getattr(denominator, quantity)
            expected_variance = (
                numerator.standard_errors[index] ** 2
                / denominator_value ** 2
                + numerator_value ** 2
                * denominator.standard_errors[index] ** 2
                / denominator_value ** 4
                - 2.0
                * numerator_value
                * 1.0e-6
                / denominator_value ** 3
            )
            assert row.standard_error == pytest.approx(
                expected_variance ** 0.5
            )
            assert row.uncertainty_kind == "conditional_local"
            assert row.uncertainty_unavailable_reason is None
            assert row.publication_status == "supported"
            assert row.comparison_status == "supported"
    finally:
        plt.close(known.figure)
