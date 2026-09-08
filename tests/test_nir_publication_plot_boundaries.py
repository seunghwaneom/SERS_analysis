from __future__ import annotations

from dataclasses import replace
import matplotlib.pyplot as plt
import numpy as np
import pytest

from sers_core import plotting
from sers_core.nir_publication_result import PublicationValidity
from nir_publication_plot_fixtures import build_plot_fixture
from test_nir_publication_plotting import _asset_for_record, _series_rows


def test_withheld_unpublished_fit_remains_in_diagnostics_only() -> None:
    aggregate = build_plot_fixture()
    source = aggregate.records[0]
    selected = source.variants[0]
    withheld = replace(
        selected,
        components=(
            replace(
                selected.components[0],
                validity=PublicationValidity("withheld", ("publication_excluded",)),
            ),
        ),
    )
    changed = replace(
        source,
        variants=(withheld, *source.variants[1:]),
        published_variant_id=None,
    )
    result = replace(
        aggregate,
        records=(changed, *aggregate.records[1:]),
    )

    assets = plotting.build_nir_publication_figures(result)
    try:
        overlay = _asset_for_record(
            assets,
            "potential-overlays-heatmaps",
            changed.record_id,
        )
        diagnostics = _asset_for_record(
            assets,
            "fit-diagnostics",
            changed.record_id,
        )
        rows = _series_rows(overlay, changed.record_id, "corrected_spectrum")
        fit_rows = _series_rows(diagnostics, changed.record_id, "fit")
        np.testing.assert_array_equal(
            [row.y for row in rows],
            withheld.fit.y_corrected,
        )
        np.testing.assert_array_equal(
            [row.y for row in fit_rows],
            withheld.fit.fitted_y,
        )
        assert overlay.included_count >= 1
        assert not any(
            row.record_id == changed.record_id
            for asset in assets
            if asset.group_id in {
                "quantities-vs-potential",
                "relative-comparisons",
            }
            for row in asset.table_rows
        )
    finally:
        for asset in assets:
            plt.close(asset.figure)


def test_relative_comparison_uses_nonzero_common_applied_reference() -> None:
    aggregate = build_plot_fixture()
    compatible = {"cohort-a1", "cohort-a2", "cohort-b1"}
    changed_records = []
    for source in aggregate.records:
        if source.cohort_id not in compatible:
            changed_records.append(source)
            continue
        potential = (
            0.5
            if source.identity.potential_value_v == 0.0
            else source.identity.potential_value_v
        )
        variants = tuple(
            replace(
                variant,
                fit=(
                    None
                    if variant.fit is None
                    else replace(variant.fit, voltage=potential)
                ),
            )
            for variant in source.variants
        )
        changed_records.append(
            replace(
                source,
                record=replace(source.record, voltage=potential),
                identity=replace(
                    source.identity,
                    potential_value_v=potential,
                    potential_label=f"{potential:g} V",
                ),
                variants=variants,
            )
        )
    result = replace(aggregate, records=tuple(changed_records))

    assets = plotting.build_nir_publication_figures(result)
    try:
        asset = next(
            candidate
            for candidate in assets
            if candidate.group_id == "relative-comparisons"
            and set(candidate.cohort_ids) == compatible
        )
        rows = [
            row
            for row in asset.table_rows
            if row.quantity == "relative_height"
            and row.potential_v == 1.0
        ]
        assert {row.reference_potential_v for row in rows} == {0.5}
        assert {row.comparison_status for row in rows} == {"supported"}
        for row in rows:
            reference = next(
                record
                for record in result.records
                if record.record_id == row.reference_record_id
            )
            target = next(
                record
                for record in result.records
                if record.record_id == row.record_id
            )
            expected = (
                target.variants[0].quantities.components[0].height
                / reference.variants[0].quantities.components[0].height
            )
            assert row.value == pytest.approx(expected)
    finally:
        for asset in assets:
            plt.close(asset.figure)

def test_empty_supported_cohort_stays_visible_as_unsupported_comparison() -> None:
    # Given: one source scan has no publication-supported band values.
    aggregate = build_plot_fixture()
    records = []
    for source in aggregate.records:
        if source.cohort_id == "cohort-a1":
            selected = source.variants[0]
            withheld = replace(selected, components=(replace(selected.components[0], validity=PublicationValidity("withheld", ("coverage",))),))
            source = replace(source, variants=(withheld, *source.variants[1:]), published_variant_id=None)
        records.append(source)
    # When: comparison assets are constructed.
    assets = plotting.build_nir_publication_figures(replace(aggregate, records=tuple(records)))
    try:
        asset = next(a for a in assets if a.group_id == "relative-comparisons" and "cohort-a1" in a.cohort_ids)
        # Then: the empty scan is retained with reasons, rather than dropped or crashed.
        assert asset.excluded_count > 0
        assert any(row.cohort_id == "cohort-a1" and row.comparison_status == "unsupported" and row.failure_reasons for row in asset.table_rows)
    finally:
        for asset in assets:
            plt.close(asset.figure)


def test_non_applied_potential_is_diagnostic_not_a_numeric_voltage_point() -> None:
    # Given: a supported fit with an explicit non-applied potential identity.
    aggregate = build_plot_fixture()
    source = aggregate.records[0]
    ocv = replace(source, identity=replace(source.identity, potential_kind="ocv", potential_value_v=None, potential_label="OCV"))
    # When: publication assets are generated.
    assets = plotting.build_nir_publication_figures(replace(aggregate, records=(ocv, *aggregate.records[1:])))
    try:
        # Then: OCV remains in diagnostics but is never cast to a numeric voltage.
        assert _asset_for_record(assets, "fit-diagnostics", ocv.record_id)
        assert not any(row.record_id == ocv.record_id and row.value is not None for asset in assets if asset.group_id in {"quantities-vs-potential", "relative-comparisons"} for row in asset.table_rows)
    finally:
        for asset in assets:
            plt.close(asset.figure)
