"""SS-1: SPOTs without center covariance must join the band's publication target.

A matrix without center covariance rebuilds its axes from its fits.  Fit order
follows file names, which sort "+0.0V" before "-0.2V", while covariance axes
follow the fitter's objective rows.  The ordered potentials enter the target id,
so file-name order split one band's SPOTs into separate publication targets.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pytest

from sers_core.analysis import (
    aggregate_spot_slopes,
    compute_correlated_slope_inference,
    fallback_center_axis_ids,
)
from sers_core.publication_metadata import ExperimentalMetadata
from sers_core.stark_slope_binding import bind_slope_results
from sers_core.types import CenterCovariance, CenterCovarianceOrderEntry
from tests.test_analysis import _correlated_slope_fixture
from tests.test_stark_publication_graph import _fixture, _write

VOLTAGES = (-0.4, -0.2, 0.0, 0.2, 0.4)


def _matrix(spot: str, kind: str):
    fits, (provenance,), covariance = _correlated_slope_fixture(
        spots=(spot,), voltages=VOLTAGES, covariance_kind=kind
    )
    matrix_id = sha256(spot.encode()).hexdigest()

    def record_id(entry) -> str:
        voltage = float.fromhex(entry.voltage_hex)
        return f"X:/Au-PhCN/SPOT {spot}/Au-PhCN_{spot}_{voltage:+.1f}V_{entry.record_id[-2:]}.asc"

    source_entries = (
        provenance.center_covariance.order
        if provenance.center_covariance is not None
        else [
            CenterCovarianceOrderEntry(provenance.matrix_id, *row[1:], "candidate-1", "component-1")
            for row in provenance.objective_row_ids
        ]
    )
    entries = tuple(
        CenterCovarianceOrderEntry(
            matrix_id, entry.spot_id, entry.voltage_hex, record_id(entry),
            entry.candidate_id, entry.component_id,
        )
        for entry in source_entries
    )
    center = None if covariance is None else CenterCovariance(
        covariance, entries, provenance.center_covariance.source,
        provenance.center_covariance.method, provenance.center_covariance.condition_number,
    )
    provenance = replace(
        provenance,
        matrix_id=matrix_id,
        objective_row_ids=tuple(entry.identity[:4] for entry in entries),
        center_covariance=center,
        center_covariance_axis_ids=() if center is None else center.scalar_identity,
    )
    fits = [
        replace(fit, filepath=entry.record_id, global_fit_id=matrix_id)
        for fit, entry in zip(fits, entries, strict=True)
    ]
    return fits, provenance


def _bind(fits, provenances, *, location_free_order: bool):
    bases: dict = {}
    spots, _covariance, _aggregates = compute_correlated_slope_inference(
        "region-1", "pseudo_voigt_1", fits, provenances,
        basis_collector=bases, location_free_order=location_free_order,
    )
    raw = {fit.filepath: sha256(fit.filepath.encode()).hexdigest() for fit in fits}
    metadata = {fit.filepath: ExperimentalMetadata(observed_potential_v=fit.voltage) for fit in fits}
    return bind_slope_results(
        spots, bases, run_id="ss1", raw_sha256_by_record=raw, metadata_by_record=metadata
    )


def _band_with_file_name_ordered_fallback():
    fits_a, provenance_a = _matrix("A", "valid")
    fits_b, provenance_b = _matrix("B", "missing")
    # Pipeline fits arrive in record-id (file-name) order.
    fits_b = sorted(fits_b, key=lambda fit: fit.filepath)
    return fits_a + fits_b, (provenance_a, provenance_b)


def test_spot_without_covariance_joins_the_band_target() -> None:
    fits, provenances = _band_with_file_name_ordered_fallback()
    batch = _bind(fits, provenances, location_free_order=True)

    assert len({row.inference.target_id for row in batch.spot_slopes}) == 1
    assert [len(group) for group in batch.compatible_groups] == [2]
    designs = {
        binding["row_identity"][5]: list(binding["target"]["design"]["potentials_v"])
        for binding in batch.bindings
    }
    assert designs["A"] == designs["B"] == sorted(designs["A"])


def test_fallback_order_keeps_slope_bits_and_legacy_order() -> None:
    fits, provenances = _band_with_file_name_ordered_fallback()
    current = _bind(fits, provenances, location_free_order=True)
    legacy = _bind(fits, provenances, location_free_order=False)

    def slope_bits(batch):
        return {row.spot_id: float(row.slope).hex() for row in batch.spot_slopes}

    assert slope_bits(current) == slope_bits(legacy)
    # The frozen legacy policy keeps its archived file-name axis order.
    assert [len(group) for group in legacy.compatible_groups] == [1, 1]


def test_fallback_axes_reject_fits_outside_the_objective_rows() -> None:
    fits, (_provenance_a, provenance_b) = _band_with_file_name_ordered_fallback()
    stray = replace(fits[-1], filepath="X:/elsewhere/stray.asc")
    with pytest.raises(ValueError, match="missing from its objective rows"):
        fallback_center_axis_ids(provenance_b, [*fits, stray], "region-1")
    legacy_axes = fallback_center_axis_ids(
        provenance_b, [*fits, stray], "region-1", location_free_order=False
    )
    assert legacy_axes[-1][3] == "X:/elsewhere/stray.asc"


def _rebind_graph_fixture(fixture, fits, *, location_free_order, region_fits=None):
    region = fixture.result.region_results[0]
    bases: dict = {}
    slopes, covariance, _aggregates = compute_correlated_slope_inference(
        "region-a", "pseudo_voigt_2", fits, region.final_fit_provenance,
        basis_collector=bases, location_free_order=location_free_order,
    )
    parsed = fixture.kwargs["parsed_basis"]
    batch = bind_slope_results(
        slopes, bases, run_id="graph-test-run",
        raw_sha256_by_record={fit.filepath: parsed[fit.filepath]["raw_sha256"] for fit in fits},
        metadata_by_record={
            fit.filepath: ExperimentalMetadata(observed_potential_v=fit.voltage) for fit in fits
        },
    )
    aggregates = tuple(
        row for group in batch.compatible_groups for row in aggregate_spot_slopes(group, covariance)
    )
    region = replace(
        region, fits=tuple(region_fits or fits), spot_slopes=batch.spot_slopes,
        slope_covariance=covariance, aggregate_slopes=aggregates,
    )
    fixture.result = replace(fixture.result, region_results=(region,))
    fixture.kwargs["bindings"] = list(batch.bindings)
    return batch


@pytest.mark.parametrize("location_free_order", [True, False])
def test_graph_accepts_only_the_plan_policy_axis_order(tmp_path, location_free_order) -> None:
    fixture = _fixture(tmp_path, covariance_kind="missing")
    assert fixture.result.plan.schema_version != 1
    # Fits in an order that differs from the objective rows.
    fits = list(reversed(fixture.result.region_results[0].fits))
    batch = _rebind_graph_fixture(fixture, fits, location_free_order=location_free_order)
    potentials = [float.fromhex(axis[2]) for axis in batch.bindings[0]["basis"]["center_axis_order"]]
    assert (potentials == sorted(potentials)) is location_free_order
    if location_free_order:
        assert _write(fixture, tmp_path / "report").provenance_graph.nodes
    else:
        # File-name axis order on a staged plan is the SS-1 split; the graph rejects it.
        with pytest.raises(ValueError, match="Bound center axes differ"):
            _write(fixture, tmp_path / "report")
