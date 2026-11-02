"""Slope output order must not depend on where the data folder sits.

Relocating or renaming folders changes matrix ids, record ids and candidate ids
(they hash absolute paths) but never the fitted content.  These tests feed the
same fitted centres and centre covariances under two label sets and require the
same spot-slope, slope-covariance and aggregate order, with bit-identical numbers.
"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from sers_core.analysis import aggregate_spot_slopes, compute_correlated_slope_inference
from sers_core.types import (
    CenterCovariance,
    CenterCovarianceOrderEntry,
    FitResult,
    MatrixFitProvenance,
    PeakComponentFit,
    SlopeCovariance,
)


_REGION_ID = "region-1"
_CHOICE_ID = "pseudo_voigt_2"
_VOLTAGES = (-0.4, -0.2, 0.0, 0.2, 0.4)
_SOURCE = "winning_full_native_grid_weighted_jacobian"

# Two label sets for the same fitted content.  Matrix ids are chosen so that the
# path-hash sort order differs between the locations, and the candidate ids of
# the lower- and higher-centre components sort in opposite directions.
_HERE = {
    "root": "G:/lab/Au-PhCN",
    "folder": "SPOT {spot}",
    "candidates": ("cand-x-9f", "cand-x-1a"),
}
_MOVED = {
    "root": "D:/data-0/copied run",
    "folder": "renamed {spot} folder",
    "candidates": ("cand-y-1a", "cand-y-9f"),
}


def _matrix_id(digit: int) -> str:
    return str(digit) * 64


def _matrix(
    spot: str,
    content_index: int,
    matrix_id: str,
    labels: dict[str, object],
) -> tuple[list[FitResult], MatrixFitProvenance]:
    """One spot's global voltage-set fit with two components per spectrum."""

    rng = np.random.default_rng(1000 + content_index)
    folder = str(labels["folder"]).format(spot=spot)
    rows = tuple(
        (
            matrix_id,
            spot,
            float(np.float64(voltage)).hex(),
            f"{labels['root']}/{folder}/{content_index} {voltage:+.1f}V r{replicate}.asc",
        )
        for voltage in _VOLTAGES
        for replicate in range(2)
    )
    suffixes = tuple(
        (candidate_id, f"component-{rank}-{candidate_id}")
        for rank, candidate_id in enumerate(labels["candidates"])
    )
    order = tuple(CenterCovarianceOrderEntry(*row, *suffix) for row in rows for suffix in suffixes)
    loadings = rng.normal(0.0, 0.08, size=(len(order), len(order)))
    covariance = np.diag(rng.uniform(0.2, 0.9, size=len(order))) + loadings @ loadings.T
    center_covariance = CenterCovariance(
        covariance, order, _SOURCE, "dense", float(np.linalg.cond(covariance))
    )
    provenance = MatrixFitProvenance(
        matrix_id=matrix_id,
        matrix_input_sha256=sha256(f"{matrix_id}/input".encode()).hexdigest(),
        assessment_input_sha256=sha256(f"{matrix_id}/assessment".encode()).hexdigest(),
        choice_id=_CHOICE_ID,
        fit_status="fit_success",
        decision_status="recommended",
        objective_row_ids=rows,
        center_covariance=center_covariance,
        covariance_method="dense",
        covariance_source=_SOURCE,
        used_all_active_native_points=True,
        center_covariance_axis_ids=center_covariance.scalar_identity,
    )
    slopes = (2.0 + 0.37 * content_index, -1.0 - 0.21 * content_index)
    fits = []
    for row in rows:
        record_id, voltage = row[3], float.fromhex(row[2])
        components = tuple(
            PeakComponentFit(
                component_id=component_id,
                candidate_id=candidate_id,
                height=100.0,
                center_cm1=base + slope * voltage + rng.normal(0.0, 0.05),
                sigma_cm1=2.0,
                eta=0.5,
                asymmetry=None,
                fwhm_cm1=4.0,
                standard_errors=(),
            )
            for (candidate_id, component_id), base, slope in zip(
                suffixes, (2225.0, 2240.0), slopes, strict=True
            )
        )
        fits.append(
            FitResult(
                filepath=record_id,
                region_id=_REGION_ID,
                region_bounds_cm1=(2200.0, 2260.0),
                model_family="pseudo_voigt",
                components=components,
                parameter_order=(),
                covariance=None,
                success=True,
                error=None,
                voltage=voltage,
                is_voltage_applied=True,
                spot_folder=folder,
                spot_letter=spot,
                fit_strategy="global_voltage_set",
                global_fit_id=matrix_id,
            )
        )
    return fits, provenance


def _run(
    spots: tuple[str, ...],
    matrix_digits: tuple[int, ...],
    labels: dict[str, object],
    *,
    reverse_inputs: bool = False,
):
    fits: list[FitResult] = []
    provenances: list[MatrixFitProvenance] = []
    for content_index, (spot, digit) in enumerate(zip(spots, matrix_digits, strict=True)):
        matrix_fits, provenance = _matrix(spot, content_index, _matrix_id(digit), labels)
        fits.extend(matrix_fits)
        provenances.append(provenance)
    if reverse_inputs:
        fits.reverse()
        provenances.reverse()
    return compute_correlated_slope_inference(_REGION_ID, _CHOICE_ID, fits, tuple(provenances))


def _hex(value: float | None) -> str | None:
    return None if value is None else float(value).hex()


def _location_free(output, labels: dict[str, object]) -> dict[str, object]:
    """Project an output onto positions and content only (labels removed)."""

    spots, covariance, aggregates = output
    rank = {candidate_id: index for index, candidate_id in enumerate(labels["candidates"])}
    by_identity = {row.identity: row for row in spots}
    assert covariance is not None
    return {
        "rows": [
            (row.spot_id, rank[row.candidate_id], row.status, _hex(row.slope), _hex(row.standard_error))
            for row in spots
        ],
        "covariance_order": [
            (entry.spot_id, rank[entry.candidate_id], _hex(by_identity[entry.identity].slope))
            for entry in covariance.order
        ],
        "covariance_values": [[_hex(value) for value in row] for row in covariance.values],
        "aggregates": [
            (
                rank[item.candidate_id], item.status, item.method,
                _hex(item.mean_slope), _hex(item.standard_error), _hex(item.between_spot_sd),
                tuple(_hex(weight) for weight in item.aggregation.actual_weights),
                tuple(
                    (by_identity[member].spot_id, _hex(by_identity[member].slope))
                    for member in item.aggregation.ordered_member_ids
                ),
            )
            for item in aggregates
        ],
    }


@pytest.mark.parametrize(
    ("spots", "here_digits", "moved_digits"),
    (
        (("A", "B", "C"), (3, 1, 2), (1, 2, 3)),
        (("A", "B", "C", "D", "E", "F"), (6, 4, 1, 5, 2, 3), (1, 2, 3, 4, 5, 6)),
        # Two SPOT A folders (SPOTA1, SPOTA2): only fitted content separates them.
        (("A", "A", "B", "C"), (2, 1, 4, 3), (1, 2, 3, 4)),
    ),
)
def test_relocated_labels_keep_slope_order_and_aggregate_bits(
    spots: tuple[str, ...], here_digits: tuple[int, ...], moved_digits: tuple[int, ...]
) -> None:
    here = _run(spots, here_digits, _HERE)
    moved = _run(spots, moved_digits, _MOVED, reverse_inputs=True)

    assert _location_free(moved, _MOVED) == _location_free(here, _HERE)
    np.testing.assert_array_equal(moved[1].values, here[1].values)
    # Blocks follow SPOT ids, rows inside a block follow the fitted-centre
    # component index, and aggregates follow the first row of each component.
    assert [(row.spot_id, row.component_id.split("-")[1]) for row in here[0]] == [
        (spot, rank) for spot in sorted(spots) for rank in ("0", "1")
    ]
    assert [item.component_id.split("-")[1] for item in here[2]] == ["0", "1"]
    assert all(item.status == "aggregate_slope_available" for item in here[2])
    assert all(item.valid_spot_count == len(spots) for item in here[2])


def test_within_matrix_rows_follow_component_rank_not_candidate_id() -> None:
    here = _run(("A",), (1,), _HERE)
    moved = _run(("A",), (1,), _MOVED)

    assert _location_free(moved, _MOVED) == _location_free(here, _HERE)
    assert [row.candidate_id for row in here[0]] == list(_HERE["candidates"])
    assert [row.candidate_id for row in moved[0]] == list(_MOVED["candidates"])
    assert abs(float(here[1].values[0, 1])) > 0.0


def test_archived_matrix_id_order_still_replays_exactly() -> None:
    """Aggregates persisted in the old matrix_id order must still validate."""

    from sers_core.reporting import (
        _plain_json,
        _slope_covariance_payload,
        _spot_slope_payload,
        _validate_aggregate_provenance,
    )

    spots, covariance, aggregates = _run(("A", "B", "C"), (3, 1, 2), _HERE)
    assert covariance is not None
    # Previous releases emitted rows sorted by matrix_id and then candidate_id.
    archived_rows = tuple(sorted(
        spots, key=lambda row: (row.matrix_id, row.candidate_id, row.component_id, row.spot_id)
    ))
    position = {entry.identity: index for index, entry in enumerate(covariance.order)}
    permutation = [position[row.identity] for row in archived_rows if row.identity in position]
    archived_covariance = SlopeCovariance(
        np.asarray(covariance.values)[np.ix_(permutation, permutation)],
        tuple(covariance.order[index] for index in permutation),
        covariance.source,
        covariance.interval_type,
    )
    archived_aggregates = aggregate_spot_slopes(archived_rows, archived_covariance)
    current = {item.component_id: item.aggregation.to_dict() for item in aggregates}
    assert any(
        item.aggregation.to_dict() != current[item.component_id] for item in archived_aggregates
    )

    for rows, slope_covariance, persisted in (
        (archived_rows, archived_covariance, archived_aggregates),
        (spots, covariance, aggregates),
    ):
        region = {
            "spot_slopes": [_spot_slope_payload(row, slope_covariance) for row in rows],
            "slope_covariance": _slope_covariance_payload(slope_covariance),
            "aggregate_slopes": [_plain_json(item) for item in reversed(persisted)],
        }
        _validate_aggregate_provenance(region, "archived region")


def test_matrices_without_center_covariance_are_ordered_by_content() -> None:
    """Matrices without centre covariance use the same location-free block order."""

    def without_covariance(labels, digits, reverse_inputs=False):
        fits: list[FitResult] = []
        provenances: list[MatrixFitProvenance] = []
        for content_index, (spot, digit) in enumerate(zip(("A", "B", "C"), digits, strict=True)):
            matrix_fits, provenance = _matrix(spot, content_index, _matrix_id(digit), labels)
            fits.extend(matrix_fits)
            provenances.append(replace(
                provenance, center_covariance=None, covariance_method=None,
                covariance_source=None, center_covariance_axis_ids=(),
            ))
        if reverse_inputs:
            provenances.reverse()
        return compute_correlated_slope_inference(_REGION_ID, _CHOICE_ID, fits, tuple(provenances))

    here = without_covariance(_HERE, (3, 1, 2))
    moved = without_covariance(_MOVED, (1, 2, 3), reverse_inputs=True)
    rank_here = {candidate: index for index, candidate in enumerate(_HERE["candidates"])}
    rank_moved = {candidate: index for index, candidate in enumerate(_MOVED["candidates"])}

    assert here[1] is None and moved[1] is None
    assert [
        (row.spot_id, rank_moved[row.candidate_id], _hex(row.slope)) for row in moved[0]
    ] == [
        (row.spot_id, rank_here[row.candidate_id], _hex(row.slope)) for row in here[0]
    ]
    assert [
        (rank_moved[item.candidate_id], _hex(item.mean_slope), _hex(item.between_spot_sd))
        for item in moved[2]
    ] == [
        (rank_here[item.candidate_id], _hex(item.mean_slope), _hex(item.between_spot_sd))
        for item in here[2]
    ]
