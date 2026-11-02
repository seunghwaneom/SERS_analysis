"""M3 keeps the conditional GLS of the SPOTs that carry slope covariance.

When some SPOTs of one band have no center covariance (multi-basin fits), the
band's group summary falls back to an equal-weight mean without an interval.
The SPOTs with covariance still support their own GLS interval; it is reported
as a separate, labelled receipt that names the omitted SPOTs.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.analysis import aggregate_spot_slopes, compute_correlated_slope_inference
from sers_core.publication_metadata import ExperimentalMetadata
from sers_core.stark_publication_run import covariance_subset_summary
from sers_core.stark_slope_binding import bind_slope_results
from sers_core.types import CenterCovariance, CenterCovarianceOrderEntry
from tests.test_analysis import _correlated_slope_fixture
from tests.test_ss1_fallback_axis_order import VOLTAGES, _matrix


def _shifted(fits, slope_shift):
    return [replace(fit, components=tuple(
        replace(component, center_cm1=component.center_cm1 + slope_shift * fit.voltage)
        for component in fit.components)) for fit in fits]


def _scaled(provenance, factor):
    center = provenance.center_covariance
    if center is None or factor == 1.0:
        return provenance
    return replace(provenance, center_covariance=replace(center, values=np.asarray(center.values) * factor))


def _band(kinds, scales=None):
    """One band over SPOTs with the given center-covariance kinds and distinct slopes.

    ``scales`` multiplies a SPOT's center covariance, so covered SPOTs can carry
    unequal slope variances and GLS weights differ from an equal mean.
    """
    fits, provenances = [], []
    for index, (spot, kind) in enumerate(kinds):
        spot_fits, provenance = _matrix(spot, kind)
        fits.extend(_shifted(spot_fits, 0.7 * index))
        provenances.append(_scaled(provenance, (scales or {}).get(spot, 1.0)))
    return _bound(fits, provenances)


def _bound(fits, provenances):
    bases: dict = {}
    spots, covariance, _ = compute_correlated_slope_inference(
        "region-1", "pseudo_voigt_1", fits, tuple(provenances), basis_collector=bases)
    batch = bind_slope_results(
        spots, bases, run_id="m3-subset",
        raw_sha256_by_record={fit.filepath: sha256(fit.filepath.encode()).hexdigest() for fit in fits},
        metadata_by_record={fit.filepath: ExperimentalMetadata(observed_potential_v=fit.voltage) for fit in fits})
    (group,) = batch.compatible_groups
    return list(group), covariance


def _subset(group, covariance):
    declarations = [ExperimentalMetadata() for _ in group]
    hashes = [(sha256(row.spot_id.encode()).hexdigest(),) for row in group]
    return covariance_subset_summary(group, covariance, declarations, hashes)


def test_subset_is_the_gls_of_the_covariance_spots_and_names_the_rest() -> None:
    group, covariance = _band((("A", "valid"), ("B", "missing"), ("C", "valid")), scales={"C": 4.0})
    subset = _subset(group, covariance)

    assert [row[5] for row in subset["ordered_member_ids"]] == ["A", "C"]
    assert [row[5] for row in subset["omitted_member_ids"]] == ["B"]
    assert subset["omitted_reasons"] == ["correlated_center_covariance_unavailable"]
    summary = subset["native_observed"]
    assert summary["aggregate_kind"] == "native_weight_gls"
    assert summary["aggregate_target"] == "covariance_bearing_observed_spot_slopes"
    assert summary["interval_status"] == "conditional_plugin" and summary["confidence_level"] == .95
    assert subset["covariance_id"] == subset["input"]["covariance_id"] is not None
    # Same estimator as the observed-aggregate GLS over the covariance SPOTs alone,
    # which is what M3 reported before those SPOTs shared a target with the rest.
    (reference,) = aggregate_spot_slopes([row for row in group if row.spot_id != "B"], covariance)
    assert reference.method == "correlated_gls_spot_slopes"
    np.testing.assert_allclose(summary["mean"], reference.mean_slope, rtol=1e-12)
    np.testing.assert_allclose(summary["standard_error"], reference.standard_error, rtol=1e-12)
    np.testing.assert_allclose(summary["interval"], reference.interval_95, rtol=1e-12)
    assert len({round(row.slope, 9) for row in group}) == 3
    # Unequal variances: GLS weights follow precision, so an equal mean would fail here.
    variances = {row.spot_id: row.standard_error ** 2 for row in group if row.spot_id != "B"}
    precision = np.asarray([1 / variances["A"], 1 / variances["C"]])
    np.testing.assert_allclose(summary["weights"], precision / precision.sum(), rtol=1e-12)
    assert abs(summary["weights"][0] - summary["weights"][1]) > .5
    assert summary["conditioning"] == "supplied_slope_covariance_block_of_covariance_available_spots"


def _shared_matrix(spots, scale_by_spot):
    """One voltage matrix holding several SPOTs, so their slopes are correlated."""
    fits, (provenance,), covariance = _correlated_slope_fixture(spots=spots, voltages=VOLTAGES, covariance_kind="valid")
    matrix_id = sha256("+".join(spots).encode()).hexdigest()

    def record_id(entry):
        voltage = float.fromhex(entry.voltage_hex)
        return f"X:/Au-PhCN/SPOT {entry.spot_id}/Au-PhCN_{entry.spot_id}_{voltage:+.1f}V_{entry.record_id[-2:]}.asc"

    entries = tuple(CenterCovarianceOrderEntry(matrix_id, entry.spot_id, entry.voltage_hex, record_id(entry),
                                               entry.candidate_id, entry.component_id)
                    for entry in provenance.center_covariance.order)
    root = np.sqrt([scale_by_spot.get(entry.spot_id, 1.0) for entry in entries])
    center = CenterCovariance(covariance * np.outer(root, root), entries, provenance.center_covariance.source,
                              provenance.center_covariance.method, provenance.center_covariance.condition_number)
    provenance = replace(provenance, matrix_id=matrix_id, objective_row_ids=tuple(entry.identity[:4] for entry in entries),
                         center_covariance=center, center_covariance_axis_ids=center.scalar_identity)
    fits = [replace(fit, filepath=entry.record_id, global_fit_id=matrix_id,
                    components=tuple(replace(component, center_cm1=component.center_cm1
                                             + (1.4 if entry.spot_id == "C" else 0.0) * fit.voltage)
                                     for component in fit.components))
            for fit, entry in zip(fits, entries, strict=True)]
    return fits, provenance


def test_subset_keeps_the_cross_spot_covariance_of_spots_sharing_a_matrix() -> None:
    fits_ac, provenance_ac = _shared_matrix(("A", "C"), {"C": 3.0})
    fits_b, provenance_b = _matrix("B", "missing")
    group, covariance = _bound(fits_ac + _shifted(fits_b, 0.7), [provenance_ac, provenance_b])
    subset = _subset(group, covariance)

    covered = np.asarray(subset["input"]["covariance"])
    assert covered.shape == (2, 2) and abs(covered[0, 1]) > 1e-6 * np.sqrt(covered[0, 0] * covered[1, 1])
    (reference,) = aggregate_spot_slopes([row for row in group if row.spot_id != "B"], covariance)
    summary = subset["native_observed"]
    np.testing.assert_allclose(summary["mean"], reference.mean_slope, rtol=1e-12)
    np.testing.assert_allclose(summary["standard_error"], reference.standard_error, rtol=1e-12)
    np.testing.assert_allclose(summary["interval"], reference.interval_95, rtol=1e-12)
    np.testing.assert_allclose(summary["weights"], reference.aggregation.actual_weights, rtol=1e-12)
    # A diagonal-only GLS would give different weights once the slopes covary.
    diagonal = 1 / np.diag(covered)
    assert not np.allclose(summary["weights"], diagonal / diagonal.sum(), rtol=1e-6)


@pytest.mark.parametrize("kinds", [
    (("A", "valid"), ("C", "valid")),                       # whole group has covariance
    (("A", "valid"), ("B", "missing")),                     # one covered SPOT is no GLS
    (("A", "missing"), ("B", "missing"), ("C", "missing")),  # nothing to summarize
])
def test_no_subset_unless_two_covered_and_one_omitted(kinds) -> None:
    group, covariance = _band(kinds)
    assert _subset(group, covariance) is None


@pytest.mark.parametrize("legacy", [False, True])
def test_publication_binding_attaches_the_subset_for_staged_plans_only(tmp_path, legacy) -> None:
    from sers_core.stark_inference_figures import build_stark_inference_figures
    from sers_core.stark_publication_run import _context_payload, bind_publication_result
    from tests.test_stark_publication_graph import _fixture

    fixture = _fixture(tmp_path)
    region = fixture.result.region_results[0]
    choice = region.final_decision.choice
    choice_id = f"{choice.family}_{choice.component_count}"
    fits, provenances = [], []
    for index, (spot, kind) in enumerate((("A", "valid"), ("B", "missing"), ("C", "valid"))):
        spot_fits, provenance = _matrix(spot, kind)
        fits.extend(replace(fit, region_id=region.region.region_id) for fit in _shifted(spot_fits, 0.7 * index))
        provenances.append(replace(provenance, choice_id=choice_id))
    result = replace(fixture.result, region_results=(
        replace(region, fits=tuple(fits), final_fit_provenance=tuple(provenances)),))
    if legacy:
        result = replace(result, plan=replace(result.plan, schema_version=1))
    raw = {fit.filepath: sha256(fit.filepath.encode()).hexdigest() for fit in fits}
    metadata = {fit.filepath: ExperimentalMetadata(observed_potential_v=fit.voltage) for fit in fits}
    bound, bindings, _trends, hierarchies = bind_publication_result(
        result, run_id="m3-subset", raw_hashes=raw, metadata=metadata)

    (entry,) = hierarchies
    assert entry["summary"]["native_observed"]["aggregate_kind"] == "equal_observed_fallback"
    if legacy:
        # The frozen legacy policy keeps its archived hierarchy receipts.
        assert "covariance_subset" not in entry
        return
    assert [row[5] for row in entry["covariance_subset"]["ordered_member_ids"]] == ["A", "C"]
    context = _context_payload(bound, bindings, [], hierarchies, {"status": "not_run"}, [], {}, "m3-subset")
    (asset,) = build_stark_inference_figures(context, panel_ids=("M3",))
    labels = [row["label"] for row in asset.source_rows if row["row_kind"] == "summary"]
    assert labels == ["Equal fallback\n(group covariance incomplete)", "Equal observed", "Population target",
                      "GLS, covariance-available\nSPOTs only (2 of 3)"]


def test_no_subset_when_the_covered_gls_itself_fails() -> None:
    group, covariance = _band((("A", "valid"), ("B", "missing"), ("C", "valid")))
    singular = SimpleNamespace(order=covariance.order, source=covariance.source,
                               values=np.ones_like(np.asarray(covariance.values)))
    assert _subset(group, singular) is None


def test_an_unusable_covered_block_drops_the_optional_receipt_instead_of_the_run() -> None:
    group, covariance = _band((("A", "valid"), ("B", "missing"), ("C", "valid")))
    values = np.asarray(covariance.values, dtype=float).copy()
    values[0, 1] += 1.0  # asymmetric: HierarchySlopeInput rejects it
    asymmetric = SimpleNamespace(order=covariance.order, source=covariance.source, values=values)
    assert _subset(group, asymmetric) is None


def test_a_spot_with_its_own_interval_outside_the_joint_block_names_that_reason() -> None:
    group, covariance = _band((("A", "valid"), ("B", "missing"), ("C", "valid"), ("D", "valid")))
    # D keeps its own interval but its matrix's joint slope block was unusable,
    # so it is absent from the slope covariance.
    keep = [index for index, entry in enumerate(covariance.order) if entry.identity[5] != "D"]
    trimmed = SimpleNamespace(order=tuple(covariance.order[index] for index in keep), source=covariance.source,
                              values=np.asarray(covariance.values)[np.ix_(keep, keep)])
    subset = _subset(group, trimmed)
    reasons = dict(zip((row[5] for row in subset["omitted_member_ids"]), subset["omitted_reasons"]))
    assert next(row for row in group if row.spot_id == "D").status == "slope_included"
    assert reasons == {"B": "correlated_center_covariance_unavailable", "D": "joint_slope_covariance_unusable"}
    assert [row[5] for row in subset["ordered_member_ids"]] == ["A", "C"]


def test_subset_does_not_depend_on_the_slope_covariance_order() -> None:
    group, covariance = _band((("A", "valid"), ("B", "missing"), ("C", "valid")))
    order = list(reversed(range(len(covariance.order))))
    permuted = SimpleNamespace(order=tuple(covariance.order[index] for index in order), source=covariance.source,
                               values=np.asarray(covariance.values)[np.ix_(order, order)])
    assert _subset(group, permuted) == _subset(group, covariance)
