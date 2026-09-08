from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from sers_core import pipeline
_REAL_COMPARISON = pipeline.score_publication_real_comparison
from sers_core.nir_publication_corpus_types import load_frozen_corpus_protocol
from sers_core.nir_publication_real import REAL_METRIC_IDS
from sers_core.nir_publication_real_bootstrap import cluster_membership
from sers_core.nir_publication_real_types import (
    BaselineSensitivityEvidence, CandidateAlternative, CohortId,
    ComparatorIdentity, ContentSha256, ModelIdentity, OriginalComparator,
    PhysicalSpotId, RawArrayReference, RawResidualEvidence, RawSpectrum,
    RealComparisonInput, RecordId, RegionId,
)


def _protocol():
    return load_frozen_corpus_protocol(Path("artifacts/nir-publication/frozen-protocol.json"))


def _reference(record: str) -> RawArrayReference:
    return RawArrayReference(
        "artifacts/nir-publication/diagnostic.json", "a" * 64,
        f"/records/items/{record}/fits/0/arrays/raw_wavenumbers_cm1",
        f"/records/items/{record}/fits/0/arrays/raw_intensities",
    )


def _original(
    record: str, region: str, residual: np.ndarray,
) -> OriginalComparator:
    model = ModelIdentity("pseudo_voigt", 1)
    observed = np.asarray(residual, dtype=np.float64)
    observed.setflags(write=False)
    axis = np.arange(observed.size, dtype=np.float64)
    axis.setflags(write=False)
    predicted = np.zeros(observed.size, dtype=np.float64)
    predicted.setflags(write=False)
    identity = ComparatorIdentity(RecordId(record), CohortId("cohort"), RegionId(region), model)
    return OriginalComparator(
        identity, PhysicalSpotId("spot-a"),
        ContentSha256(record.ljust(64, "0")[:64]), _reference(record),
        RawSpectrum(axis, observed), True, np.ones(observed.size),
        RawResidualEvidence(axis, observed, predicted), (model,),
    )


def _candidate(
    original: OriginalComparator, residual: np.ndarray,
) -> CandidateAlternative:
    source = original.residual
    assert source is not None
    values = np.asarray(residual, dtype=np.float64)
    predicted = source.observed - values
    predicted.setflags(write=False)
    return CandidateAlternative(
        original.identity, True, True,
        RawResidualEvidence(source.axis, source.observed, predicted),
        0, False,
    )


def _score(
    originals: tuple[OriginalComparator, ...],
    candidates: tuple[CandidateAlternative, ...],
    sensitivity: tuple[BaselineSensitivityEvidence, ...] | None = None,
):
    return pipeline.score_publication_real_comparison(
        RealComparisonInput(_protocol(), originals, candidates, sensitivity),
    )


def _metric(result, metric_id: str):
    return next(item for item in result.metrics if item.metric_id == metric_id)


def test_public_seam_preserves_actual_nine_metrics_and_fixed_missing_denominator() -> None:
    # Given: a frozen comparator whose candidate row is missing entirely.
    original = _original("record-a", "region-a", np.asarray([2.0, 1.0, 2.0, 1.0]))

    # When: the public lazy pipeline seam scores the evidence.
    result = _score((original,), ())

    # Then: all actual nine metrics remain and absence is an integrity failure.
    assert tuple(item.metric_id for item in result.metrics) == REAL_METRIC_IDS
    assert result.pairing.expected_rows == 6045
    assert result.pairing.missing_candidate_rows == (original.identity,)
    assert "missing_candidate_row" in result.failures.integrity_failures
    assert "candidate_fit_failed" not in result.failures.numerical_failures
    completions = _metric(result, "real_optimizer_completions")
    assert completions.value == 0
    assert completions.denominators == (("reference_fit_rows", 6045),)
    assert completions.passed is False


def test_mean_uses_common_pair_while_undefined_lag_is_not_fabricated() -> None:
    # Given: both fits have constant standardized residuals with a real mean reduction.
    original = _original("record-a", "region-a", np.asarray([2.0, 2.0, 2.0, 2.0]))
    candidate = _candidate(original, np.asarray([1.0, 1.0, 1.0, 1.0]))

    # When: shared fitter diagnostics score the common raw-observation pair.
    result = _score((original,), (candidate,))

    # Then: mean improves, while mathematically undefined lag remains unavailable.
    assert _metric(result, "real_residual_mean_improvement").value == 0.5
    assert _metric(result, "real_residual_lag_improvement").value is None
    assert "undefined_lag_pair" in result.failures.numerical_failures
    assert "lag_improvement_undefined" in _metric(result, "real_residual_lag_improvement").reasons


def test_added_alternative_is_reported_without_changing_legacy_eligibility() -> None:
    # Given: fixed legacy alternatives are ineligible and a new candidate model is eligible.
    fixed = ModelIdentity("pseudo_voigt", 1)
    legacy = ModelIdentity("asymmetric_pseudo_voigt", 1)
    added = ModelIdentity("pseudo_voigt", 2)
    original = replace(
        _original("record-a", "region-a", np.asarray([3.0, 1.0, 3.0, 1.0])),
        expected_models=(fixed, legacy),
    )
    base = _candidate(original, np.asarray([2.0, 1.0, 2.0, 1.0]))
    candidates = (
        replace(base, legacy_hard_eligible=False),
        replace(
            base,
            identity=ComparatorIdentity(base.identity.record_id, base.identity.cohort_id, base.identity.region_id, legacy),
            legacy_hard_eligible=False, publication_supported=True,
        ),
        replace(
            base,
            identity=ComparatorIdentity(base.identity.record_id, base.identity.cohort_id, base.identity.region_id, added),
            publication_supported=True,
        ),
    )

    # When: legacy-comparable and publication support are scored separately.
    result = _score((original,), candidates)

    # Then: the added row is visible but cannot improve the fixed eligibility comparator.
    assert _metric(result, "real_no_eligible_regions").value == 1
    assert result.validity.legacy_hard_eligible_rows == 0
    assert result.validity.publication_supported_rows == 2
    assert result.validity.additional_candidate_rows == 1
    assert result.pairing.additional_candidate_rows == (candidates[-1].identity,)
    assert "candidate_only_identity" not in result.failures.integrity_failures


def test_sensitivity_requires_explicitly_fresh_candidate_discovery() -> None:
    # Given: sensitivity evidence with the right region but stale discovery provenance.
    original = _original("record-a", "region-a", np.asarray([2.0, 1.0, 2.0, 1.0]))
    stale = (BaselineSensitivityEvidence(original.identity.region, False, "cached", False),)

    # When: the comparison is scored.
    result = _score((original,), (_candidate(original, np.ones(4)),), stale)

    # Then: sensitivity-dependent values are unavailable rather than borrowed from ORIGINAL.
    for metric_id in ("real_baseline_sensitive_regions", "real_unresolved_regions"):
        metric = _metric(result, metric_id)
        assert metric.value is None
        assert "fresh_candidate_discovery_evidence_required" in metric.reasons


def test_seeded_two_thousand_replicate_bootstrap_keeps_spot_and_copy_links() -> None:
    # Given: repeats share a spot, copies share content, and each candidate improves both diagnostics.
    original_values = np.asarray([4.0, 2.0, 4.0, 2.0])
    candidate_values = np.asarray([2.0, 2.1, 2.0, 1.9])
    originals = (
        replace(_original("repeat-a", "r1", original_values), content_sha256=ContentSha256("1" * 64)),
        replace(_original("repeat-b", "r2", original_values), content_sha256=ContentSha256("2" * 64)),
        replace(_original("copy-a", "r3", original_values), physical_spot_id=PhysicalSpotId("spot-b"), content_sha256=ContentSha256("3" * 64)),
        replace(_original("copy-b", "r4", original_values), physical_spot_id=PhysicalSpotId("spot-c"), content_sha256=ContentSha256("3" * 64)),
    )
    sensitivity = tuple(
        BaselineSensitivityEvidence(row.identity.region, False, "fresh-run", True)
        for row in originals
    )

    # When: physical-spot/copy-linked bootstrap scoring runs with the frozen protocol.
    result = _score(
        originals, tuple(_candidate(row, candidate_values) for row in originals),
        sensitivity,
    )

    # Then: linkage preserves rows and the frozen seeded 2,000-replicate bounds are positive.
    assert sorted(map(len, cluster_membership(originals))) == [2, 2]
    assert result.bootstrap.seed == 20260910
    assert result.bootstrap.replicates == 2000
    assert result.bootstrap.mean_improvement_lower is not None
    assert result.bootstrap.mean_improvement_lower > 0.0
    assert result.bootstrap.lag_improvement_lower == 1.0
