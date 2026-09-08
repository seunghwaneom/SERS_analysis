"""Evaluate the frozen real-data comparison without fitting or discovery."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Final, Literal, assert_never

import numpy as np

from .fitters import standardized_residual_diagnostics
from .nir_publication_real_bootstrap import (
    PairedValue, bootstrap_lower_bound, cluster_membership,
    relative_median_improvement,
)
from .nir_publication_real_types import (
    BaselineSensitivityEvidence, BootstrapProvenance,
    CandidateAlternative, ComparatorIdentity, FailureSeparation, MetricId,
    MetricResult, OriginalComparator, PairingProvenance, RealComparisonInput,
    RealComparisonResult, RegionIdentity, ValiditySeparation,
)
from .nir_publication_real_protocol import RealProtocol, parse_real_protocol

REAL_METRIC_IDS: Final = (
    "real_optimizer_completions", "real_no_eligible_regions",
    "real_unresolved_regions", "real_baseline_sensitive_regions",
    "real_lag_flag_ratio", "real_other_flag_ratio_max",
    "real_residual_mean_improvement", "real_residual_lag_improvement",
    "paired_improvement_supported",
)
REFERENCE_FLAGS: Final = {"lag": 4442, "mean": 2357, "std": 1685, "max": 1158}
RealComparisonErrorReason = Literal["duplicate_identity", "invalid_residual_evidence"]


class RealComparisonError(ValueError):
    """Real-data evidence violates a frozen identity or residual contract."""

    def __init__(self, reason: RealComparisonErrorReason, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class _MetricEvidence:
    metric_id: str
    value: int | float | None
    denominators: tuple[tuple[str, int], ...]
    reasons: tuple[str, ...] = ()


def _metric(spec: RealProtocol, evidence: _MetricEvidence) -> MetricResult:
    threshold = spec.thresholds[evidence.metric_id]
    direction = spec.directions[evidence.metric_id]
    passed = False
    if evidence.value is not None and not evidence.reasons:
        match direction:
            case "minimum":
                passed = evidence.value >= threshold
            case "maximum":
                passed = evidence.value <= threshold
            case unreachable:
                assert_never(unreachable)
    return MetricResult(
        MetricId(evidence.metric_id), evidence.value, threshold, direction,
        passed, evidence.denominators, evidence.reasons,
    )


def _unique(reasons: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(reasons))


def evaluate_real_comparison(request: RealComparisonInput) -> RealComparisonResult:
    """Score frozen ORIGINAL comparators against already-fitted candidate evidence."""
    protocol = request.protocol
    originals = request.originals
    candidates = request.candidates
    baseline_sensitivity = request.baseline_sensitivity
    spec = parse_real_protocol(protocol, REAL_METRIC_IDS)
    original_by_id = {row.identity: row for row in originals}
    candidate_by_id = {row.identity: row for row in candidates}
    if len(original_by_id) != len(originals) or len(candidate_by_id) != len(candidates):
        raise RealComparisonError("duplicate_identity", "Comparator identities must be unique.")
    expected_regions = {row.identity.region for row in originals}
    legacy_identities = {
        ComparatorIdentity(row.identity.record_id, row.identity.cohort_id, row.identity.region_id, model)
        for row in originals for model in row.expected_models
    }
    additional = tuple(sorted(set(candidate_by_id) - legacy_identities))
    missing_rows = tuple(sorted(set(original_by_id) - set(candidate_by_id)))
    missing_alternatives = legacy_identities - set(candidate_by_id)
    integrity: list[str] = []
    if len(originals) != spec.reference_rows:
        integrity.append("reference_fit_record_denominator_mismatch")
    if len(expected_regions) != spec.reference_regions:
        integrity.append("reference_region_denominator_mismatch")
    if missing_rows:
        integrity.append("missing_candidate_row")
    if missing_alternatives:
        integrity.append("missing_candidate_alternative")

    legacy_regions: dict[RegionIdentity, list[CandidateAlternative]] = defaultdict(list)
    for row in candidates:
        if row.identity in legacy_identities:
            legacy_regions[row.identity.region].append(row)
    no_eligible = sum(
        not any(row.legacy_hard_eligible for row in legacy_regions[region])
        for region in expected_regions
    )

    sensitivity_by_region: dict[RegionIdentity, BaselineSensitivityEvidence] | None = None
    sensitivity_reasons: tuple[str, ...] = ()
    if baseline_sensitivity is None:
        sensitivity_reasons = ("fresh_candidate_discovery_evidence_required",)
    else:
        parsed = {row.region: row for row in baseline_sensitivity}
        if len(parsed) != len(baseline_sensitivity) or set(parsed) != expected_regions:
            sensitivity_reasons = ("fresh_candidate_discovery_scope_mismatch",)
        elif not all(row.fresh_candidate_discovery for row in parsed.values()):
            sensitivity_reasons = ("fresh_candidate_discovery_evidence_required",)
        else:
            sensitivity_by_region = parsed
    integrity.extend(sensitivity_reasons)

    mean_values: list[PairedValue] = []
    mean_originals: list[OriginalComparator] = []
    lag_values: list[PairedValue] = []
    lag_originals: list[OriginalComparator] = []
    flag_counts = {name: 0 for name in REFERENCE_FLAGS}
    numerical: list[str] = []
    for identity, original in original_by_id.items():
        candidate = candidate_by_id.get(identity)
        if not original.fit_succeeded or original.residual is None or original.sigma is None:
            continue
        if candidate is None:
            continue
        if not candidate.fit_succeeded or candidate.residual is None:
            numerical.append("candidate_fit_failed")
            continue
        if candidate.residual.observed is not original.residual.observed:
            raise RealComparisonError(
                "invalid_residual_evidence",
                f"Candidate does not retain the ORIGINAL raw-observation reference for {identity!r}.",
            )
        original_diagnostic = standardized_residual_diagnostics(
            original.residual.observed, original.residual.predicted, original.sigma,
        )
        candidate_diagnostic = standardized_residual_diagnostics(
            original.residual.observed, candidate.residual.predicted, original.sigma,
        )
        mean_values.append(PairedValue(abs(original_diagnostic.mean_standardized), abs(candidate_diagnostic.mean_standardized)))
        mean_originals.append(original)
        original_lag = original_diagnostic.lag1_autocorrelation
        candidate_lag = candidate_diagnostic.lag1_autocorrelation
        if original_lag is None or candidate_lag is None:
            numerical.append("undefined_lag_pair")
        else:
            lag_values.append(PairedValue(abs(original_lag), abs(candidate_lag)))
            lag_originals.append(original)
        candidate_flags = set(candidate_diagnostic.flags)
        flag_counts["mean"] += "residual_mean" in candidate_flags
        flag_counts["std"] += "residual_std" in candidate_flags
        flag_counts["lag"] += "residual_lag1_autocorrelation" in candidate_flags
        flag_counts["max"] += "residual_max_abs" in candidate_flags

    mean_paired = tuple(mean_values)
    lag_paired = tuple(lag_values)
    mean_improvement = relative_median_improvement(
        np.asarray([row.original for row in mean_paired]),
        np.asarray([row.candidate for row in mean_paired]),
    ) if mean_paired else None
    lag_improvement = relative_median_improvement(
        np.asarray([row.original for row in lag_paired]),
        np.asarray([row.candidate for row in lag_paired]),
    ) if lag_paired else None
    mean_clusters = cluster_membership(tuple(mean_originals))
    lag_clusters = cluster_membership(tuple(lag_originals))
    mean_lower = bootstrap_lower_bound(mean_paired, mean_clusters, spec.bootstrap)
    lag_lower = bootstrap_lower_bound(lag_paired, lag_clusters, spec.bootstrap)

    unresolved: int | None = None
    if sensitivity_by_region is not None:
        unresolved = sum(
            any(row.legacy_hard_eligible and (row.unresolved_peak_count or 0) > 0 for row in legacy_regions[region])
            for region in expected_regions
            if not sensitivity_by_region[region].sensitive
        )
    baseline_count = None if sensitivity_by_region is None else sum(row.sensitive for row in sensitivity_by_region.values())
    row_integrity = _unique([
        reason for reason in integrity
        if reason in ("reference_fit_record_denominator_mismatch", "missing_candidate_row")
    ])
    region_integrity = _unique([
        reason for reason in integrity
        if reason in ("reference_region_denominator_mismatch", "missing_candidate_alternative")
    ])
    fit_reasons = row_integrity + (("candidate_fit_failed",) if "candidate_fit_failed" in numerical else ())
    mean_reasons = fit_reasons + (() if mean_improvement is not None else ("mean_improvement_undefined",))
    lag_reasons = fit_reasons + (() if lag_improvement is not None else ("lag_improvement_undefined",))
    denominator_rows = (("reference_fit_rows", spec.reference_rows),)
    denominator_regions = (("reference_regions", spec.reference_regions),)
    ratios = {name: flag_counts[name] / denominator for name, denominator in REFERENCE_FLAGS.items()}
    support_value = None if mean_lower is None or lag_lower is None else int(mean_lower > 0.0 and lag_lower > 0.0)
    metrics = tuple(_metric(spec, evidence) for evidence in (
        _MetricEvidence(REAL_METRIC_IDS[0], sum(candidate_by_id[identity].fit_succeeded for identity in original_by_id if identity in candidate_by_id), denominator_rows, row_integrity),
        _MetricEvidence(REAL_METRIC_IDS[1], no_eligible, denominator_regions, region_integrity),
        _MetricEvidence(REAL_METRIC_IDS[2], unresolved, denominator_regions, region_integrity + sensitivity_reasons),
        _MetricEvidence(REAL_METRIC_IDS[3], baseline_count, denominator_regions, sensitivity_reasons),
        _MetricEvidence(REAL_METRIC_IDS[4], ratios["lag"], (("original_lag_flags", REFERENCE_FLAGS["lag"]),), fit_reasons),
        _MetricEvidence(REAL_METRIC_IDS[5], max(ratios[name] for name in ("mean", "std", "max")), tuple((f"original_{name}_flags", REFERENCE_FLAGS[name]) for name in ("mean", "std", "max")), fit_reasons),
        _MetricEvidence(REAL_METRIC_IDS[6], mean_improvement, denominator_rows + (("common_mean_pairs", len(mean_paired)),), mean_reasons),
        _MetricEvidence(REAL_METRIC_IDS[7], lag_improvement, denominator_rows + (("common_defined_lag_pairs", len(lag_paired)),), lag_reasons),
        _MetricEvidence(REAL_METRIC_IDS[8], support_value, (("bootstrap_replicates", spec.bootstrap.replicates), ("mean_clusters", len(mean_clusters)), ("lag_clusters", len(lag_clusters))), _unique(mean_reasons + lag_reasons)),
    ))
    return RealComparisonResult(
        metrics,
        PairingProvenance(spec.reference_rows, len(mean_paired), len(lag_paired), missing_rows, additional),
        BootstrapProvenance("PCG64 physical-spot cluster with copy links", spec.bootstrap.seed, spec.bootstrap.replicates, spec.level, len(mean_clusters), len(lag_clusters), mean_lower, lag_lower),
        ValiditySeparation(
            sum(row.legacy_hard_eligible for row in candidates if row.identity in legacy_identities),
            sum(row.publication_supported for row in candidates), len(additional),
        ),
        FailureSeparation(_unique(integrity), _unique(numerical)),
    )
