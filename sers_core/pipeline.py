from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import logging
from time import perf_counter
from typing import TYPE_CHECKING, Callable, Mapping, TypedDict

import numpy as np

from .analysis import build_group_maps, build_summaries, compute_correlated_slope_inference
from .candidate_discovery import discover_peak_candidates_from_background, record_content_digests
from .discovery_background import DiscoveryBackground, _result_for_trace, prepare_discovery_background
from .config import (
    AnalysisConfig,
    _reset_outdated_assessment_policy,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    candidate_region_bounds,
    validate_archived_analysis_plan,
    resolve_analysis_plan,
    validate_analysis_plan_draft,
    validate_resolved_analysis_plan,
)
from .fitters import (
    COVARIANCE_CONDITIONINGS,
    DEFAULT_COVARIANCE_CONDITIONING,
    DEFAULT_NOISE_MODEL,
    DEFAULT_WIDTH_PARAMETRIZATION,
    NOISE_MODELS,
    WIDTH_PARAMETRIZATIONS,
    DEFAULT_VOLTAGE_SOLVER,
    GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
    LEGACY_FIT_POLICY,
    STAGED_FIT_POLICY,
    VOLTAGE_SOLVERS,
    RegionModelInput,
    StagedRegionFitter,
    _voltage_path_snapshot,
    assessment_policy_for_selected_peaks,
    assess_region_models,
    build_region_assessment_scope,
)
from .io import AdmissionResult, load_spectral_data
from .spot_combination import SpotCombinationSpec, build_spot_combination_spec, combine_spot_records
from .preprocess import (
    ProjectBaselineProvider,
    background_match_normalize_records,
    first_difference_mad_sigma,
    full_range_preprocessing_provenance,
    prepare_endpoint_leveled_record,
    prepare_despiked_records,
    prepare_full_range_record,
)
from .types import (
    OptimizerIterationTrace,
    AcquisitionProfile,
    AdmissionLedgerExclusion,
    AdmissionLedgerRecord,
    AdmissionLedgerSnapshot,
    AnalysisPlanDraft,
    BaselineResult,
    BaselineSpec,
    AnalysisResult,
    CancelCheck,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    FitResult,
    FrozenJsonMap,
    MatrixFitProvenance,
    NATIVE_CONTENT_METADATA_FIELDS,
    PeakCandidate,
    RegionAnalysisResult,
    ResolvedAnalysisPlan,
    SelectedRegion,
    SpectralRecord,
    SPECTRAL_RECORD_CONTENT_SCHEMA,
    VoltageSetMatrix,
    canonical_sha256,
    freeze_json_mapping,
    peak_candidate_content_key,
)


AUTO_CONFIRM_BLOCKING_WARNING_CODES = frozenset(
    {
        "multi_start_no_common_basin",
        "multi_start_excess_center_spread",
        "multi_start_excess_fwhm_spread",
        "component_identity_ambiguous",
        "ill_conditioned_covariance",
        "active_parameter_bound",
        "near_crossing",
    }
)


if TYPE_CHECKING:
    from .nir_publication_effect_types import (
        EffectAnalysis, EffectCase, EffectObservation, EffectScoringInput, EffectValidationScore,
    )
    from .nir_publication_archive_types import PublicationArchiveFitRequest
    from .nir_publication_benchmark_types import PublicationBenchmarkFitRequest, PublicationBenchmarkResult
    from .nir_publication_fitting_types import PublicationRegionFitRequest
    from .nir_publication_real_types import RealComparisonInput, RealComparisonResult
    from .nir_publication_recovery_types import (
        RecoveryPredictionRecord, RecoveryScore, RecoveryTruthRecord,
        ValidatedRecoveryProtocolCase,
    )
    from .nir_publication_result import (
        PublicationQuantificationResult,
        PublicationRecordRegionResult,
    )


def fit_publication_archive(
    request: PublicationArchiveFitRequest,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> PublicationQuantificationResult:
    """Fit a frozen publication archive through the lazy archive adapter."""
    from .nir_publication_archive import fit_publication_archive as fit_archive

    return fit_archive(
        request,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )


def fit_publication_benchmark(
    request: PublicationBenchmarkFitRequest,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> PublicationBenchmarkResult:
    """Predict all sealed observations through the publication fitting adapter."""
    from .nir_publication_benchmark import fit_publication_benchmark as fit_benchmark
    return fit_benchmark(request, progress_callback=progress_callback, cancel_check=cancel_check)


def fit_publication_region(
    request: PublicationRegionFitRequest, *, cancel_check: CancelCheck | None = None,
) -> tuple[PublicationRecordRegionResult, ...]:
    """Fit a supplied publication region through the shared numerical adapter."""
    from .nir_publication_fitting import fit_publication_region as fit_region
    return fit_region(request, cancel_check=cancel_check)


def score_publication_recovery(
    truths: tuple[RecoveryTruthRecord, ...],
    predictions: tuple[RecoveryPredictionRecord, ...],
    case: ValidatedRecoveryProtocolCase,
) -> RecoveryScore:
    """Score separately supplied truth and predeclared predictions."""
    from .nir_publication_recovery import score_publication_recovery as score
    return score(truths, predictions, case)


def infer_publication_voltage_effects(
    observations: tuple[EffectObservation, ...], case: EffectCase, interval_level: float,
) -> EffectAnalysis:
    """Infer predeclared physical-spot contrasts without validation truth."""
    from .nir_publication_effect import infer_voltage_effects
    return infer_voltage_effects(observations, case, interval_level)


def score_publication_voltage_effects(request: EffectScoringInput) -> EffectValidationScore:
    """Evaluate the frozen null and known-change effect metrics."""
    from .nir_publication_effect_metrics import score_voltage_effects
    return score_voltage_effects(request)


def score_publication_real_comparison(request: RealComparisonInput) -> RealComparisonResult:
    """Evaluate frozen real-data evidence through the lazy scoring adapter."""
    from .nir_publication_real import evaluate_real_comparison
    return evaluate_real_comparison(request)


def _check_staged_cancel(cancel_check: CancelCheck | None) -> None:
    if cancel_check is not None:
        cancel_check()


_A_PRODUCER_CONTEXT_SCHEMA = "sers-a-producer-context/v1"
_A_PRODUCER_POLICY_VERSION = "sers-a-producer-policy/v2"


def _admission_ledger_snapshot(
    input_admission: AdmissionResult,
    selected_records: tuple[SpectralRecord, ...],
) -> AdmissionLedgerSnapshot:
    if not isinstance(input_admission, AdmissionResult):
        raise TypeError("input_admission must be an io.AdmissionResult.")
    admitted: list[AdmissionLedgerRecord] = []
    for entry in input_admission.loaded:
        if entry.record is None:
            raise ValueError("Loaded admission entry lacks its record.")
        if entry.record.filepath != entry.filepath:
            raise ValueError("Admission entry filepath differs from its record filepath.")
        binding = entry.record.admission_binding
        if binding is None:
            raise ValueError(
                "input_admission loaded records require producer admission bindings."
            )
        admitted.append(AdmissionLedgerRecord(entry.filepath, binding))
    excluded = tuple(
        AdmissionLedgerExclusion(entry.filepath, entry.reason or "")
        for entry in input_admission.skipped
    )
    selected_ids = tuple(record.filepath for record in selected_records)
    return AdmissionLedgerSnapshot(
        schema_version="sers-a-admission-ledger/v1",
        discovered_record_ids=tuple(input_admission.discovered),
        admitted=tuple(admitted),
        excluded=excluded,
        selected_record_ids=selected_ids,
    )


def _a_producer_context(
    records: tuple[SpectralRecord, ...],
    config: AnalysisConfig,
    fit_policy: str = STAGED_FIT_POLICY,
) -> FrozenJsonMap:
    """Capture producer identity before staged work can derive virtual records."""
    bindings: list[dict[str, object]] = []
    for record in records:
        binding = record.admission_binding
        bindings.append({
            "record_id": record.filepath,
            "raw_bytes_sha256": (
                binding.raw_bytes_sha256 if binding is not None else None
            ),
            "raw_byte_length": (
                binding.raw_byte_length if binding is not None else None
            ),
            "native_content_schema": (
                binding.native_content_schema if binding is not None else None
            ),
            "native_content_sha256": (
                binding.native_content_sha256 if binding is not None else None
            ),
        })
    return freeze_json_mapping({
        "schema": _A_PRODUCER_CONTEXT_SCHEMA,
        "producer_policy_version": (
            "sers-a-producer-policy/v1" if fit_policy == LEGACY_FIT_POLICY
            else _A_PRODUCER_POLICY_VERSION
        ),
        "native_content_schema": SPECTRAL_RECORD_CONTENT_SCHEMA,
        "source_record_ids": [record.filepath for record in records],
        "source_bindings": bindings,
        "profile_sha256": config.acquisition_profile_sha256,
        "profile_source_kind": config.profile_source_kind,
        "profile_base_id": config.profile_base_id,
    })


def _emit_staged_progress(
    progress_callback: Callable[[str, int, int], None] | None,
    stage: str,
    completed: int,
    total: int,
    cancel_check: CancelCheck | None,
) -> None:
    _check_staged_cancel(cancel_check)
    if progress_callback is not None:
        progress_callback(stage, completed, total)
    _check_staged_cancel(cancel_check)


def _staged_preprocessing_provenance(
    config: AnalysisConfig,
) -> dict[str, object]:
    return {
        "profile_id": config.acquisition_profile.profile_id,
        "profile_sha256": config.acquisition_profile_sha256,
        "profile_source_kind": config.profile_source_kind,
        "profile_base_id": config.profile_base_id,
        **full_range_preprocessing_provenance(config),
        "fitting": {
            "assessment_fit_attempts": config.assessment_fit_attempts,
            "assessment_fit_maxfev": config.assessment_fit_maxfev,
            "assessment_fit_tolerance": config.assessment_fit_tolerance,
            "fit_attempts": config.fit_attempts,
            "fit_maxfev": config.fit_maxfev,
            "random_seed": config.random_seed,
            "likelihood": "estimated_noise_gaussian",
        },
    }


def _validate_staged_plan_config(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
    config: AnalysisConfig,
    *,
    require_scientific_provenance: bool,
) -> None:
    plan_profile_sha256 = acquisition_profile_sha256(plan.acquisition_profile)
    if (
        plan.acquisition_profile != config.acquisition_profile
        or plan_profile_sha256 != config.acquisition_profile_sha256
    ):
        raise ValueError(
            "Analysis plan acquisition profile does not match the analysis config."
        )
    if not require_scientific_provenance:
        return

    actual = _thaw_staged_json(plan.preprocessing_provenance)
    if not isinstance(actual, dict):
        raise ValueError("Analysis plan preprocessing provenance is invalid.")
    expected = _staged_preprocessing_provenance(config)
    for field, expected_value in expected.items():
        if field not in actual:
            raise ValueError(
                f"Analysis plan preprocessing provenance is missing {field!r}."
            )
        if canonical_sha256(actual[field]) != canonical_sha256(expected_value):
            raise ValueError(
                f"Analysis plan preprocessing provenance field {field!r} "
                "does not match the analysis config."
            )


def _prepare_staged_working_records(
    records: list[SpectralRecord],
    config: AnalysisConfig,
    profile,
    *,
    cancel_check: CancelCheck | None,
) -> list[SpectralRecord]:
    _check_staged_cancel(cancel_check)
    working = prepare_despiked_records(
        records,
        enabled=config.despike_enabled,
        threshold=config.despike_threshold,
        max_passes=config.despike_max_passes,
        max_width_cm1=config.despike_max_width_cm1,
        cancel_check=cancel_check,
    )
    leveled = []
    for record in working:
        _check_staged_cancel(cancel_check)
        leveled.append(prepare_endpoint_leveled_record(
            record, enabled=config.endpoint_leveling_enabled,
            fraction=config.endpoint_leveling_fraction,
        ))
    working = leveled
    _check_staged_cancel(cancel_check)
    if config.spectrum_normalization == "none":
        native_records = []
        for record in working:
            _check_staged_cancel(cancel_check)
            metadata = dict(record.metadata)
            metadata["normalization"] = "none_native_intensity"
            if record.wavenumbers.size:
                metadata["raw_wavenumber_range"] = (
                    float(record.wavenumbers[0]), float(record.wavenumbers[-1])
                )
            native_records.append(replace(record, metadata=metadata))
        return native_records
    if config.spectrum_normalization == "background_match":
        normalized = background_match_normalize_records(
            working,
            retain_full_range=True,
            max_peaks=profile.discovery.maximum_candidates,
            peak_pad_cm1=max(
                profile.discovery.minimum_separation_cm1,
                profile.discovery.minimum_width_cm1,
            ),
            cancel_check=cancel_check,
        )
    else:
        normalized = []
        for record in working:
            _check_staged_cancel(cancel_check)
            normalized.append(prepare_full_range_record(record))
            _check_staged_cancel(cancel_check)
    return normalized


def _validate_staged_working_evidence(
    raw_records: list[SpectralRecord],
    working_records: list[SpectralRecord],
    draft: AnalysisPlanDraft,
) -> None:
    _validate_staged_record_identity(raw_records, draft)
    provenance = _thaw_staged_json(draft.preprocessing_provenance)
    try:
        despike = provenance["despike"]
        leveling = provenance["endpoint_leveling"]
        fitting = provenance["fitting"]
        config = AnalysisConfig(
            base_dir=".", acquisition_profile=draft.acquisition_profile,
            acquisition_profile_sha256=provenance["profile_sha256"],
            profile_source_kind=provenance["profile_source_kind"],
            profile_base_id=provenance["profile_base_id"],
            spectrum_normalization=provenance["normalization"],
            despike_enabled=despike["enabled"], despike_threshold=despike["threshold"],
            despike_max_passes=despike["max_passes"],
            despike_max_width_cm1=despike["max_width_cm1"],
            endpoint_leveling_enabled=leveling["enabled"],
            endpoint_leveling_fraction=leveling["fraction"],
            **{key: fitting[key] for key in (
                "assessment_fit_attempts", "assessment_fit_maxfev",
                "assessment_fit_tolerance", "fit_attempts", "fit_maxfev", "random_seed",
            )},
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Independent analysis requires complete preprocessing provenance.") from exc
    _validate_staged_plan_config(draft, config, require_scientific_provenance=True)
    if tuple(item.filepath for item in working_records) != tuple(item.filepath for item in raw_records):
        raise ValueError("Independent working records must retain the complete raw source order.")
    expected = _prepare_staged_working_records(
        raw_records, config, draft.acquisition_profile, cancel_check=None,
    )
    # Excluded records may retain an unknown (NaN) voltage. Keep the same
    # acquisition identity and native-array checks without serializing NaN or
    # substituting a numeric voltage into a content attestation.
    def identity_without_voltage(record: SpectralRecord) -> str:
        return canonical_sha256({
            "record_id": record.filepath,
            "datetime": record.datetime.isoformat() if record.datetime is not None else None,
            "suffix": int(record.suffix), "spot_folder": record.spot_folder,
            "spot_letter": record.spot_letter,
            "metadata": {key: record.metadata[key] for key in NATIVE_CONTENT_METADATA_FIELDS if key in record.metadata},
        })

    for actual, authenticated in zip(working_records, expected):
        actual_voltage, expected_voltage = float(actual.voltage), float(authenticated.voltage)
        both_unknown = np.isnan(actual_voltage) and np.isnan(expected_voltage)
        voltage_matches = both_unknown or (
            np.isfinite(actual_voltage) and np.isfinite(expected_voltage)
            and canonical_sha256({"voltage": actual_voltage}) == canonical_sha256({"voltage": expected_voltage})
        )
        arrays_match = all(
            np.asarray(left).shape == np.asarray(right).shape
            and np.asarray(left, dtype="<f8").tobytes() == np.asarray(right, dtype="<f8").tobytes()
            for left, right in (
                (actual.wavenumbers, authenticated.wavenumbers),
                (actual.intensities, authenticated.intensities),
            )
        )
        if not voltage_matches or not arrays_match or identity_without_voltage(actual) != identity_without_voltage(authenticated):
            raise ValueError("Independent working arrays or acquisition identity do not match configured raw preprocessing.")
    audit_keys = (
        "despike", "endpoint_leveling", "preprocessing_schema", "processing_order",
        "normalization", "raw_wavenumber_range", "background_match_peak_intervals",
        "background_match_method",
    )
    for actual, authenticated in zip(working_records, expected):
        if canonical_sha256({key: actual.metadata.get(key) for key in audit_keys}) != canonical_sha256(
            {key: authenticated.metadata.get(key) for key in audit_keys}
        ):
            raise ValueError("Independent working preprocessing audit mismatch.")


class _DiscoveryNoiseProvenance(TypedDict):
    estimator: str
    formula: str
    sigma: float
    numerical_prominence_floor: float
    prominence_threshold: float
    positive_height_threshold: float


class _DiscoverySmoothingProvenance(TypedDict):
    requested_window_cm1: float | None
    applied: bool
    irregular_grid: bool


class _DiscoveryBaselineProvenance(TypedDict):
    context_range_cm1: list[float]
    search_range_cm1: list[float]
    diagnostics: dict[str, object]


class _DiscoveryRecordProvenance(TypedDict):
    record_id: str
    input_stage: str
    despike: dict[str, object]
    endpoint_leveling: dict[str, object]
    normalization: dict[str, object]
    baseline: _DiscoveryBaselineProvenance
    noise: _DiscoveryNoiseProvenance
    smoothing: _DiscoverySmoothingProvenance


class _DiscoveryPlotEvidence(TypedDict):
    record_id: str
    x: np.ndarray
    corrected: np.ndarray


class _CapturedDiscoveryBaselineProvider:
    """Capture only the primary baseline calls already made during discovery."""

    def __init__(
        self,
        delegate: ProjectBaselineProvider,
        records: list[SpectralRecord],
        profile: AcquisitionProfile,
    ) -> None:
        self._delegate = delegate
        self._primary_spec = profile.discovery.baseline
        self._records = tuple(sorted(records, key=lambda item: item.filepath))
        self.primary_results: dict[str, BaselineResult] = {}

    def estimate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        spec: BaselineSpec,
        *,
        cancel_check: CancelCheck | None = None,
    ) -> BaselineResult:
        result = self._delegate.estimate(x, y, spec, cancel_check=cancel_check)
        if spec == self._primary_spec:
            for record in self._records:
                record_x = np.asarray(record.wavenumbers, dtype=np.float64)
                matching = record_x[
                    (record_x >= x[0]) & (record_x <= x[-1])
                ]
                if (
                    matching.shape == x.shape
                    and np.array_equal(matching, x)
                    and record.filepath not in self.primary_results
                ):
                    self.primary_results[record.filepath] = result
                    break
        return result


def _discovery_execution_provenance(
    records: list[SpectralRecord],
    profile: AcquisitionProfile,
    captured: _CapturedDiscoveryBaselineProvider,
    normalization: str,
) -> dict[str, object]:
    discovery = profile.discovery
    search_low, search_high = profile.region_search.search_range_cm1
    primary_records: list[_DiscoveryRecordProvenance] = []
    for record in sorted(records, key=lambda item: item.filepath):
        result = captured.primary_results.get(record.filepath)
        if result is None:
            continue
        search_in_context = (result.x >= search_low) & (result.x <= search_high)
        corrected_search = np.asarray(result.corrected[search_in_context], dtype=np.float64)
        sigma = first_difference_mad_sigma(corrected_search)
        raw_search = np.asarray(record.intensities, dtype=np.float64)[
            (record.wavenumbers >= search_low) & (record.wavenumbers <= search_high)
        ]
        numerical_floor = np.sqrt(np.finfo(np.float64).eps) * max(
            np.finfo(np.float64).tiny,
            float(np.max(np.abs(raw_search))),
            float(np.max(np.abs(result.baseline[search_in_context]))),
        )
        diagnostics = _thaw_staged_json(result.diagnostics)
        assert isinstance(diagnostics, dict)
        despike = record.metadata["despike"]
        assert isinstance(despike, dict)
        intervals = record.metadata.get("background_match_peak_intervals", ())
        primary_records.append(
            {
                "record_id": record.filepath,
                "input_stage": (
                    "preprocessed_native_full_range"
                    if normalization == "none"
                    else "preprocessed_normalized_full_range"
                ),
                "despike": dict(despike),
                "endpoint_leveling": dict(record.metadata["endpoint_leveling"]),
                "normalization": {
                    "kind": record.metadata.get("normalization"),
                    "background_match_method": record.metadata.get(
                        "background_match_method"
                    ),
                    "background_match_peak_intervals_cm1": [
                        [float(low), float(high)] for low, high in intervals
                    ],
                },
                "baseline": {
                    "context_range_cm1": [float(result.x[0]), float(result.x[-1])],
                    "search_range_cm1": [
                        float(result.x[search_in_context][0]),
                        float(result.x[search_in_context][-1]),
                    ],
                    "diagnostics": diagnostics,
                },
                "noise": {
                    "estimator": "first_difference_mad_div_sqrt2/v1",
                    "formula": "max(1.4826 * median(abs(diff(corrected_search) - median(diff(corrected_search)))) / sqrt(2.0), float64_eps)",
                    "sigma": float(sigma),
                    "numerical_prominence_floor": float(numerical_floor),
                    "prominence_threshold": float(
                        max(
                            discovery.minimum_prominence_noise_ratio * sigma,
                            numerical_floor,
                        )
                    ),
                    "positive_height_threshold": float(
                        max(
                            discovery.minimum_prominence_noise_ratio * sigma,
                            numerical_floor,
                        )
                    ),
                },
                "smoothing": {
                    "requested_window_cm1": discovery.smoothing_window_cm1,
                    "applied": False,
                    "irregular_grid": bool(
                        np.max(np.diff(result.x)) / np.min(np.diff(result.x))
                        > discovery.maximum_spacing_ratio
                    ),
                },
            }
        )
    return {
        "schema": "nir-discovery-execution/v2",
        "signal_policy": "full_range_despike_endpoint_level_then_background/v2",
        "normalization": normalization,
        "processing_order": [
            "sort_native_full_range",
            "despike_full_range",
            "endpoint_level_full_range",
            "optional_normalization_full_range",
            "baseline_correct_context",
            "first_difference_mad_noise",
            "detect_peaks",
            "filter_width_and_support",
            "aggregate_candidates",
            "baseline_challengers",
        ],
        "detection_configuration": {
            "minimum_prominence_noise_ratio": discovery.minimum_prominence_noise_ratio,
            "minimum_positive_height_noise_ratio": discovery.minimum_prominence_noise_ratio,
            "relative_prominence_basis": "within_record_strongest_retained_observation",
            "minimum_separation_cm1": discovery.minimum_separation_cm1,
            "width": {
                "minimum_cm1": discovery.minimum_width_cm1,
                "maximum_cm1": discovery.maximum_width_cm1,
            },
            "support": {
                "minimum_fraction": discovery.minimum_support_fraction,
                "minimum_records": discovery.minimum_support_records,
                "singleton_required_records": 1,
            },
            "aggregation_tolerance_cm1": discovery.aggregation_tolerance_cm1,
            "maximum_candidates": discovery.maximum_candidates,
            "challengers": {
                "enabled": discovery.challengers.enabled,
                "methods": list(discovery.challengers.methods),
                "center_drift_cm1": discovery.challengers.center_drift_cm1,
                "width_relative_drift": discovery.challengers.width_relative_drift,
                "count_mismatch_is_sensitive": (
                    discovery.challengers.count_mismatch_is_sensitive
                ),
            },
        },
        "primary_records": primary_records,
    }


def _discovery_plot_evidence(
    captured: _CapturedDiscoveryBaselineProvider,
) -> tuple[_DiscoveryPlotEvidence, ...]:
    evidence: list[_DiscoveryPlotEvidence] = []
    for record_id, result in sorted(captured.primary_results.items()):
        x = np.ascontiguousarray(result.x, dtype=np.float64).copy()
        corrected = np.ascontiguousarray(result.corrected, dtype=np.float64).copy()
        x.flags.writeable = False
        corrected.flags.writeable = False
        evidence.append(
            {
                "record_id": record_id,
                "x": x,
                "corrected": corrected,
            }
        )
    return tuple(evidence)


def _suggest_staged_regions(
    profile: AcquisitionProfile,
    candidates: CandidateSet,
) -> tuple[SelectedRegion, ...]:
    if profile.region_search.selection_policy != "automatic":
        return ()
    domain_low = max(
        profile.region_search.search_range_cm1[0], candidates.search_range_cm1[0],
    )
    domain_high = min(
        profile.region_search.search_range_cm1[1], candidates.search_range_cm1[1],
    )
    if domain_low >= domain_high:
        return ()
    ordered = tuple(
        sorted(
            (
                candidate for candidate in candidates.candidates
                if domain_low <= candidate.center_cm1 <= domain_high
            ),
            # Ids carry record paths, so content breaks exact ties before them.
            key=lambda item: (
                item.center_cm1,
                peak_candidate_content_key(item),
                item.candidate_id,
            ),
        )
    )
    if not ordered:
        if (
            candidates.candidates
            or profile.region_search.candidate_filter_cm1 is not None
        ):
            return ()
        fallback_low, fallback_high = profile.region_search.fallback_region_cm1
        bounds = (max(domain_low, fallback_low), min(domain_high, fallback_high))
        if bounds[0] >= bounds[1]:
            return ()
        payload = {
            "profile_id": profile.profile_id,
            "bounds_cm1": bounds,
            "candidate_ids": (),
            "origin": "no_candidate_fallback",
        }
        return (
            SelectedRegion(
                region_id=f"fallback-{canonical_sha256(payload)[:12]}",
                bounds_cm1=bounds,
                candidate_ids=(),
                selection_origin="automatic",
                rationale=(
                    "No candidate passed discovery gates; configured fallback "
                    "region requires explicit review before assessment."
                ),
            ),
        )
    windows: list[tuple[float, float, PeakCandidate]] = []
    for candidate in ordered:
        low, high = candidate_region_bounds(
            profile, (candidate,), candidates.search_range_cm1,
        )
        windows.append((max(domain_low, low), min(domain_high, high), candidate))
    windows.sort(
        key=lambda item: (
            item[0],
            item[1],
            peak_candidate_content_key(item[2]),
            item[2].candidate_id,
        )
    )
    merged: list[tuple[float, float, list[PeakCandidate]]] = []
    for low, high, candidate in windows:
        if merged and low <= merged[-1][1]:
            previous_low, previous_high, previous_candidates = merged[-1]
            previous_candidates.append(candidate)
            merged[-1] = (
                max(domain_low, min(previous_low, low)),
                min(domain_high, max(previous_high, high)),
                previous_candidates,
            )
        else:
            merged.append((low, high, [candidate]))

    suggestions: list[SelectedRegion] = []
    for low, high, members in merged:
        members.sort(
            key=lambda item: (
                item.center_cm1,
                peak_candidate_content_key(item),
                item.candidate_id,
            )
        )
        observed_left = min(
            (
                observation.left_base_cm1
                for member in members
                for observation in member.observations
            ),
            default=low,
        )
        observed_right = max(
            (
                observation.right_base_cm1
                for member in members
                for observation in member.observations
            ),
            default=high,
        )
        for _ in range(profile.region_search.optimization_iterations):
            if observed_left < low:
                low = max(
                    domain_low,
                    low - profile.region_search.step_cm1,
                )
            if observed_right > high:
                high = min(
                    domain_high,
                    high + profile.region_search.step_cm1,
                )
        candidate_ids = tuple(item.candidate_id for item in members)
        bounds = (low, high)
        payload = {
            "profile_id": profile.profile_id,
            "bounds_cm1": bounds,
            "candidate_ids": candidate_ids,
        }
        suggestions.append(
            SelectedRegion(
                region_id=f"region-{canonical_sha256(payload)[:12]}",
                bounds_cm1=bounds,
                candidate_ids=candidate_ids,
                selection_origin="automatic",
                rationale="Automatic region from deterministic candidate-window merging.",
            )
        )
    return tuple(suggestions)


def _staged_region_empty_reason(
    profile: AcquisitionProfile,
    candidates: CandidateSet,
) -> str | None:
    if profile.region_search.selection_policy != "automatic":
        return None
    domain_low = max(
        profile.region_search.search_range_cm1[0], candidates.search_range_cm1[0],
    )
    domain_high = min(
        profile.region_search.search_range_cm1[1], candidates.search_range_cm1[1],
    )
    if domain_low >= domain_high:
        return "empty_native_request_intersection"
    if candidates.candidates or profile.region_search.candidate_filter_cm1 is not None:
        if not any(
            domain_low <= candidate.center_cm1 <= domain_high
            for candidate in candidates.candidates
        ):
            return "no_candidate_in_intersection"
    else:
        fallback_low, fallback_high = profile.region_search.fallback_region_cm1
        if max(domain_low, fallback_low) >= min(domain_high, fallback_high):
            return "no_usable_fallback"
    return None


def _readonly_staged_array(values: np.ndarray, dtype) -> np.ndarray:
    array = np.asarray(values)
    requested_dtype = np.dtype(dtype)
    if (
        array.dtype != requested_dtype
        or not array.flags.c_contiguous
        or array.flags.writeable
        or not array.flags.owndata
    ):
        array = np.array(array, dtype=requested_dtype, order="C", copy=True)
    array.flags.writeable = False
    return array


def _thaw_staged_json(value: object) -> object:
    if isinstance(value, tuple):
        if type(value).__name__ == "_FrozenJsonObject" or (
            bool(value) and all(
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                for item in value
            )
        ):
            return {
                item[0]: _thaw_staged_json(item[1])
                for item in value
            }
        return [_thaw_staged_json(item) for item in value]
    return value


def _audit_sha256(value: object) -> object:
    # Preserve malformed producer values for the closed evidence validator; do
    # not coerce them into an unavailable value at the pipeline boundary.
    return value


def _assessment_optimization_audit(
    region: SelectedRegion,
    recommendation: ComponentRecommendation,
    raw_audit: Mapping[str, object],
    fit_policy: str = STAGED_FIT_POLICY,
) -> dict[str, object]:
    """Normalize fitter-owned matrix histories into one evidence-only leaf."""
    audit_schema = (
        "sers-a-optimization-audit/v1" if fit_policy == LEGACY_FIT_POLICY
        else "sers-a-optimization-audit/v2"
    )
    choices: list[dict[str, object]] = []
    for assessment in recommendation.assessments:
        choice_id = f"{assessment.choice.family}_{assessment.choice.component_count}"
        source = raw_audit.get(choice_id)
        source_map = source if isinstance(source, Mapping) else {}
        matrices: list[dict[str, object]] = []
        for matrix_id, value in source_map.items():
            if matrix_id == "record_runs" or not isinstance(matrix_id, str):
                continue
            entry = value if isinstance(value, Mapping) else {}
            optimization = entry.get("optimization_audit")
            if not isinstance(optimization, Mapping):
                optimization = {
                    "schema": audit_schema,
                    "scope": "matrix",
                    "matrix_id": matrix_id,
                    "matrix_input_sha256": None,
                    "region_id": region.region_id,
                    "choice_id": choice_id,
                    "execution": "not_executed",
                    "nonexecution_reason": "producer_audit_unavailable",
                    "fit_attempts": None,
                    "fit_maxfev": None,
                    "rng": {
                        "kind": "collective_unit_stream",
                        "seed": None,
                        "seed_reason": "producer_audit_unavailable",
                        "schedule": "round_then_attempt_slot",
                    },
                    "rounds": [],
                }
            matrices.append({
                "matrix_id": matrix_id,
                "matrix_input_sha256": _audit_sha256(
                    optimization.get("matrix_input_sha256")
                ),
                "fit_status": entry.get("fit_status", "not_executed"),
                "optimization_rounds": entry.get("optimization_rounds"),
                "optimization_termination": entry.get(
                    "optimization_termination", "not_executed"
                ),
                "optimization_round_history": entry.get(
                    "optimization_round_history", []
                ),
                "optimization": dict(optimization),
            })
        record_runs = source_map.get("record_runs")
        choices.append({
            "choice_id": choice_id,
            "fit_status": assessment.fit_status,
            "eligible": bool(assessment.eligible),
            "rejection_reasons": list(assessment.rejection_reasons),
            **({"warning_codes": list(assessment.warning_codes)}
               if fit_policy == STAGED_FIT_POLICY else {}),
            "scope": "pooled_matrix" if matrices else "independent_record",
            "matrices": matrices,
            "record_runs": (
                [dict(item) for item in record_runs]
                if isinstance(record_runs, (list, tuple))
                else []
            ),
        })
    return {
        "schema": audit_schema,
        "stage": "assessment",
        "regions": [{
            "region_id": region.region_id,
            "assessment_input_sha256": recommendation.assessment_input_sha256,
            "choices": choices,
        }],
    }


def _merge_assessment_optimization_audit(
    provenance: dict[str, object],
    leaf: Mapping[str, object],
) -> None:
    """Replace one region's producer audit without creating competing stores."""
    existing = provenance.get("optimization_audit")
    if not isinstance(existing, dict):
        existing = {
            "schema": leaf["schema"],
            "stage": "assessment",
            "regions": [],
        }
    regions = existing.get("regions")
    if not isinstance(regions, list):
        regions = []
    incoming_regions = leaf.get("regions")
    if not isinstance(incoming_regions, list):
        return
    incoming = incoming_regions[0] if incoming_regions else None
    if not isinstance(incoming, Mapping):
        return
    region_id = incoming.get("region_id")
    regions = [
        item for item in regions
        if not isinstance(item, Mapping) or item.get("region_id") != region_id
    ]
    regions.append(dict(incoming))
    existing["regions"] = regions
    provenance["optimization_audit"] = existing


def _final_optimization_audit(
    region: SelectedRegion,
    recommendation: ComponentRecommendation,
    decision: FinalRegionDecision,
    raw_audit: Mapping[str, object],
    record_audit: tuple[dict[str, object], ...] = (),
    fit_policy: str = STAGED_FIT_POLICY,
) -> dict[str, object]:
    matrices: list[dict[str, object]] = []
    for matrix_id, value in raw_audit.items():
        if not isinstance(matrix_id, str) or not isinstance(value, Mapping):
            continue
        matrices.append(dict(value))
    return {
        "schema": (
            "sers-a-optimization-audit/v1" if fit_policy == LEGACY_FIT_POLICY
            else "sers-a-optimization-audit/v2"
        ),
        "stage": "final",
        "regions": [{
            "region_id": region.region_id,
            "assessment_input_sha256": recommendation.assessment_input_sha256,
            "choice_id": f"{decision.choice.family}_{decision.choice.component_count}",
            "decision_status": recommendation.status,
            "matrices": matrices,
            "record_runs": [dict(item) for item in record_audit],
        }],
    }


def _validate_staged_record_identity(
    records: list[SpectralRecord],
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> None:
    candidates = plan.candidates
    if candidates is None:
        return
    record_ids = [record.filepath for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Analysis record filepaths must be unique.")
    if not set(candidates.record_ids).issubset(record_ids):
        raise ValueError("Analysis records do not match the plan candidate set.")
    expected = candidates.record_digests
    if len(expected) != len(candidates.record_ids):
        raise ValueError("Analysis plan candidate evidence lacks record digests.")
    candidate_ids = set(candidates.record_ids)
    actual = record_content_digests([
        record for record in records if record.filepath in candidate_ids
    ])
    if actual != expected:
        raise ValueError(
            "Analysis record content or acquisition metadata does not match "
            "the plan candidate evidence."
        )


def _validate_input_records(records: list[SpectralRecord]) -> None:
    if not records:
        raise ValueError("At least one readable spectral record is required.")
    seen: set[str] = set()
    for record in records:
        if not isinstance(record.filepath, str) or not record.filepath:
            raise ValueError("SpectralRecord.filepath must be a non-empty string.")
        if record.filepath in seen:
            raise ValueError("SpectralRecord.filepath values must be unique.")
        seen.add(record.filepath)
        x = np.asarray(record.wavenumbers)
        y = np.asarray(record.intensities)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError(
                f"Record {record.filepath!r} arrays must be one-dimensional."
            )
        if x.size != y.size:
            raise ValueError(
                f"Record {record.filepath!r} arrays must have equal length."
            )
        if x.size < 2:
            raise ValueError(
                f"Record {record.filepath!r} requires at least two spectral points."
            )
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError(
                f"Record {record.filepath!r} arrays must contain only finite values."
            )
        if np.unique(np.asarray(x, dtype=np.float64)).size < 2:
            raise ValueError(
                f"Record {record.filepath!r} requires at least two unique "
                "wavenumbers."
            )


def estimate_flank_ar1_noise(
    x_context: np.ndarray,
    corrected: np.ndarray,
    active_mask: np.ndarray,
) -> tuple[float, float, str]:
    """Estimate noise scale and lag-1 correlation from off-peak context flanks.

    Uses contiguous left/right segments outside ``active_mask`` without bridging
    across the peak ROI gap, then adjusts the first-difference MAD scale for
    lag-1 autocorrelation ``rho``. Falls back to ``first_difference_mad_sigma``
    on the active ROI with ``rho = 0.0`` when flanks are shorter than 8 points
    or have fewer than 4 contiguous pairs.
    """
    x = np.asarray(x_context, dtype=np.float64)
    y = np.asarray(corrected, dtype=np.float64)
    active = np.asarray(active_mask, dtype=bool)
    if x.ndim != 1 or x.shape != y.shape or x.shape != active.shape:
        raise ValueError("Flank noise estimation requires equal-length 1D arrays.")
    finite = np.isfinite(x) & np.isfinite(y)
    segments: list[np.ndarray] = []
    if np.any(active):
        active_x = x[active]
        active_low = float(np.min(active_x))
        active_high = float(np.max(active_x))
        left = y[finite & (~active) & (x < active_low)]
        right = y[finite & (~active) & (x > active_high)]
        if left.size > 0:
            segments.append(np.asarray(left, dtype=np.float64))
        if right.size > 0:
            segments.append(np.asarray(right, dtype=np.float64))

    total_flank = sum(int(segment.size) for segment in segments)
    diff_pairs = sum(max(0, int(segment.size) - 1) for segment in segments)
    floor = float(np.finfo(np.float64).eps)
    if total_flank >= 8 and diff_pairs >= 4:
        diffs = np.concatenate([np.diff(segment) for segment in segments if segment.size >= 2])
        median_diff = float(np.median(diffs))
        sigma_diff = max(
            1.4826 * float(np.median(np.abs(diffs - median_diff))) / float(np.sqrt(2.0)),
            floor,
        )
        num = 0.0
        den = 0.0
        for segment in segments:
            if segment.size >= 3:
                indices = np.arange(segment.size, dtype=np.float64)
                slope, intercept = np.polyfit(indices, segment, 1)
                resid = segment - (slope * indices + intercept)
                num += float(np.sum(resid[:-1] * resid[1:]))
                den += float(np.sum(resid ** 2))
        ratio = num / den if den > 0.0 else 0.0
        rho_hat = float(np.clip(ratio, 0.0, 0.95)) if np.isfinite(ratio) else 0.0
        sigma = float(max(sigma_diff / float(np.sqrt(max(1.0 - rho_hat, 0.05))), floor))
        return sigma, rho_hat, "flanks"

    roi_y = np.asarray(y[finite & active], dtype=np.float64)
    return float(first_difference_mad_sigma(roi_y)), 0.0, "roi_fallback"


def _build_staged_region_input(
    working_records: list[SpectralRecord],
    region: SelectedRegion,
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
    provider: ProjectBaselineProvider,
    *,
    cancel_check: CancelCheck | None,
    baseline_results: dict[str, BaselineResult] | None = None,
    use_shared_baseline_context: bool = True,
    noise_model: str = DEFAULT_NOISE_MODEL,
) -> RegionModelInput:
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"Unsupported noise model: {noise_model!r}.")
    candidates = plan.candidates
    if candidates is None:
        raise ValueError("Selected staged regions require candidate evidence.")
    working_by_id = {record.filepath: record for record in working_records}
    ordered_ids = candidates.record_ids
    baseline_spec = plan.acquisition_profile.discovery.baseline
    context_pad = baseline_spec.context_pad_cm1
    if baseline_results is None:
        baseline_results = {}

    x_values: list[np.ndarray] = []
    corrected_values: list[np.ndarray] = []
    fit_masks: list[np.ndarray] = []
    sigma_values: list[np.ndarray] = []
    baseline_values: list[np.ndarray] = []
    baseline_runs: list[dict[str, object]] = []
    ar1_rhos: list[float] = []

    for record_id in ordered_ids:
        _check_staged_cancel(cancel_check)
        working = working_by_id[record_id]
        x_full = np.asarray(working.wavenumbers, dtype=float)
        y_full = np.asarray(working.intensities, dtype=float)
        context_low = region.bounds_cm1[0] - context_pad
        context_high = region.bounds_cm1[1] + context_pad
        context_mask = (x_full >= context_low) & (x_full <= context_high)
        x_context = np.asarray(x_full[context_mask], dtype=float)
        if x_context.size < 2:
            x_context = np.asarray([], dtype=float)
            baseline = np.asarray([], dtype=float)
            corrected = np.asarray([], dtype=float)
            termination = "insufficient_context_points"
            diagnostics: object = {}
            converged = None
            iterations = None
        else:
            if use_shared_baseline_context:
                # Match discovery's shared spectral context. Re-estimating after
                # cropping to a peak region can make arPLS absorb a broad peak into
                # the background, even when its weight iteration converges.
                if record_id not in baseline_results:
                    search_low, search_high = candidates.search_range_cm1
                    baseline_mask = (
                        (x_full >= search_low - context_pad)
                        & (x_full <= search_high + context_pad)
                    )
                    baseline_results[record_id] = provider.estimate(
                        x_full[baseline_mask],
                        y_full[baseline_mask],
                        baseline_spec,
                        cancel_check=cancel_check,
                    )
                baseline_result = baseline_results[record_id]
                baseline_x = np.asarray(baseline_result.x, dtype=float)
                region_context = (
                    (baseline_x >= context_low) & (baseline_x <= context_high)
                )
                x_context = baseline_x[region_context]
                baseline = np.asarray(baseline_result.baseline, dtype=float)[region_context]
                corrected = np.asarray(baseline_result.corrected, dtype=float)[region_context]
            else:
                baseline_result = provider.estimate(
                    x_context,
                    y_full[context_mask],
                    baseline_spec,
                    cancel_check=cancel_check,
                )
                baseline_x = np.asarray(baseline_result.x, dtype=float)
                x_context = baseline_x
                baseline = np.asarray(baseline_result.baseline, dtype=float)
                corrected = np.asarray(baseline_result.corrected, dtype=float)
            termination = baseline_result.termination
            diagnostics = _thaw_staged_json(baseline_result.diagnostics)
            assert isinstance(diagnostics, dict)
            diagnostics = {
                **diagnostics,
                "estimation_range_cm1": [float(baseline_x[0]), float(baseline_x[-1])],
            }
            converged = baseline_result.converged
            iterations = baseline_result.iterations
        _check_staged_cancel(cancel_check)

        active_mask = (
            (x_context >= region.bounds_cm1[0])
            & (x_context <= region.bounds_cm1[1])
        )
        if (
            np.count_nonzero(active_mask)
            < plan.acquisition_profile.region_search.minimum_region_points
        ):
            active_mask = np.zeros_like(active_mask, dtype=bool)
        if noise_model == "flank_ar1_profile":
            flank_sigma, flank_rho, flank_source = estimate_flank_ar1_noise(
                x_context, corrected, active_mask,
            )
            sigma = np.full(corrected.shape, flank_sigma, dtype=np.float64)
            ar1_rhos.append(flank_rho)
            extra_run_fields: dict[str, object] = {
                "flank_ar1_noise": {
                    "sigma": flank_sigma,
                    "rho": flank_rho,
                    "source": flank_source,
                }
            }
        else:
            sigma = np.full(
                corrected.shape,
                first_difference_mad_sigma(corrected[active_mask]),
                dtype=np.float64,
            )
            extra_run_fields = {}

        x_values.append(_readonly_staged_array(x_context, np.float64))
        corrected_values.append(_readonly_staged_array(corrected, np.float64))
        fit_masks.append(_readonly_staged_array(active_mask, np.bool_))
        sigma_values.append(_readonly_staged_array(sigma, np.float64))
        baseline_values.append(_readonly_staged_array(baseline, np.float64))
        baseline_runs.append(
            {
                "record_id": record_id,
                "converged": converged,
                "iterations": iterations,
                "termination": termination,
                "diagnostics": diagnostics,
                **extra_run_fields,
            }
        )

    candidate_by_id = {
        candidate.candidate_id: candidate
        for candidate in candidates.candidates
    }
    try:
        selected_candidates = tuple(
            candidate_by_id[candidate_id]
            for candidate_id in region.candidate_ids
        )
    except KeyError as exc:
        raise ValueError("Selected region references unknown candidate evidence.") from exc
    provenance: FrozenJsonMap = freeze_json_mapping(
        {
            "method": baseline_spec.method,
            "provider": baseline_spec.provider,
            "provider_version": baseline_spec.provider_version,
            "parameters": _thaw_staged_json(baseline_spec.parameters),
            "context_pad_cm1": baseline_spec.context_pad_cm1,
            "irregular_grid_policy": baseline_spec.irregular_grid_policy,
            "estimation_domain": "shared_discovery_context/v1",
            "records": baseline_runs,
        }
    )
    return RegionModelInput(
        record_ids=ordered_ids,
        filepaths=ordered_ids,
        x_values=tuple(x_values),
        corrected_y_values=tuple(corrected_values),
        fit_masks=tuple(fit_masks),
        sigma_values=tuple(sigma_values),
        baseline_values=tuple(baseline_values),
        selected_candidates=selected_candidates,
        baseline_provenance=provenance,
        likelihood="estimated_noise_gaussian",
        noise_model=noise_model,
        ar1_rhos=tuple(ar1_rhos) if noise_model == "flank_ar1_profile" else (),
    )


def _build_staged_region_inputs(
    working_records: list[SpectralRecord],
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
    provider: ProjectBaselineProvider,
    *,
    cancel_check: CancelCheck | None,
    noise_model: str = DEFAULT_NOISE_MODEL,
) -> dict[str, RegionModelInput]:
    inputs: dict[str, RegionModelInput] = {}
    baseline_results: dict[str, BaselineResult] = {}
    for region in plan.selected_regions:
        _check_staged_cancel(cancel_check)
        inputs[region.region_id] = _build_staged_region_input(
            working_records,
            region,
            plan,
            provider,
            cancel_check=cancel_check,
            baseline_results=baseline_results,
            noise_model=noise_model,
        )
        _check_staged_cancel(cancel_check)
    return inputs


def _policy_draft(fit_policy: str, **kwargs) -> AnalysisPlanDraft:
    return build_analysis_plan_draft(
        **kwargs, schema_version=1 if fit_policy == LEGACY_FIT_POLICY else 2,
    )


def _voltage_solver_option(voltage_solver: str) -> dict[str, str]:
    return {} if voltage_solver == DEFAULT_VOLTAGE_SOLVER else {"voltage_solver": voltage_solver}


def _covariance_conditioning_option(covariance_conditioning: str) -> dict[str, str]:
    return (
        {}
        if covariance_conditioning == DEFAULT_COVARIANCE_CONDITIONING
        else {"covariance_conditioning": covariance_conditioning}
    )


def _width_parametrization_option(width_parametrization: str) -> dict[str, str]:
    return (
        {}
        if width_parametrization == DEFAULT_WIDTH_PARAMETRIZATION
        else {"width_parametrization": width_parametrization}
    )


def auto_confirm_blocking_codes(
    recommendation: ComponentRecommendation,
) -> tuple[str, ...]:
    """Return blocking warnings attached to the recommended model."""
    choice = recommendation.recommendation
    if choice is None:
        return ()
    warning_codes = set(recommendation.warning_codes)
    for assessment in recommendation.assessments:
        if assessment.choice == choice:
            warning_codes.update(assessment.warning_codes)
    return tuple(sorted(
        warning_codes & AUTO_CONFIRM_BLOCKING_WARNING_CODES
    ))


def _advance_staged_decisions(
    draft: AnalysisPlanDraft,
    fit_policy: str = STAGED_FIT_POLICY,
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    decisions = {item.region_id: item for item in draft.partial_decisions}
    recommendations = {item.region_id: item for item in draft.recommendations}
    if (draft.acquisition_profile.region_search.selection_policy == "automatic"
        and not (fit_policy == LEGACY_FIT_POLICY and any(
            item.status == "no_eligible_model" for item in draft.recommendations
        ))):
        for region in draft.selected_regions:
            if region.region_id in decisions:
                continue
            recommendation = recommendations[region.region_id]
            if (
                recommendation.status == "recommended"
                and recommendation.recommendation is not None
                and (
                    fit_policy == LEGACY_FIT_POLICY
                    or not auto_confirm_blocking_codes(recommendation)
                )
            ):
                decisions[region.region_id] = FinalRegionDecision(
                    region_id=region.region_id,
                    choice=recommendation.recommendation,
                    origin="cli_auto_unambiguous",
                    override_reason=None,
                    decided_by=None,
                    decided_at=None,
                )

    ordered_decisions = tuple(
        decisions[region.region_id]
        for region in draft.selected_regions
        if region.region_id in decisions
    )
    if len(ordered_decisions) == len(draft.selected_regions):
        promotable = _policy_draft(
            fit_policy, lifecycle="assessed",
            acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates,
            suggested_regions=draft.suggested_regions,
            selected_regions=draft.selected_regions,
            recommendations=draft.recommendations,
            partial_decisions=ordered_decisions,
            preprocessing_provenance=draft.preprocessing_provenance,
        )
        return resolve_analysis_plan(promotable)
    lifecycle = (
        "assessed" if fit_policy == LEGACY_FIT_POLICY and any(
            item.status == "no_eligible_model" for item in draft.recommendations
        ) else "awaiting_decisions"
    )
    return _policy_draft(
        fit_policy, lifecycle=lifecycle,
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        suggested_regions=draft.suggested_regions,
        selected_regions=draft.selected_regions,
        recommendations=draft.recommendations,
        partial_decisions=ordered_decisions,
        preprocessing_provenance=draft.preprocessing_provenance,
    )


def _with_staged_record_metadata(
    result: FitResult,
    record: SpectralRecord,
) -> FitResult:
    return replace(
        result,
        voltage=record.voltage,
        voltage_label=str(
            record.metadata.get("voltage_label", f"{record.voltage:.2f}V")
        ),
        is_voltage_applied=bool(record.metadata.get("is_voltage_applied", True)),
        spot_folder=record.spot_folder,
        spot_letter=record.spot_letter,
        metal_group=(
            str(record.metadata["metal_group_path"])
            if "metal_group_path" in record.metadata
            else None
        ),
        compound=(
            str(record.metadata["sam_compound"])
            if "sam_compound" in record.metadata
            else None
        ),
    )


def _run_staged_final_fits(
    raw_records: list[SpectralRecord],
    working_records: list[SpectralRecord],
    config: AnalysisConfig,
    plan: ResolvedAnalysisPlan,
    region_inputs: dict[str, RegionModelInput],
    *,
    progress_callback: Callable[[str, int, int], None] | None,
    cancel_check: CancelCheck | None,
    fit_policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
) -> AnalysisResult:
    recommendation_by_id = {
        item.region_id: item
        for item in plan.recommendations
    }
    decision_by_id = {
        item.region_id: item
        for item in plan.final_decisions
    }
    record_by_id = {record.filepath: record for record in working_records}
    fitted_by_region: dict[str, list[FitResult]] = {}
    matrices_by_region: dict[str, tuple[VoltageSetMatrix, ...]] = {}
    provenance_by_region: dict[str, tuple[MatrixFitProvenance, ...]] = {}
    final_audit_regions: list[dict[str, object]] = []
    optimizer_traces: list[OptimizerIterationTrace] = []
    completed_fits = 0
    total_fits = sum(
        len(region_inputs[region.region_id].record_ids)
        for region in plan.selected_regions
    )

    def publish_fit_progress(completed: int, _total: int) -> None:
        _emit_staged_progress(
            progress_callback, "final_fit", completed_fits + completed,
            total_fits, cancel_check,
        )

    _emit_staged_progress(
        progress_callback, "final_fit", 0, total_fits, cancel_check,
    )
    for region in plan.selected_regions:
        _check_staged_cancel(cancel_check)
        decision = decision_by_id[region.region_id]
        recommendation = recommendation_by_id[region.region_id]
        # Assessment verifies the candidate/model choice. Final optimization has its
        # own budget and digest; reusing the screening settings under-fits weak peaks.
        fitter = StagedRegionFitter(
            region,
            plan.acquisition_profile,
            fit_attempts=config.fit_attempts,
            fit_maxfev=config.fit_maxfev,
            fit_tolerance=1e-12,
            random_seed=config.random_seed,
            **_voltage_solver_option(voltage_solver),
            **_covariance_conditioning_option(covariance_conditioning),
            **_width_parametrization_option(width_parametrization),
            **({"policy": fit_policy} if fit_policy == LEGACY_FIT_POLICY else {}),
        )
        if recommendation.assessment_input_sha256 is not None:
            if not _assessment_bundle_matches_current_inputs(
                plan, region_inputs, working_records, config, fit_policy=fit_policy,
                voltage_solver=voltage_solver,
                covariance_conditioning=covariance_conditioning,
                width_parametrization=width_parametrization,
            ):
                raise ValueError(
                    "assessment reuse mismatch: screening inputs changed "
                    "(spectra, settings or the fit seed derivation); reassess the plan"
                )
        fitted_by_region[region.region_id] = [
            _with_staged_record_metadata(result, record_by_id[result.filepath])
            for result in fitter.fit_voltage_sets(
                region_inputs[region.region_id],
                decision.choice,
                record_by_id,
                cancel_check=cancel_check,
                **({"progress_callback": publish_fit_progress}
                   if progress_callback is not None else {}),
            )
        ]
        completed_fits += len(fitted_by_region[region.region_id])
        final_audit_regions.append(
            _final_optimization_audit(
                region,
                recommendation,
                decision,
                fitter.last_voltage_audit,
                fitter.last_record_audit,
                fit_policy=fit_policy,
            )["regions"][0]
        )
        optimizer_traces.extend(fitter.last_iteration_traces)
        matrices_by_region[region.region_id] = fitter.last_voltage_matrices
        final_provenance = tuple(
            replace(
                item,
                decision_status=recommendation.status,
            )
            for item in fitter.last_matrix_fit_provenance
        )
        provenance_by_region[region.region_id] = final_provenance
        _check_staged_cancel(cancel_check)
    _emit_staged_progress(
        progress_callback,
        "final_fit",
        completed_fits,
        total_fits,
        cancel_check,
    )

    group_maps = build_group_maps(working_records, config.group_kinds)
    region_results: list[RegionAnalysisResult] = []
    _emit_staged_progress(progress_callback, "finalize", 0, len(plan.selected_regions), cancel_check)
    for region in plan.selected_regions:
        _check_staged_cancel(cancel_check)
        fits = fitted_by_region[region.region_id]
        summaries = build_summaries(group_maps, fits)
        choice = decision_by_id[region.region_id].choice
        spot_slopes, slope_covariance, aggregate_slopes = compute_correlated_slope_inference(
            region.region_id,
            f"{choice.family}_{choice.component_count}",
            fits,
            provenance_by_region[region.region_id],
            location_free_order=fit_policy != LEGACY_FIT_POLICY,
        )
        region_results.append(
            RegionAnalysisResult(
                region=region,
                recommendation=recommendation_by_id[region.region_id],
                final_decision=decision_by_id[region.region_id],
                fits=fits,
                summaries=summaries,
                voltage_matrices=matrices_by_region[region.region_id],
                spot_slopes=spot_slopes,
                slope_covariance=slope_covariance,
                aggregate_slopes=aggregate_slopes,
                final_fit_provenance=provenance_by_region[region.region_id],
            )
        )
        _emit_staged_progress(
            progress_callback, "finalize", len(region_results), len(plan.selected_regions), cancel_check,
        )

    all_fits = [
        fit
        for region_result in region_results
        for fit in region_result.fits
    ]
    diagnostics = {
        "record_count": len(working_records),
        "region_count": len(region_results),
        "fit_count": len(all_fits),
        "success_count": sum(item.success for item in all_fits),
        "profile_id": plan.acquisition_profile.profile_id,
        "profile_sha256": acquisition_profile_sha256(plan.acquisition_profile),
        "plan_content_sha256": plan.content_sha256,
        "normalization": config.spectrum_normalization,
        "despike_enabled": config.despike_enabled,
        "endpoint_leveling_enabled": config.endpoint_leveling_enabled,
        "endpoint_leveling_fraction": config.endpoint_leveling_fraction,
        "final_optimizer": {
            "fit_attempts": config.fit_attempts,
            "fit_maxfev": config.fit_maxfev,
            "fit_tolerance": 1e-12,
            "assessment_digest_reused": False,
        },
        "final_optimization_audit": {
            "schema": (
                "sers-a-optimization-audit/v1" if fit_policy == LEGACY_FIT_POLICY
                else "sers-a-optimization-audit/v2"
            ),
            "stage": "final",
            "regions": final_audit_regions,
        },
        "assessment_policy": _assessment_policy_diagnostics(
            config,
            plan.selected_regions,
            plan.recommendations,
            region_inputs,
            fit_policy=fit_policy,
        ),
    }
    _check_staged_cancel(cancel_check)
    return AnalysisResult(
        records=working_records,
        raw_records=list(raw_records),
        draft=None,
        plan=plan,
        region_results=region_results,
        diagnostics=diagnostics,
        optimizer_traces=tuple(optimizer_traces),
    )


def _assessment_evidence_matches_current_inputs(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
    region_inputs: dict[str, RegionModelInput],
    working_records: list[SpectralRecord],
    config: AnalysisConfig,
    fit_policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
) -> bool:
    recommendations = {item.region_id: item for item in plan.recommendations}
    records_by_id = {record.filepath: record for record in working_records}
    for region in plan.selected_regions:
        recommendation = recommendations[region.region_id]
        if recommendation.assessment_operation != "ready" or recommendation.assessment_input_sha256 is None:
            return False
        try:
            matrices, eligible_matrices, digest = build_region_assessment_scope(
                region, region_inputs[region.region_id], plan.acquisition_profile, records_by_id,
                random_seed=config.random_seed, fit_attempts=config.assessment_fit_attempts,
                fit_tolerance=config.assessment_fit_tolerance,
                fit_maxfev=config.assessment_fit_maxfev,
                assessment_max_rounds=GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
                policy=fit_policy,
                voltage_solver=voltage_solver,
                covariance_conditioning=covariance_conditioning,
                width_parametrization=width_parametrization,
            )
        except (KeyError, TypeError, ValueError):
            return False
        if digest != recommendation.assessment_input_sha256 or any(
            matrix.status == "input_integrity_error" for matrix in matrices
        ):
            return False
        expected = {matrix.matrix_id: matrix for matrix in eligible_matrices}
        for assessment in recommendation.assessments:
            provenance_by_id = {item.matrix_id: item for item in assessment.matrix_fit_provenance}
            if len(provenance_by_id) != len(assessment.matrix_fit_provenance) or set(provenance_by_id) != set(expected):
                return False
            choice_id = f"{assessment.choice.family}_{assessment.choice.component_count}"
            for matrix_id, matrix in expected.items():
                provenance = provenance_by_id[matrix_id]
                if (
                    provenance.matrix_input_sha256 != matrix.matrix_input_sha256
                    or provenance.assessment_input_sha256 != digest
                    or provenance.choice_id != choice_id
                    or provenance.objective_row_ids != tuple(
                        row.identity for row in matrix.rows
                        if row.row_status in ("included_global", "duplicate_replicate")
                    )
                    or provenance.fit_status not in {"fit_success", "fit_failed"}
                ):
                    return False
            if fit_policy == STAGED_FIT_POLICY and expected and assessment.eligible != any(
                item.fit_status == "fit_success" for item in provenance_by_id.values()
            ):
                return False
    return True


def _assessment_bundle_matches_current_inputs(
    plan: ResolvedAnalysisPlan,
    region_inputs: dict[str, RegionModelInput],
    working_records: list[SpectralRecord],
    config: AnalysisConfig,
    fit_policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
) -> bool:
    if not _assessment_evidence_matches_current_inputs(
        plan, region_inputs, working_records, config, fit_policy=fit_policy,
        voltage_solver=voltage_solver,
        covariance_conditioning=covariance_conditioning,
        width_parametrization=width_parametrization,
    ):
        return False
    recommendations = {item.region_id: item for item in plan.recommendations}
    decisions = {item.region_id: item for item in plan.final_decisions}
    records_by_id = {record.filepath: record for record in working_records}
    for region in plan.selected_regions:
        recommendation = recommendations[region.region_id]
        assessment_digest = recommendation.assessment_input_sha256
        decision = decisions[region.region_id]
        selected_peak_count = len(region.candidate_ids)
        effective_peak_count = (
            1
            if (
                selected_peak_count == 0
                and region.selection_origin == "manual"
                and fit_policy != LEGACY_FIT_POLICY
            )
            else selected_peak_count
        )
        if (
            getattr(recommendation, "assessment_operation", "ready") != "ready"
            or assessment_digest is None
            or effective_peak_count < 1
            or not 1 <= decision.choice.component_count <= effective_peak_count
        ):
            return False
        selected_assessment = next(
            (
                assessment
                for assessment in recommendation.assessments
                if assessment.choice == decision.choice
            ),
            None,
        )
        if (
            selected_assessment is None
            or not selected_assessment.eligible
            or selected_assessment.fit_status != "fit_success"
        ):
            return False
        decision_reason = decision.override_reason
        if fit_policy == LEGACY_FIT_POLICY:
            if recommendation.status == "ambiguous" and not (decision_reason or "").strip():
                return False
            if recommendation.status not in {"recommended", "ambiguous"}:
                return False
        elif decision.choice != recommendation.recommendation and not (
            decision.origin == "analyst_override" and (decision_reason or "").strip()
        ):
            return False
        try:
            matrices, eligible_matrices, current_digest = build_region_assessment_scope(
                region,
                region_inputs[region.region_id],
                plan.acquisition_profile,
                records_by_id,
                random_seed=config.random_seed,
                fit_attempts=config.assessment_fit_attempts,
                fit_tolerance=config.assessment_fit_tolerance,
                fit_maxfev=config.assessment_fit_maxfev,
                assessment_max_rounds=GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
                policy=fit_policy,
                voltage_solver=voltage_solver,
                covariance_conditioning=covariance_conditioning,
                width_parametrization=width_parametrization,
            )
        except (KeyError, TypeError, ValueError):
            logging.getLogger(__name__).warning(
                "Cannot verify assessment provenance for region %s; reassessment is required.",
                region.region_id,
                exc_info=True,
            )
            return False
        if assessment_digest != current_digest:
            return False
        expected_refs = {
            matrix.matrix_id: matrix.matrix_input_sha256
            for matrix in eligible_matrices
        }
        provenance_by_id = {
            provenance.matrix_id: provenance
            for provenance in selected_assessment.matrix_fit_provenance
        }
        if (
            len(provenance_by_id) != len(selected_assessment.matrix_fit_provenance)
            or {
                matrix_id: provenance.matrix_input_sha256
                for matrix_id, provenance in provenance_by_id.items()
            }
            != expected_refs
        ):
            return False
        choice_id = f"{decision.choice.family}_{decision.choice.component_count}"
        for matrix in eligible_matrices:
            provenance = provenance_by_id[matrix.matrix_id]
            objective_row_ids = tuple(
                row.identity
                for row in matrix.rows
                if row.row_status in ("included_global", "duplicate_replicate")
            )
            if (
                provenance.assessment_input_sha256 != current_digest
                or provenance.choice_id != choice_id
                or provenance.fit_status not in {"fit_success", "fit_failed"}
                or provenance.objective_row_ids != objective_row_ids
            ):
                return False
        if any(matrix.status == "input_integrity_error" for matrix in matrices):
            return False
    return True


def _staged_draft_result(
    raw_records: list[SpectralRecord],
    draft: AnalysisPlanDraft,
    *,
    working_records: list[SpectralRecord] | None = None,
    discovery_plot_evidence: tuple[_DiscoveryPlotEvidence, ...] = (),
    assessment_policy: dict[str, object] | None = None,
) -> AnalysisResult:
    diagnostics: dict[str, object] = {
        "record_count": len(raw_records),
        "fit_count": 0,
        "lifecycle": draft.lifecycle,
        "profile_id": draft.acquisition_profile.profile_id,
        "profile_sha256": acquisition_profile_sha256(
            draft.acquisition_profile
        ),
        "plan_content_sha256": draft.content_sha256,
    }
    if (
        draft.lifecycle == "discovered"
        and draft.candidates is not None
        and not draft.suggested_regions
    ):
        empty_reason = _staged_region_empty_reason(
            draft.acquisition_profile, draft.candidates,
        )
        if empty_reason is not None:
            diagnostics["region_suggestion_empty_reason"] = empty_reason
    if discovery_plot_evidence:
        diagnostics["discovery_plot_evidence"] = discovery_plot_evidence
    if assessment_policy is not None:
        diagnostics["assessment_policy"] = assessment_policy
    return AnalysisResult(
        records=[] if working_records is None else working_records,
        raw_records=list(raw_records),
        draft=draft,
        plan=None,
        region_results=[],
        diagnostics=diagnostics,
    )


def _assessment_policy_diagnostics(
    config: AnalysisConfig,
    regions: tuple[SelectedRegion, ...],
    recommendations: tuple[ComponentRecommendation, ...],
    region_inputs: dict[str, RegionModelInput],
    fit_policy: str = STAGED_FIT_POLICY,
) -> dict[str, object]:
    ordered_ids = tuple(
        region_inputs[region.region_id].record_ids
        for region in regions
    )
    record_ids = ordered_ids[0] if ordered_ids else ()
    if any(ids != record_ids for ids in ordered_ids[1:]):
        raise ValueError(
            "Model assessment requires the same ordered full cohort for every region."
        )
    alternative_counts = tuple(
        len(recommendation.assessments)
        for recommendation in recommendations
    )
    alternative_count = (
        alternative_counts[0]
        if alternative_counts and len(set(alternative_counts)) == 1
        else None
    )
    work_units = sum(
        len(record_ids) * len(recommendation.assessments)
        for record_ids, recommendation in zip(
            ordered_ids,
            recommendations,
            strict=True,
        )
    )
    return {
        "schema": (
            "sers-model-assessment-policy/v1" if fit_policy == LEGACY_FIT_POLICY
            else "sers-model-assessment-policy/v2"
        ),
        "strategy": "full_cohort_bounded_global_search",
        "optimization_max_rounds": GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
        "record_ids": record_ids,
        "record_count": len(record_ids),
        "alternative_count": alternative_count,
        "alternatives_by_region": tuple(
            {
                "region_id": region.region_id,
                "candidate_ids": region.candidate_ids,
                "selected_peak_count": len(region.candidate_ids),
                "assessment_operation": recommendation.assessment_operation,
                "alternative_choices": tuple(
                    {
                        "family": assessment.choice.family,
                        "component_count": assessment.choice.component_count,
                    }
                    for assessment in recommendation.assessments
                ),
                "alternative_count": len(recommendation.assessments),
            }
            for region, recommendation in zip(
                regions,
                recommendations,
                strict=True,
            )
        ),
        "assessment_fit_attempts": config.assessment_fit_attempts,
        "final_fit_attempts": config.fit_attempts,
        "assessment_fit_maxfev": config.assessment_fit_maxfev,
        "assessment_fit_tolerance": config.assessment_fit_tolerance,
        "final_fit_maxfev": config.fit_maxfev,
        "final_fit_tolerance": 1e-12,
        "planned_optimizer_calls": (
            work_units * config.assessment_fit_attempts
            * GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS
            * (GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS + 1) // 2
        ),
        "completed_work_units": work_units,
    }


def _migrated_region_from_candidates(
    draft: AnalysisPlanDraft,
    candidates: CandidateSet,
) -> SelectedRegion | None:
    provenance = _thaw_staged_json(draft.preprocessing_provenance)
    if not isinstance(provenance, dict):
        return None
    requested = provenance.get("legacy_requested_region")
    if (
        not isinstance(requested, dict)
        or requested.get("roi_mode") not in {"fixed", "explicit"}
    ):
        return None
    bounds_value = requested.get("bounds_cm1")
    if (
        not isinstance(bounds_value, list)
        or len(bounds_value) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            for value in bounds_value
        )
    ):
        return None
    bounds = (float(bounds_value[0]), float(bounds_value[1]))
    domain = candidates.search_range_cm1
    if (
        bounds[0] >= bounds[1]
        or bounds[0] < domain[0]
        or bounds[1] > domain[1]
    ):
        return None
    candidate_ids = tuple(
        candidate.candidate_id
        for candidate in candidates.candidates
        if bounds[0] <= candidate.center_cm1 <= bounds[1]
    )
    if (
        not candidate_ids
        and not isinstance(provenance.get("legacy_requested_choice"), dict)
    ):
        return None
    return SelectedRegion(
        region_id=f"migrated-{canonical_sha256((bounds, candidate_ids))[:12]}",
        bounds_cm1=bounds,
        candidate_ids=candidate_ids,
        selection_origin="migrated",
        rationale="Migrated fixed legacy region after candidate discovery.",
    )


def _apply_migrated_choice(
    assessed: AnalysisPlanDraft,
    fit_policy: str = STAGED_FIT_POLICY,
) -> tuple[bool, AnalysisPlanDraft | ResolvedAnalysisPlan]:
    provenance = _thaw_staged_json(assessed.preprocessing_provenance)
    if not isinstance(provenance, dict):
        return False, assessed
    requested = provenance.get("legacy_requested_choice")
    if not isinstance(requested, dict):
        return False, assessed
    component_count = requested.get("component_count")
    family = requested.get("family")
    if (
        type(component_count) is not int
        or component_count < 1
        or (family is not None and family not in {
            "pseudo_voigt",
            "asymmetric_pseudo_voigt",
        })
    ):
        return True, assessed

    regions_by_id = {
        region.region_id: region for region in assessed.selected_regions
    }
    mismatched_recommendations: list[ComponentRecommendation] = []
    has_conflict = False
    for recommendation in assessed.recommendations:
        region = regions_by_id[recommendation.region_id]
        operation, _choices, rationale = assessment_policy_for_selected_peaks(
            region,
            legacy_component_count=component_count,
        )
        if operation == "ready":
            mismatched_recommendations.append(recommendation)
            continue
        has_conflict = True
        mismatched_recommendations.append(
            replace(
                recommendation,
                status=("no_eligible_model" if fit_policy == LEGACY_FIT_POLICY else "fit_failed"),
                recommendation=None,
                assessments=(),
                rationale=rationale,
                assessment_operation=operation,
                assessment_input_sha256=None,
            )
        )
    if has_conflict:
        return True, _policy_draft(
            fit_policy, lifecycle="assessed",
            acquisition_profile=assessed.acquisition_profile,
            candidates=assessed.candidates,
            suggested_regions=assessed.suggested_regions,
            selected_regions=assessed.selected_regions,
            recommendations=tuple(mismatched_recommendations),
            preprocessing_provenance=assessed.preprocessing_provenance,
        )

    decisions: list[FinalRegionDecision] = []
    for recommendation in assessed.recommendations:
        eligible = tuple(
            assessment.choice
            for assessment in recommendation.assessments
            if (assessment.eligible if fit_policy == LEGACY_FIT_POLICY
                else assessment.fit_status == "fit_success")
            and assessment.choice.component_count == component_count
            and (family is None or assessment.choice.family == family)
        )
        choice = None
        if (
            recommendation.recommendation is not None
            and recommendation.recommendation in eligible
        ):
            choice = recommendation.recommendation
        elif len(eligible) == 1:
            choice = eligible[0]
        if choice is None:
            lifecycle = (
                "awaiting_decisions"
            )
            unresolved = _policy_draft(
                fit_policy, lifecycle=lifecycle,
                acquisition_profile=assessed.acquisition_profile,
                candidates=assessed.candidates,
                suggested_regions=assessed.suggested_regions,
                selected_regions=assessed.selected_regions,
                recommendations=assessed.recommendations,
                preprocessing_provenance=assessed.preprocessing_provenance,
            )
            return True, unresolved
        differs = (
            recommendation.recommendation != choice
        )
        decisions.append(
            FinalRegionDecision(
                region_id=recommendation.region_id,
                choice=choice,
                origin="migrated",
                override_reason=(
                    "Fitted requested model retained after assessment."
                    if differs
                    else None
                ),
                decided_by=None,
                decided_at=None,
            )
        )

    decided = _policy_draft(
        fit_policy, lifecycle="assessed",
        acquisition_profile=assessed.acquisition_profile,
        candidates=assessed.candidates,
        suggested_regions=assessed.suggested_regions,
        selected_regions=assessed.selected_regions,
        recommendations=assessed.recommendations,
        partial_decisions=tuple(decisions),
        preprocessing_provenance=assessed.preprocessing_provenance,
    )
    return True, resolve_analysis_plan(decided)


def finalize_voltage_independent_analysis(result: AnalysisResult) -> AnalysisResult:
    """Finalize completed independent fits, retaining unresolved global evidence.

    Review-required and failed diagnostic fits retain their existing uncertainty
    and eligibility. Error-only independent regions and all other selected
    regions remain unresolved. No fit or component identity is recomputed.
    """
    if not isinstance(result, AnalysisResult):
        raise TypeError("Independent final analysis requires an AnalysisResult.")
    if not result.voltage_independent_results:
        raise ValueError("Independent final analysis requires precomputed independent results.")
    finalized = replace(result, voltage_independent_finalized=True)
    validate_analysis_plan_draft(finalized.draft)
    _validate_staged_record_identity(list(finalized.raw_records), finalized.draft)
    return finalized


def run_analysis_on_records(
    records: list[SpectralRecord],
    config: AnalysisConfig,
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan | None = None,
    *,
    spot_combination: SpotCombinationSpec | None = None,
    assessment_only: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
    input_admission: AdmissionResult | None = None,
    fit_policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    noise_model: str = DEFAULT_NOISE_MODEL,
    discovery_background: DiscoveryBackground | None = None,
) -> AnalysisResult:
    """Run staged analysis and optionally retain the complete intake ledger.

    ``input_admission`` is an intake-owned :class:`io.AdmissionResult`; when
    supplied, its immutable admitted/excluded/selected snapshot is carried on
    the result for reviewed reference construction.  Omitted ledgers preserve
    ordinary direct-call behavior but cannot acquire reviewed references.
    """
    if fit_policy not in (STAGED_FIT_POLICY, LEGACY_FIT_POLICY):
        raise ValueError("Unknown staged fit policy.")
    if voltage_solver not in VOLTAGE_SOLVERS:
        raise ValueError(f"voltage_solver must be one of {VOLTAGE_SOLVERS}.")
    if covariance_conditioning not in COVARIANCE_CONDITIONINGS:
        raise ValueError(
            f"covariance_conditioning must be one of {COVARIANCE_CONDITIONINGS}."
        )
    if width_parametrization not in WIDTH_PARAMETRIZATIONS:
        raise ValueError(
            f"width_parametrization must be one of {WIDTH_PARAMETRIZATIONS}."
        )
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"noise_model must be one of {NOISE_MODELS}.")
    stage_timings: dict[str, float] = {}
    started = perf_counter()
    sources = tuple(records)
    producer_context = _a_producer_context(sources, config, fit_policy)
    admission_snapshot = (
        None
        if input_admission is None
        else _admission_ledger_snapshot(input_admission, sources)
    )
    active_plan = plan
    inputs = records
    provenance = _thaw_staged_json(plan.preprocessing_provenance) if plan is not None else _staged_preprocessing_provenance(config)
    saved_spec = provenance.get("spot_combination")
    if spot_combination is not None:
        spot_combination = SpotCombinationSpec.model_validate(spot_combination)
    combination = SpotCombinationSpec.model_validate(saved_spec) if saved_spec is not None else spot_combination
    if saved_spec is not None and spot_combination is not None and combination != spot_combination:
        raise ValueError("Spot combination differs from the saved plan; rediscovery is required.")
    if combination is not None:
        current = build_spot_combination_spec(records, combination.spot_ids, mode=combination.mode)
        if current != combination:
            raise ValueError("Spot combination source digest changed; the plan is stale.")
        if saved_spec is None:
            if plan is not None and (not isinstance(plan, AnalysisPlanDraft) or plan.lifecycle != "needs_discovery"):
                raise ValueError("Spot combination requires a needs_discovery plan.")
            provenance["spot_combination"] = combination.model_dump(mode="json")
            active_plan = _policy_draft(
                fit_policy, lifecycle="needs_discovery", acquisition_profile=config.acquisition_profile,
                preprocessing_provenance=provenance,
            )
        inputs = list(combine_spot_records(records, combination.spot_ids, mode=combination.mode))
    with _voltage_path_snapshot(record.filepath for record in inputs):
        result = _run_analysis_on_records(
            inputs,
            config,
            active_plan,
            assessment_only=assessment_only,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            stage_timings=stage_timings,
            fit_policy=fit_policy,
            voltage_solver=voltage_solver,
            covariance_conditioning=covariance_conditioning,
            width_parametrization=width_parametrization,
            noise_model=noise_model,
            discovery_background=discovery_background if combination is None else None,
        )
    stage_timings["total"] = perf_counter() - started
    if combination is not None:
        result = replace(result, source_records=sources)
    return replace(result, diagnostics={
        **result.diagnostics,
        "execution_timing_seconds": stage_timings,
    }, producer_context=producer_context, input_admission=admission_snapshot)


def _run_analysis_on_records(
    records: list[SpectralRecord],
    config: AnalysisConfig,
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan | None = None,
    *,
    assessment_only: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
    stage_timings: dict[str, float],
    fit_policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    noise_model: str = DEFAULT_NOISE_MODEL,
    discovery_background: DiscoveryBackground | None = None,
) -> AnalysisResult:
    _validate_input_records(records)
    if plan is not None:
        if isinstance(plan, (AnalysisPlanDraft, ResolvedAnalysisPlan)):
            if fit_policy == LEGACY_FIT_POLICY:
                validate_archived_analysis_plan(plan)
                if plan.schema_version != 1:
                    raise ValueError("Legacy fit policy requires a v1 plan.")
            else:
                plan = _reset_outdated_assessment_policy(plan)
        if isinstance(plan, AnalysisPlanDraft):
            if fit_policy == STAGED_FIT_POLICY:
                validate_analysis_plan_draft(plan)
        elif isinstance(plan, ResolvedAnalysisPlan):
            if fit_policy == STAGED_FIT_POLICY:
                validate_resolved_analysis_plan(plan)
        else:
            raise TypeError("Analysis plan has an unsupported type.")
    if config.acquisition_profile_sha256 != acquisition_profile_sha256(
        config.acquisition_profile
    ):
        raise ValueError("AnalysisConfig acquisition profile hash mismatch.")
    if plan is not None:
        _validate_staged_plan_config(
            plan,
            config,
            require_scientific_provenance=not (
                isinstance(plan, AnalysisPlanDraft)
                and plan.lifecycle == "needs_baseline_review"
            ),
        )
        _validate_staged_record_identity(records, plan)
    _check_staged_cancel(cancel_check)

    if plan is None:
        active: AnalysisPlanDraft | ResolvedAnalysisPlan = (
            _policy_draft(
                fit_policy, lifecycle="needs_discovery",
                acquisition_profile=config.acquisition_profile,
                preprocessing_provenance=_staged_preprocessing_provenance(config),
            )
        )
    else:
        active = plan

    if (
        isinstance(active, AnalysisPlanDraft)
        and active.lifecycle == "needs_baseline_review"
    ):
        return _staged_draft_result(records, active)

    if isinstance(active, AnalysisPlanDraft) and active.lifecycle == "discovered":
        migrated_region = _migrated_region_from_candidates(
            active,
            active.candidates,
        )
        if migrated_region is not None:
            selected = _policy_draft(
                fit_policy, lifecycle="regions_selected",
                acquisition_profile=active.acquisition_profile,
                candidates=active.candidates,
                suggested_regions=active.suggested_regions,
                selected_regions=(migrated_region,),
                preprocessing_provenance=active.preprocessing_provenance,
            )
            return _staged_draft_result(records, selected)
        suggestions = _suggest_staged_regions(
            active.acquisition_profile,
            active.candidates,
        )
        if suggestions == active.suggested_regions:
            return _staged_draft_result(records, active)
        discovered = _policy_draft(
            fit_policy, lifecycle="discovered",
            acquisition_profile=active.acquisition_profile,
            candidates=active.candidates,
            suggested_regions=suggestions,
            preprocessing_provenance=active.preprocessing_provenance,
        )
        _emit_staged_progress(
            progress_callback,
            "select",
            len(suggestions),
            len(suggestions),
            cancel_check,
        )
        return _staged_draft_result(records, discovered)

    if isinstance(active, AnalysisPlanDraft) and active.lifecycle == "needs_discovery":
        discovery_config = config
        started = perf_counter()
        background = discovery_background
        if background is None:
            background = prepare_discovery_background(
                records, discovery_config, cancel_check=cancel_check, progress_callback=progress_callback,
            )
        elif (background.profile_sha256 != config.acquisition_profile_sha256
              or background.record_digests != record_content_digests(records)
              or background.config != config):
            raise ValueError("Discovery background source or profile is stale.")
        working = [replace(record, wavenumbers=record.wavenumbers.copy(),
                           intensities=record.intensities.copy(), metadata=deepcopy(record.metadata))
                   for record in background.working_records]
        stage_timings["preprocessing"] = perf_counter() - started
        _emit_staged_progress(
            progress_callback,
            "prepare",
            len(working),
            len(records),
            cancel_check,
        )
        started = perf_counter()
        captured_provider = _CapturedDiscoveryBaselineProvider(
            ProjectBaselineProvider(
                maximum_spacing_ratio=active.acquisition_profile.discovery.maximum_spacing_ratio,
            ), working, active.acquisition_profile,
        )
        captured_provider.primary_results.update({
            trace.record_id: _result_for_trace(trace)
            for trace in background.usable_traces
        })
        candidates = discover_peak_candidates_from_background(
            background, active.acquisition_profile, cancel_check=cancel_check, progress_callback=progress_callback,
        )
        stage_timings["candidate_discovery"] = perf_counter() - started
        candidate_ids = set(candidates.record_ids)
        candidates = replace(
            candidates,
            record_digests=record_content_digests([
                record for record in records
                if record.filepath in candidate_ids
            ]),
        )
        plot_evidence = _discovery_plot_evidence(captured_provider)
        provenance = _thaw_staged_json(active.preprocessing_provenance)
        assert isinstance(provenance, dict)
        provenance["discovery_execution"] = _discovery_execution_provenance(
            working,
            replace(
                active.acquisition_profile,
                region_search=replace(
                    active.acquisition_profile.region_search,
                    search_range_cm1=candidates.search_range_cm1,
                ),
            ),
            captured_provider,
            discovery_config.spectrum_normalization,
        )
        _emit_staged_progress(
            progress_callback,
            "discover",
            len(candidates.candidates),
            len(candidates.candidates),
            cancel_check,
        )
        suggestions = _suggest_staged_regions(
            active.acquisition_profile,
            candidates,
        )
        migrated_region = _migrated_region_from_candidates(
            active,
            candidates,
        )
        if migrated_region is not None:
            _emit_staged_progress(
                progress_callback,
                "select",
                1,
                1,
                cancel_check,
            )
            selected = _policy_draft(
                fit_policy, lifecycle="regions_selected",
                acquisition_profile=active.acquisition_profile,
                candidates=candidates,
                suggested_regions=suggestions,
                selected_regions=(migrated_region,),
                preprocessing_provenance=provenance,
            )
            return _staged_draft_result(
                records,
                selected,
                working_records=working,
                discovery_plot_evidence=plot_evidence,
            )
        if active.acquisition_profile.region_search.selection_policy == "automatic":
            _emit_staged_progress(
                progress_callback,
                "select",
                len(suggestions),
                len(suggestions),
                cancel_check,
            )
        discovered = _policy_draft(
            fit_policy, lifecycle="discovered",
            acquisition_profile=active.acquisition_profile,
            candidates=candidates,
            suggested_regions=suggestions,
            preprocessing_provenance=provenance,
        )
        return _staged_draft_result(
            records,
            discovered,
            working_records=working,
            discovery_plot_evidence=plot_evidence,
        )

    if isinstance(active, ResolvedAnalysisPlan) and assessment_only:
        active = _policy_draft(
            fit_policy, lifecycle="assessed",
            acquisition_profile=active.acquisition_profile,
            candidates=active.candidates,
            selected_regions=active.selected_regions,
            recommendations=active.recommendations,
            partial_decisions=active.final_decisions,
            preprocessing_provenance=active.preprocessing_provenance,
        )

    started = perf_counter()
    working = _prepare_staged_working_records(
        records,
        config,
        active.acquisition_profile,
        cancel_check=cancel_check,
    )
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=active.acquisition_profile.discovery.maximum_spacing_ratio
    )
    region_inputs = _build_staged_region_inputs(
        working,
        active,
        provider,
        cancel_check=cancel_check,
        noise_model=noise_model,
    )
    stage_timings["preprocessing"] = perf_counter() - started
    _emit_staged_progress(
        progress_callback,
        "prepare",
        len(working),
        len(records),
        cancel_check,
    )
    if isinstance(active, AnalysisPlanDraft) and active.lifecycle in {
        "assessed", "awaiting_decisions",
    }:
        current_assessment = _assessment_evidence_matches_current_inputs(
            active, region_inputs, working, config, fit_policy=fit_policy,
            voltage_solver=voltage_solver,
            covariance_conditioning=covariance_conditioning,
            width_parametrization=width_parametrization,
        )
        if current_assessment:
            if assessment_only:
                return _staged_draft_result(records, active, working_records=working)
            handled, migrated = _apply_migrated_choice(active, fit_policy)
            if handled:
                if isinstance(migrated, AnalysisPlanDraft):
                    return _staged_draft_result(records, migrated, working_records=working)
                active = validate_archived_analysis_plan(migrated) if fit_policy == LEGACY_FIT_POLICY else validate_resolved_analysis_plan(migrated)
            else:
                advanced = _advance_staged_decisions(active, fit_policy)
                if isinstance(advanced, AnalysisPlanDraft):
                    return _staged_draft_result(records, advanced, working_records=working)
                active = validate_archived_analysis_plan(advanced) if fit_policy == LEGACY_FIT_POLICY else validate_resolved_analysis_plan(advanced)
        else:
            reassessment = _policy_draft(
                fit_policy, lifecycle="regions_selected", acquisition_profile=active.acquisition_profile,
                candidates=active.candidates, suggested_regions=active.suggested_regions,
                selected_regions=active.selected_regions,
                preprocessing_provenance=active.preprocessing_provenance,
            )
            stale = _staged_draft_result(records, reassessment, working_records=working)
            if not assessment_only:
                return replace(stale, diagnostics={
                    **stale.diagnostics, "assessment_invalidation_reason": "assessment_input_mismatch",
                })
            active = reassessment

    if isinstance(active, AnalysisPlanDraft):
        if active.lifecycle != "regions_selected":
            return _staged_draft_result(
                records,
                active,
                working_records=working,
            )
        started = perf_counter()
        recommendations: list[ComponentRecommendation] = []
        staged_provenance = _thaw_staged_json(active.preprocessing_provenance)
        requested_count = None
        if fit_policy == LEGACY_FIT_POLICY and isinstance(staged_provenance, dict):
            requested = staged_provenance.get("legacy_requested_choice")
            if isinstance(requested, dict) and type(requested.get("component_count")) is int:
                requested_count = requested["component_count"]
        region_work_units = tuple(
            len(region_inputs[region.region_id].record_ids)
            * len(
                assessment_policy_for_selected_peaks(
                    region, legacy_component_count=requested_count,
                    policy=fit_policy,
                )[1]
            )
            for region in active.selected_regions
        )
        total_work_units = sum(region_work_units)
        completed_work_units = 0
        reported_work_units = 0
        for region, work_units in zip(
            active.selected_regions,
            region_work_units,
            strict=True,
        ):
            _check_staged_cancel(cancel_check)

            def publish_assessment_progress(
                completed: int,
                total: int,
                *,
                offset: int = completed_work_units,
                expected: int = work_units,
            ) -> None:
                nonlocal reported_work_units
                if total != expected:
                    raise ValueError(
                        "Model assessment progress total does not match its work bound."
                    )
                reported_work_units = offset + completed
                _emit_staged_progress(
                    progress_callback,
                    "assess",
                    reported_work_units,
                    total_work_units,
                    cancel_check,
                )

            optimization_audit: dict[str, dict[str, dict[str, object]]] = {}
            recommendation = assess_region_models(
                region_inputs[region.region_id],
                region,
                active.acquisition_profile,
                fit_attempts=config.assessment_fit_attempts,
                fit_maxfev=config.assessment_fit_maxfev,
                fit_tolerance=config.assessment_fit_tolerance,
                random_seed=config.random_seed,
                legacy_component_count=requested_count,
                records_by_id={
                    record.filepath: record for record in working
                },
                cancel_check=cancel_check,
                progress_callback=publish_assessment_progress,
                assessment_max_rounds=GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
                optimization_audit=optimization_audit,
                **_voltage_solver_option(voltage_solver),
                **_covariance_conditioning_option(covariance_conditioning),
                **_width_parametrization_option(width_parametrization),
                **({"policy": fit_policy} if fit_policy == LEGACY_FIT_POLICY else {}),
            )
            recommendations.append(recommendation)
            _merge_assessment_optimization_audit(
                staged_provenance,
                _assessment_optimization_audit(
                    region,
                    recommendation,
                    optimization_audit,
                    fit_policy=fit_policy,
                ),
            )
            completed_work_units += work_units
            if reported_work_units < completed_work_units:
                reported_work_units = completed_work_units
                _emit_staged_progress(
                    progress_callback,
                    "assess",
                    completed_work_units,
                    total_work_units,
                    cancel_check,
                )
            _check_staged_cancel(cancel_check)
        stage_timings["candidate_assessment"] = perf_counter() - started
        assessed = _policy_draft(
            fit_policy, lifecycle="assessed",
            acquisition_profile=active.acquisition_profile,
            candidates=active.candidates,
            suggested_regions=active.suggested_regions,
            selected_regions=active.selected_regions,
            recommendations=tuple(recommendations),
            preprocessing_provenance=staged_provenance,
        )
        if assessment_only:
            lifecycle = (
                "awaiting_decisions" if fit_policy == LEGACY_FIT_POLICY
                and not any(item.status == "no_eligible_model" for item in recommendations)
                and any(item.status == "ambiguous" for item in recommendations)
                else "assessed"
            )
            assessment_draft = _policy_draft(
                fit_policy, lifecycle=lifecycle,
                acquisition_profile=assessed.acquisition_profile,
                candidates=assessed.candidates,
                suggested_regions=assessed.suggested_regions,
                selected_regions=assessed.selected_regions,
                recommendations=assessed.recommendations,
                partial_decisions=assessed.partial_decisions,
                preprocessing_provenance=assessed.preprocessing_provenance,
            )
            return _staged_draft_result(
                records,
                assessment_draft,
                working_records=working,
                assessment_policy=_assessment_policy_diagnostics(
                    config,
                    assessment_draft.selected_regions,
                    assessment_draft.recommendations,
                    region_inputs,
                    fit_policy=fit_policy,
                ),
            )
        handled, migrated = _apply_migrated_choice(assessed, fit_policy)
        if handled:
            if isinstance(migrated, AnalysisPlanDraft):
                return _staged_draft_result(
                    records,
                    migrated,
                    working_records=working,
                )
            active = validate_archived_analysis_plan(migrated) if fit_policy == LEGACY_FIT_POLICY else validate_resolved_analysis_plan(migrated)
        else:
            advanced = _advance_staged_decisions(assessed, fit_policy)
            if isinstance(advanced, AnalysisPlanDraft):
                return _staged_draft_result(
                    records,
                    advanced,
                    working_records=working,
                )
            active = validate_archived_analysis_plan(advanced) if fit_policy == LEGACY_FIT_POLICY else validate_resolved_analysis_plan(advanced)

    if not _assessment_bundle_matches_current_inputs(
        active,
        region_inputs,
        working,
        config,
        fit_policy=fit_policy,
        voltage_solver=voltage_solver,
        covariance_conditioning=covariance_conditioning,
        width_parametrization=width_parametrization,
    ):
        reassessment_draft = _policy_draft(
            fit_policy, lifecycle="regions_selected",
            acquisition_profile=active.acquisition_profile,
            candidates=active.candidates,
            suggested_regions=(),
            selected_regions=active.selected_regions,
            preprocessing_provenance=active.preprocessing_provenance,
        )
        stale_result = _staged_draft_result(
            records,
            reassessment_draft,
            working_records=working,
        )
        return replace(stale_result, diagnostics={
            **stale_result.diagnostics,
            "assessment_invalidation_reason": "assessment_input_mismatch",
        })

    started = perf_counter()
    result = _run_staged_final_fits(
        records,
        working,
        config,
        active,
        region_inputs=region_inputs,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        fit_policy=fit_policy,
        voltage_solver=voltage_solver,
        covariance_conditioning=covariance_conditioning,
        width_parametrization=width_parametrization,
    )
    stage_timings["final_fitting"] = perf_counter() - started
    return result

def run_analysis(
    config: AnalysisConfig,
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan | None = None,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> AnalysisResult:
    """Load configured records and run the staged analysis lifecycle."""
    _check_staged_cancel(cancel_check)
    admission = load_spectral_data(
        config.base_dir,
        max_workers=config.io_workers,
        cancel_check=cancel_check,
        **({} if progress_callback is None else {"progress_callback": progress_callback}),
    ).require_complete()
    _check_staged_cancel(cancel_check)
    return run_analysis_on_records(
        list(admission.records),
        config,
        plan,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        input_admission=admission,
    )


def _show_generic_plots(result: AnalysisResult) -> None:
    if result.plan is None:
        raise ValueError("Plots require a resolved analysis plan.")
    from .plotting import build_staged_center_voltage_figures, build_staged_fit_overlay_figures
    figures = {
        **build_staged_fit_overlay_figures(result),
        **build_staged_center_voltage_figures(result),
    }
    for figure in figures.values():
        figure.show()


def run_core_plots(result: AnalysisResult, config: AnalysisConfig) -> None:
    del config
    _show_generic_plots(result)


def run_extended_plots(result: AnalysisResult, config: AnalysisConfig) -> None:
    del config
    _show_generic_plots(result)


def run_dashboard_plots(
    result: AnalysisResult,
    config: AnalysisConfig,
    **_: object,
) -> None:
    del config
    _show_generic_plots(result)
