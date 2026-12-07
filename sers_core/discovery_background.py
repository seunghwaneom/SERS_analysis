"""One native-grid correction for discovery and pre-discovery display.

The context grid is the provider's actual input. Display interpolation is never
fed back into candidate detection or model fitting.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np

from .candidate_discovery import (
    _baseline_completion_reason, _baseline_execution_warning, _check_cancel,
    _common_working_domain, _working_records, BaselineExecutionReceipt,
    record_content_digests,
)
from .config import AnalysisConfig, acquisition_profile_sha256, validate_acquisition_profile
from .preprocess import ProjectBaselineProvider
from .spot_combination import _condition, spot_record_id
from .spot_summary import (
    SpotMean, SpotSummary, _UNVERIFIED_KEYS, _check_acquisition_metadata,
    _metadata_value, _summary_condition,
)
from .types import (
    AcquisitionProfile, BaselineProvider, BaselineResult, CancelCheck, CandidateSet,
    RecordContentDigest, SpectralRecord,
)
from .workspace_ux import result_intensity_unit


def _readonly(values: np.ndarray, *, dtype=np.float64) -> np.ndarray:
    array = np.array(values, dtype=dtype, order="C", copy=True)
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class DiscoveryBackgroundTrace:
    record_id: str
    filepath: str
    spot_id: str
    voltage: float
    x_context: np.ndarray
    corrected_context: np.ndarray
    baseline: np.ndarray
    search_mask: np.ndarray
    converged: bool | None
    termination: str
    reason: str | None
    condition: tuple[str, bool, float] = ("applied", True, 0.0)
    raw_context: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    diagnostics: object = field(default_factory=dict)
    iterations: int | None = None

    def __post_init__(self) -> None:
        for name, dtype in (("x_context", np.float64), ("corrected_context", np.float64),
                            ("baseline", np.float64), ("search_mask", np.bool_),
                            ("raw_context", np.float64)):
            object.__setattr__(self, name, _readonly(getattr(self, name), dtype=dtype))


@dataclass(frozen=True, slots=True)
class DiscoveryBackground:
    profile_sha256: str
    record_digests: tuple[RecordContentDigest, ...]
    method: str
    effective_search_range_cm1: tuple[float, float]
    display_window_cm1: tuple[float, float]
    traces: tuple[DiscoveryBackgroundTrace, ...]
    warnings: tuple[str, ...]
    # Working inputs are retained for the unchanged challenger path and its
    # preprocessing provenance. They are never used as corrected fit inputs.
    working_records: tuple[SpectralRecord, ...] = field(default=(), repr=False, compare=False)
    primary_spec: object = field(default=None, repr=False)
    challenger_provider: BaselineProvider | None = field(default=None, repr=False, compare=False)
    config: AnalysisConfig | None = field(default=None, repr=False, compare=False)

    @property
    def usable_traces(self) -> tuple[DiscoveryBackgroundTrace, ...]:
        return tuple(trace for trace in self.traces if trace.reason is None)


def prepare_discovery_background(
    records: Sequence[SpectralRecord], config: AnalysisConfig, *,
    cancel_check: CancelCheck | None = None, provider: BaselineProvider | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> DiscoveryBackground:
    """Preprocess raw records and estimate each primary baseline exactly once."""
    from .pipeline import _prepare_staged_working_records

    profile = config.acquisition_profile
    validate_acquisition_profile(profile)
    if config.acquisition_profile_sha256 != acquisition_profile_sha256(profile):
        raise ValueError("AnalysisConfig acquisition profile hash mismatch.")
    if profile.discovery.baseline.method == "asls":
        raise ValueError("needs_baseline_review")
    _check_cancel(cancel_check)
    if progress_callback is not None:
        progress_callback("prepare", 0, len(records))
    working = _prepare_staged_working_records(list(records), config, profile, cancel_check=cancel_check)
    native = _working_records(working)
    display_window = profile.region_search.candidate_filter_cm1 or profile.region_search.search_range_cm1
    if not native:
        return DiscoveryBackground(config.acquisition_profile_sha256, (), profile.discovery.baseline.method,
                                   profile.region_search.search_range_cm1, display_window, (), (),
                                   (), profile.discovery.baseline, config=config)
    effective_range = _common_working_domain(native)
    required = max(3, profile.region_search.minimum_points_for_score)
    retained = tuple(row for row in native if np.count_nonzero(
        (row.x >= effective_range[0]) & (row.x <= effective_range[1]),
    ) >= required)
    retained_ids = {row.record_id for row in retained}
    warnings = [f"record:{row.record_id}:quarantined_insufficient_shared_coverage"
                for row in native if row.record_id not in retained_ids]
    if not retained:
        raise ValueError("No spectral records have sufficient shared full-range coverage.")
    effective_range = _common_working_domain(retained)
    candidate_filter = profile.region_search.candidate_filter_cm1
    if candidate_filter is not None and (
        candidate_filter[0] < effective_range[0] or candidate_filter[1] > effective_range[1]
    ):
        raise ValueError(
            f"Requested candidate filter {candidate_filter[0]:g}-{candidate_filter[1]:g} "
            f"cm^-1 is outside shared native coverage "
            f"{effective_range[0]:g}-{effective_range[1]:g} cm^-1."
        )
    warnings.append("full_shared_spectral_range:"
                    f"lower={effective_range[0]:.17g}:upper={effective_range[1]:.17g}")
    baseline_spec = profile.discovery.baseline
    baseline_provider = provider or ProjectBaselineProvider(
        maximum_spacing_ratio=profile.discovery.maximum_spacing_ratio,
    )
    raw_by_id = {record.filepath: record for record in records}
    traces = []
    if progress_callback is not None:
        progress_callback("background", 0, len(native))
    for completed, row in enumerate(native, 1):
        _check_cancel(cancel_check)
        raw = raw_by_id[row.record_id]
        if row.record_id not in retained_ids:
            traces.append(DiscoveryBackgroundTrace(
                row.record_id, row.record_id, spot_record_id(raw), raw.voltage,
                row.x, np.array([], dtype=float), np.array([], dtype=float),
                np.zeros(row.x.shape, dtype=bool), None, "not_run",
                "quarantined_insufficient_shared_coverage", _condition(raw), row.y,
            ))
            if progress_callback is not None:
                progress_callback("background", completed, len(native))
            continue
        low = effective_range[0] - baseline_spec.context_pad_cm1
        high = effective_range[1] + baseline_spec.context_pad_cm1
        context = (row.x >= low) & (row.x <= high)
        search = (row.x[context] >= effective_range[0]) & (row.x[context] <= effective_range[1])
        x = row.x[context].copy()
        y = row.y[context].copy()
        reason = None
        convergence = None
        termination = "not_run"
        iterations = None
        diagnostics: object = {}
        if x.size < 2 or np.count_nonzero(search) < required:
            reason = "insufficient_context_points" if x.size < 2 else "insufficient_search_points"
            warnings.append(f"record:{row.record_id}:{reason}")
            warnings.append(_baseline_execution_warning(BaselineExecutionReceipt(
                "primary", baseline_spec.method, row.record_id, "not_run", None, None, reason,
            )))
            baseline = np.array([], dtype=float)
            corrected = np.array([], dtype=float)
        else:
            result = baseline_provider.estimate(x.copy(), y.copy(), baseline_spec, cancel_check=cancel_check)
            _check_cancel(cancel_check)
            if result.x.shape != x.shape or not np.array_equal(result.x, x):
                raise RuntimeError("Baseline provider must return the original context x grid.")
            if result.baseline.shape != x.shape or result.corrected.shape != x.shape:
                raise RuntimeError("Baseline provider returned an unexpected shape.")
            baseline = np.asarray(result.baseline, dtype=np.float64)
            corrected = np.asarray(result.corrected, dtype=np.float64)
            convergence = cast(bool | None, result.converged)
            termination = result.termination
            iterations = result.iterations
            diagnostics = result.diagnostics
            if convergence is not None and not isinstance(convergence, bool):
                raise RuntimeError("Baseline provider returned invalid convergence evidence.")
            if not isinstance(termination, str) or not termination.strip():
                raise RuntimeError("Baseline provider returned invalid termination evidence.")
            if not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(corrected)):
                reason = "nonfinite_corrected_trace"
                warnings.append(f"baseline:{baseline_spec.method}:{row.record_id}:unavailable:{reason}")
            else:
                warnings.append(_baseline_execution_warning(BaselineExecutionReceipt(
                    "primary", baseline_spec.method, row.record_id, "completed", convergence, termination,
                    _baseline_completion_reason(baseline_spec.method, convergence, termination),
                )))
                if convergence is False:
                    warnings.append(f"baseline:{baseline_spec.method}:{row.record_id}:nonconverged:{termination}")
        traces.append(DiscoveryBackgroundTrace(
            row.record_id, row.record_id, spot_record_id(raw), raw.voltage,
            x, corrected, baseline, search, convergence, termination, reason,
            _condition(raw), y, diagnostics, iterations,
        ))
        if progress_callback is not None:
            progress_callback("background", completed, len(native))
    return DiscoveryBackground(
        config.acquisition_profile_sha256, record_content_digests(list(records)), baseline_spec.method,
        effective_range, display_window, tuple(traces), tuple(warnings),
        tuple(replace(record, wavenumbers=_readonly(record.wavenumbers),
                      intensities=_readonly(record.intensities), metadata=deepcopy(record.metadata))
              for record in working), baseline_spec, baseline_provider, config,
    )


def _result_for_trace(trace: DiscoveryBackgroundTrace) -> BaselineResult:
    return BaselineResult(
        x=trace.x_context, corrected=trace.corrected_context, baseline=trace.baseline,
        converged=trace.converged, termination=trace.termination,
        iterations=trace.iterations, diagnostics=trace.diagnostics,
    )


def discover_peak_candidates_from_background(
    background: DiscoveryBackground, profile: AcquisitionProfile, *,
    cancel_check: CancelCheck | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> CandidateSet:
    """Detect on the retained corrected search slice, without a second primary fit."""
    from .candidate_discovery import (
        _aggregate_candidates, _apply_challenger_evidence, _challenger_spec,
        _record_observations,
    )

    validate_acquisition_profile(profile)
    if background.profile_sha256 != acquisition_profile_sha256(profile):
        raise ValueError("Discovery background profile mismatch.")
    if background.method != profile.discovery.baseline.method or background.primary_spec != profile.discovery.baseline:
        raise ValueError("Discovery background baseline mismatch.")
    if not background.traces:
        return CandidateSet(profile.region_search.search_range_cm1, (), profile.discovery, (), (), ())
    _check_cancel(cancel_check)
    effective_profile = replace(profile, region_search=replace(
        profile.region_search, search_range_cm1=background.effective_search_range_cm1,
    ))
    warnings = list(background.warnings)
    working = {record.record_id: record for record in _working_records(list(background.working_records))}
    observations = []
    usable = background.usable_traces
    if progress_callback is not None:
        progress_callback("discover", 0, len(usable))
    for completed, trace in enumerate(usable, 1):
        _check_cancel(cancel_check)
        # The baseline result is supplied to the detector; it never calls the provider.
        class ReplayProvider:
            def estimate(self, x, y, spec, *, cancel_check=None):
                if not np.array_equal(x, trace.x_context) or not np.array_equal(y, trace.raw_context):
                    raise ValueError("Discovery background context does not match the working record.")
                return _result_for_trace(trace)

        record_warnings: list[str] = []
        observations.extend(_record_observations(
            working[trace.record_id], effective_profile, ReplayProvider(),
            profile.discovery.baseline, record_warnings, cancel_check, role="primary",
        ))
        warnings.extend(item for item in record_warnings if item not in background.warnings)
        if progress_callback is not None:
            progress_callback("discover", completed, len(usable))
    primary_filter_counts: dict[str, int] = {}
    primary = _aggregate_candidates(observations, effective_profile, len(background.usable_traces),
                                    warnings, cancel_check, filter_counts_out=primary_filter_counts)
    challengers = effective_profile.discovery.challengers
    if challengers.enabled:
        provider = background.challenger_provider or ProjectBaselineProvider(
            maximum_spacing_ratio=profile.discovery.maximum_spacing_ratio,
        )
        retained = tuple(working[trace.record_id] for trace in background.usable_traces)
        from .candidate_discovery import _discover_for_spec

        total = len(retained) * len(challengers.methods)
        if progress_callback is not None:
            progress_callback("discover_challengers", 0, total)
        for index, method in enumerate(challengers.methods):
            def report(completed: int, _count: int) -> None:
                if progress_callback is not None:
                    progress_callback("discover_challengers", index * len(retained) + completed, total)

            challenger = _discover_for_spec(retained, effective_profile, provider,
                                            _challenger_spec(method, effective_profile),
                                            warnings, cancel_check, role="challenger", progress_callback=report)
            primary = _apply_challenger_evidence(primary, challenger, method, effective_profile, warnings)
            _check_cancel(cancel_check)
    candidate_filter = profile.region_search.candidate_filter_cm1
    if candidate_filter is not None:
        discovered_count = primary_filter_counts.get("discovered", len(primary))
        primary = tuple(item for item in primary if candidate_filter[0] <= item.center_cm1 <= candidate_filter[1])
        warnings.append(f"candidate_filter_applied:lower={candidate_filter[0]:.17g}:"
                        f"upper={candidate_filter[1]:.17g}:retained={len(primary)}:discovered={discovered_count}")
        if not primary:
            warnings.append("candidate_filter_empty:review_filter_or_select_manual_region")
    elif not primary:
        warnings.append("no_candidates_found:manual_or_fallback_region_review_required")
    retained_ids = {trace.record_id for trace in background.usable_traces}
    return CandidateSet(
        search_range_cm1=background.effective_search_range_cm1,
        candidates=primary, config=profile.discovery,
        record_ids=tuple(trace.record_id for trace in background.usable_traces),
        record_digests=tuple(digest for digest in background.record_digests if digest.record_id in retained_ids),
        warnings=tuple(sorted(set(warnings))),
    )


def summarize_discovery_background(
    background: DiscoveryBackground, spot_ids: Collection[str] | None = None,
) -> SpotSummary:
    """Descriptive equal-SPOT mean on corrected native slices, display grid only."""
    available = background.usable_traces
    catalogue = {trace.spot_id for trace in background.traces}
    selected = tuple(sorted(catalogue if spot_ids is None else spot_ids))
    if not selected or len(selected) != len(set(selected)) or set(selected) - catalogue:
        raise ValueError("Select at least one known, unique SPOT.")
    contributors = tuple(trace for trace in available if trace.spot_id in selected)
    unavailable = tuple(trace.record_id for trace in background.traces
                        if trace.spot_id in selected and trace.reason is not None)
    if unavailable:
        raise ValueError(f"Selected SPOT has unavailable corrected traces: {unavailable}")
    if not contributors:
        raise ValueError("Selected SPOT has no corrected traces.")
    by_path = {record.filepath: record for record in background.working_records}
    selected_records = tuple(by_path[trace.record_id] for trace in contributors)
    _check_acquisition_metadata(selected_records)
    units = result_intensity_unit(selected_records, (trace.record_id for trace in contributors))
    if units == "단위 미상":
        units = "units unknown"
    if background.config is not None and background.config.spectrum_normalization != "none":
        units = "normalized units"
    unverified = {
        key for key in _UNVERIFIED_KEYS
        if any(_metadata_value(record, key) in (None, "", "Unknown", "None")
               for record in selected_records)
    }
    unverified.update(
        key for record in selected_records
        for key in (record.metadata.get("unconfirmed_fields") or ())
    )
    low = max(float(trace.x_context[trace.search_mask][0]) for trace in contributors)
    high = min(float(trace.x_context[trace.search_mask][-1]) for trace in contributors)
    if low >= high:
        raise ValueError("No common corrected interval; extrapolation is not permitted.")
    first = contributors[0].x_context[contributors[0].search_mask]
    same = all(np.array_equal(first, trace.x_context[trace.search_mask]) for trace in contributors)
    if same:
        grid = first.copy()
        rule = "equal_native"
    else:
        spacing = max(float(np.median(np.diff(trace.x_context[trace.search_mask])))
                      for trace in contributors)
        size = int(np.floor((high - low) / spacing)) + 1
        if not 2 <= size <= 1_000_000:
            raise ValueError("Insufficient or excessive common-grid samples.")
        grid = low + spacing * np.arange(size, dtype=float)
        grid = grid[grid <= high]
        rule = "common_overlap_coarsest_median_spacing_linear_display_only"
    groups: dict[tuple[str, bool, float], dict[str, list[np.ndarray]]] = {}
    for trace in contributors:
        x = trace.x_context[trace.search_mask]
        corrected = trace.corrected_context[trace.search_mask]
        displayed = corrected.copy() if same else np.interp(grid, x, corrected)
        condition = _summary_condition(by_path[trace.record_id])
        groups.setdefault(condition, {}).setdefault(trace.spot_id, []).append(displayed)
    curves = []
    for condition, group in sorted(groups.items()):
        if set(group) != set(selected):
            raise ValueError(f"Incomplete selected SPOT coverage at {condition}; contributors cannot change.")
        spot_matrix = np.stack([np.mean(np.stack(group[spot]), axis=0) for spot in selected])
        curves.append(SpotMean(
            condition, grid, np.mean(spot_matrix, axis=0),
            np.std(spot_matrix, axis=0, ddof=1) if len(selected) > 1 else None,
            spot_matrix, selected, tuple(len(group[spot]) for spot in selected),
        ))
    return SpotSummary(tuple(curves), {
        "schema": "descriptive-discovery-background-summary/v1",
        "display_mode": "baseline_corrected", "baseline_method": background.method,
        "used_for_inference": False, "n_spots": len(selected),
        "intensity_units": units, "selected_spot_ids": list(selected),
        "unverified_metadata": sorted(unverified),
        "contributor_record_ids": sorted(trace.record_id for trace in contributors),
        "excluded_spot_ids": sorted(catalogue - set(selected)),
        "averaging": "replicate_mean_within_spot_then_equal_spot_mean",
        "grid_rule": rule, "coverage_cm1": [float(grid[0]), float(grid[-1])],
        "warnings": [warning for warning in background.warnings if "nonconverged" in warning],
    })
