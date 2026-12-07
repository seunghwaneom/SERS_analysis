"""Independent descriptive cohort execution; no cross-item fitting or pooling."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, RLock, Thread
from types import MappingProxyType
from typing import Any, Callable, Mapping

from .config import AnalysisConfig, acquisition_profile_sha256, build_analysis_plan_draft, built_in_acquisition_profile
from .comparison_plot_evidence import encode_comparison_plot_result
from .io import AdmissionEntry, AdmissionResult, iter_asc_filepaths, load_spectral_record, parse_metadata
from .multicohort_store import (
    COMPARISON_WINDOW_POLICY, COMPARISON_WINDOW_VERSION, ComparisonStore, StoredComparison,
    comparison_item_sha256, comparison_window_conflicts, load_comparison,
)
from .multicohort_summary import ProjectionInputs, capture_projection_inputs, project_comparison_inputs, summarize_cohort
from .multicohort_types import CohortEntry, CohortProjection, ComparisonRequest, ItemStatus, ReferenceEntry, ReferenceRow
from .pipeline import _staged_preprocessing_provenance, auto_confirm_blocking_codes, run_analysis_on_records
from .reference_records import reference_coverage, reference_rows
from .scenarios import analysis_plan_to_dict, load_analysis_plan
from .spot_summary import navigational_folder
from .types import AnalysisPlanDraft, AnalysisResult, ResolvedAnalysisPlan, canonical_json_bytes


def comparison_worker_count(cohort_count: int, requested: int = 0) -> int:
    """Resolve 0 (automatic) or an explicit limit to useful cohort processes."""
    if type(cohort_count) is not int or cohort_count < 1:
        raise ValueError("cohort_count must be a positive integer")
    if type(requested) is not int or requested < 0:
        raise ValueError("requested workers must be a non-negative integer")
    limit = requested or min(4, os.process_cpu_count() or 1)
    return min(cohort_count, limit)


class ComparisonCancelled(RuntimeError):
    """Cooperative cancellation, checked by intake and the existing fitter."""


@dataclass(frozen=True, slots=True)
class ComparisonProgress:
    """Completed work units in one stage, independent of scientific results."""

    item_id: str
    stage: str
    completed: int
    total: int


class MembershipMismatch(ValueError):
    """The literal cohort's current membership differs from the request."""


class CancellationToken:
    """Event with subscriptions, so process cancellation needs no polling."""

    def __init__(self) -> None:
        self._event = Event()
        self._lock = RLock()
        self._callbacks: list[Callable[[], None]] = []

    def is_set(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        with self._lock:
            self._event.set()
            for callback in tuple(self._callbacks):
                callback()

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            self._callbacks.append(callback)
            if self.is_set():
                callback()

        def unsubscribe() -> None:
            with self._lock:
                self._callbacks.remove(callback)
        return unsubscribe


@dataclass(frozen=True, slots=True)
class ItemOutcome:
    status: ItemStatus
    projection: CohortProjection | None = None
    references: tuple[ReferenceRow, ...] = ()
    plan: dict[str, Any] | None = None
    admission: dict[str, Any] = field(default_factory=dict)
    result: AnalysisResult | None = field(default=None, repr=False, compare=False)
    descriptor_inputs: ProjectionInputs | None = field(default=None, repr=False, compare=False)
    comparison_window: Mapping[str, Any] | None = None
    gallery_evidence: bytes | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class WindowCompatibility:
    """C/A-only comparison gate; independent fit lifecycle and numbers stay intact."""

    window_conflicts: Mapping[str, tuple[str, ...]]
    region_windows: Mapping[str, tuple[tuple[float, float], ...]]
    policy: str = "cohort_selected_region"
    comparison_windows: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))


def window_compatibility(cohorts: Mapping[str, CohortProjection]) -> WindowCompatibility:
    return WindowCompatibility(
        comparison_window_conflicts(cohorts),
        MappingProxyType({
            item_id: tuple(region.window_cm1 for region in projection.regions)
            for item_id, projection in cohorts.items()
        }),
    )


@dataclass(frozen=True, slots=True)
class ComparisonRun:
    stored: StoredComparison
    outcomes: tuple[ItemOutcome, ...]

    @property
    def compatibility(self) -> WindowCompatibility:
        """Replay consumers get the same gate and actual bounds as live consumers."""
        gate = window_compatibility(self.stored.cohorts)
        return replace(gate, window_conflicts=self.stored.window_conflicts,
                       policy=self.stored.window_policy, comparison_windows=self.stored.comparison_windows)


def config_from_plan(plan: AnalysisPlanDraft | ResolvedAnalysisPlan, source: str) -> AnalysisConfig:
    """Rebuild the numerical config from its saved provenance, not current defaults."""
    provenance = json.loads(canonical_json_bytes(plan.preprocessing_provenance))
    despike, leveling, fitting = (provenance[key] for key in ("despike", "endpoint_leveling", "fitting"))
    return AnalysisConfig(
        base_dir=source, acquisition_profile=plan.acquisition_profile,
        acquisition_profile_sha256=provenance["profile_sha256"],
        profile_source_kind=provenance["profile_source_kind"], profile_base_id=provenance["profile_base_id"],
        spectrum_normalization=provenance["normalization"],
        despike_enabled=despike["enabled"], despike_threshold=despike["threshold"],
        despike_max_passes=despike["max_passes"], despike_max_width_cm1=despike["max_width_cm1"],
        endpoint_leveling_enabled=leveling["enabled"], endpoint_leveling_fraction=leveling["fraction"],
        **{key: fitting[key] for key in (
            "assessment_fit_attempts", "assessment_fit_maxfev", "assessment_fit_tolerance",
            "fit_attempts", "fit_maxfev", "random_seed",
        )},
    )


def default_config(request: ComparisonRequest) -> AnalysisConfig:
    profile = built_in_acquisition_profile(request.profile_id)
    return AnalysisConfig(
        base_dir=".", acquisition_profile=profile, acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
    )


def _admit(
    entry: CohortEntry | ReferenceEntry, cancel_check: Callable[[], None],
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> AdmissionResult:
    # Inspect filenames first: sibling literal compounds are outside this item,
    # and so is a nested folder such as ``OCV/`` that intake made its own item.
    # New files in the item's own folders, sibling SPOT folders included, are not.
    folders = {navigational_folder(path) for path in entry.member_paths}
    discovered = tuple(sorted(
        path for path in iter_asc_filepaths(entry.source_dir)
        if navigational_folder(path) in folders
        and parse_metadata(path, Path(path).name, "none", "unknown", False)["sam_compound"] == entry.molecule
    ))
    if set(discovered) != set(entry.member_paths):
        raise MembershipMismatch(
            f"missing={sorted(set(entry.member_paths) - set(discovered))}; "
            f"unexpected={sorted(set(discovered) - set(entry.member_paths))}"
        )
    loaded = []
    if progress_callback is not None:
        progress_callback("load", 0, len(discovered))
    for path in discovered:
        cancel_check()
        if not Path(path).resolve().is_relative_to(Path(entry.source_dir).resolve()):
            raise ValueError(f"Source leaves its intake root: {path}")
        record = load_spectral_record(path)
        if (
            record.metadata["date_dir"] != entry.date
            or record.metadata["metal_group_path"] != (entry.metal_folder_label or "Unknown")
        ):
            raise MembershipMismatch(f"date/metal folder differs from request: {path}")
        loaded.append(AdmissionEntry(path, record))
        if progress_callback is not None:
            progress_callback("load", len(loaded), len(discovered))
    return AdmissionResult(discovered, tuple(loaded), ())


def _ledger(admission: AdmissionResult) -> dict[str, Any]:
    return {
        "discovered_record_ids": list(admission.discovered),
        "admitted": [
            {"record_id": record.filepath, "raw_sha256": record.admission_binding.raw_bytes_sha256}
            for record in admission.records if record.admission_binding is not None
        ],
        "excluded": [{"record_id": entry.filepath, "reason": entry.reason} for entry in admission.skipped],
    }


def _automatic(
    admission: AdmissionResult, config: AnalysisConfig, cancel_check: Callable[[], None],
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> AnalysisResult:
    progress_options = {} if progress_callback is None else {"progress_callback": progress_callback}
    result = run_analysis_on_records(
        list(admission.records), config, input_admission=admission, cancel_check=cancel_check,
        **progress_options,
    )
    draft = result.draft
    if (
        draft is not None and draft.lifecycle == "discovered" and draft.suggested_regions
        and all(region.candidate_ids and region.selection_origin == "automatic" for region in draft.suggested_regions)
    ):
        # Exactly the no-explicit-region branch of the CLI adapter. Assessment
        # and automatic advancement remain entirely owned by the pipeline.
        selected = build_analysis_plan_draft(
            lifecycle="regions_selected", acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates, suggested_regions=(), selected_regions=tuple(draft.suggested_regions),
            preprocessing_provenance=draft.preprocessing_provenance,
        )
        result = run_analysis_on_records(
            list(admission.records), config, selected, input_admission=admission, cancel_check=cancel_check,
            **progress_options,
        )
    return result


def run_item(
    entry: CohortEntry | ReferenceEntry, request: ComparisonRequest, template: AnalysisConfig,
    cancel_check: Callable[[], None] = lambda: None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> ItemOutcome:
    """Run one item, retaining a final result only after ordinary resolution."""
    item_id = entry.cohort_id if isinstance(entry, CohortEntry) else entry.reference_id
    kind = "cohort" if isinstance(entry, CohortEntry) else "reference"
    ledger: dict[str, Any] = {}
    try:
        cancel_check()
        admission = _admit(entry, cancel_check, progress_callback)
        progress_options = {} if progress_callback is None else {"progress_callback": progress_callback}
        if isinstance(entry, CohortEntry):
            expected_kinds = {
                path: kind for reference in request.references if reference.in_cohort_id == entry.cohort_id
                for path, kind in zip(reference.member_paths, reference.voltage_kinds)
            }
            if any(
                r.filepath in expected_kinds and r.metadata["voltage_kind"] != expected_kinds[r.filepath]
                for r in admission.records
            ):
                raise MembershipMismatch("In-cohort reference voltage kinds differ from the request.")
        if isinstance(entry, ReferenceEntry):
            actual_kinds = {r.filepath: r.metadata["voltage_kind"] for r in admission.records}
            if any(actual_kinds[path] != expected for path, expected in zip(entry.member_paths, entry.voltage_kinds)):
                raise MembershipMismatch("Reference voltage kinds differ from the request.")
            coverage = reference_coverage(admission.records, template.acquisition_profile.region_search.search_range_cm1)
            kept = set(coverage.covering_record_ids)
            admission = AdmissionResult(
                admission.discovered, tuple(e for e in admission.loaded if e.filepath in kept),
                tuple(AdmissionEntry(e.record_id, reason=e.reason) for e in coverage.excluded),
            )
        ledger = _ledger(admission)
        if not admission.records:
            return ItemOutcome(ItemStatus(item_id, kind, "resolved"), admission=ledger)
        if isinstance(entry, CohortEntry) and not any(
            r.metadata["is_voltage_applied"] for r in admission.records
        ):
            raise ValueError("An applied cohort must contain applied-potential records.")
        config = replace(template, base_dir=entry.source_dir)
        if isinstance(entry, CohortEntry) and entry.plan_source == "decided_file":
            assert entry.plan_path is not None
            if hashlib.sha256(Path(entry.plan_path).read_bytes()).hexdigest() != entry.plan_sha256:
                raise ValueError("Decided plan file hash mismatch.")
            plan = load_analysis_plan(entry.plan_path)
            config = config_from_plan(plan, entry.source_dir)
            if (
                not request.reviewed_per_cohort_profiles
                and config.acquisition_profile.profile_id != request.profile_id
            ):
                raise ValueError("Decided plan profile differs from the comparison request.")
            # _admit already revalidated the item's explicit ASC membership.
            # A directory reload would widen that reviewed scope to unpaired SIFs.
            result = run_analysis_on_records(
                list(admission.records), config, plan, input_admission=admission, cancel_check=cancel_check,
                **progress_options,
            )
        elif request.auto_policy == "cli_auto_unambiguous":
            result = _automatic(admission, config, cancel_check, progress_callback)
        else:
            draft = build_analysis_plan_draft(
                lifecycle="needs_discovery", acquisition_profile=config.acquisition_profile,
                preprocessing_provenance=_staged_preprocessing_provenance(config),
            )
            return ItemOutcome(
                ItemStatus(item_id, kind, "needs_analyst_decision", ("automatic_policy_not_authorized",)),
                plan=analysis_plan_to_dict(draft), admission=ledger,
            )
        cancel_check()
        if result.plan is None or result.draft is not None:
            draft = result.draft
            reasons = [f"lifecycle={draft.lifecycle}" if draft is not None else "no_resolved_plan"]
            if draft is not None:
                for recommendation in draft.recommendations:
                    reasons.append(f"{recommendation.region_id}:{recommendation.status}")
                    reasons.extend(auto_confirm_blocking_codes(recommendation))
            return ItemOutcome(
                ItemStatus(item_id, kind, "needs_analyst_decision", tuple(dict.fromkeys(reasons))),
                plan=analysis_plan_to_dict(draft) if draft is not None else None, admission=ledger,
            )
        if {r.filepath for r in (result.source_records or result.raw_records)} != {r.filepath for r in admission.records}:
            raise MembershipMismatch("Final result membership differs from admitted members.")
        rows = tuple(row for region in result.region_results for row in reference_rows(
            result, region.region.region_id, request.c_window, owner_id=item_id,
            rel_a_convention=request.rel_a_convention,
        ))
        projection = summarize_cohort(
            result, entry, c_window=request.c_window, rel_a_convention=request.rel_a_convention,
        ) if isinstance(entry, CohortEntry) else None
        return ItemOutcome(
            ItemStatus(item_id, kind, "resolved"), projection, rows,
            analysis_plan_to_dict(result.plan), ledger, result,
        )
    except ComparisonCancelled:
        return ItemOutcome(ItemStatus(item_id, kind, "cancelled", ("cancelled",)), admission=ledger)
    except MembershipMismatch as exc:
        return ItemOutcome(ItemStatus(item_id, kind, "membership_mismatch", (str(exc),)), admission=ledger)
    except Exception as exc:
        return ItemOutcome(ItemStatus(item_id, kind, "failed", (f"{type(exc).__name__}: {exc}",)), admission=ledger)


def _capture_outcome(outcome: ItemOutcome) -> ItemOutcome:
    if outcome.status.state != "resolved" or outcome.result is None:
        return outcome
    inputs = capture_projection_inputs(
        outcome.result, owner_id=outcome.status.item_id,
        projection=outcome.projection, references=outcome.references,
    )
    assert outcome.result.plan is not None
    return replace(
        outcome, descriptor_inputs=inputs,
        plan=outcome.plan if outcome.plan is not None else analysis_plan_to_dict(outcome.result.plan),
        gallery_evidence=(
            encode_comparison_plot_result(outcome.result) if outcome.projection is not None else None
        ),
    )


def _run_captured_item(
    entry: CohortEntry | ReferenceEntry, request: ComparisonRequest, config: AnalysisConfig,
    check: Callable[[], None], progress_callback: Callable[[ComparisonProgress], None] | None = None,
) -> ItemOutcome:
    item_id = entry.cohort_id if isinstance(entry, CohortEntry) else entry.reference_id

    def report(stage: str, completed: int, total: int) -> None:
        if progress_callback is not None:
            progress_callback(ComparisonProgress(item_id, stage, completed, total))

    options = () if progress_callback is None else (report,)
    outcome = run_item(entry, request, config, check, *options)
    if progress_callback is not None and outcome.status.state != "cancelled":
        report("comparison_capture", 0, 1)
    captured = _capture_outcome(outcome)
    if progress_callback is not None and outcome.status.state != "cancelled":
        report("comparison_capture", 1, 1)
    return captured


def _process_item(
    entry: CohortEntry, request: ComparisonRequest, config: AnalysisConfig, cancelled: Any,
    progress_queue: Any = None,
) -> ItemOutcome:
    def check() -> None:
        if cancelled.is_set():
            raise ComparisonCancelled()
    # Capture descriptors and closed gallery bytes before dropping the live
    # result; MappingProxyType/figure objects must not cross the process boundary.
    return replace(_run_captured_item(
        entry, request, config, check, None if progress_queue is None else progress_queue.put,
    ), result=None)


def _persist(store: ComparisonStore, outcome: ItemOutcome) -> ItemOutcome:
    status = outcome.status
    if outcome.projection is not None:
        store.write_cohort(
            outcome.projection, plan=outcome.plan, admission=outcome.admission,
            comparison_window=outcome.comparison_window, references=outcome.references,
            source_bindings=outcome.descriptor_inputs.source_bindings if outcome.descriptor_inputs else None,
            gallery_evidence=outcome.gallery_evidence,
        )
    else:
        assets = {"admission.json": canonical_json_bytes(outcome.admission)}
        if outcome.descriptor_inputs is not None:
            assets["source-bindings.json"] = canonical_json_bytes(
                [list(binding) for binding in outcome.descriptor_inputs.source_bindings],
            )
        if outcome.comparison_window is not None:
            assets["comparison-window.json"] = canonical_json_bytes(outcome.comparison_window)
        if status.state == "resolved":
            assets["summary.json"] = canonical_json_bytes([row.to_dict() for row in outcome.references])
            if outcome.plan is not None:
                assets["analysis-plan.json"] = canonical_json_bytes(outcome.plan)
        elif outcome.plan is not None:
            directory = "cohorts" if status.kind == "cohort" else "references"
            digest = hashlib.sha256(status.item_id.encode("utf-8")).hexdigest()
            status = replace(status, draft_path=f"{directory}/{digest}/draft.json")
            assets["draft.json"] = canonical_json_bytes(outcome.plan)
        # Use the store's single item publication boundary so the reference
        # exclusion ledger and saved drafts are hash-bound with their status.
        store._write_item(status, assets)
    return replace(outcome, status=status)


def _freeze_windows(request: ComparisonRequest, outcomes: list[ItemOutcome]) -> list[ItemOutcome]:
    """Fit barrier: freeze literal-molecule bounds before any immutable item."""
    entries = [*request.cohorts, *(r for r in request.references if r.in_cohort_id is None)]
    by_id = {outcome.status.item_id: outcome for outcome in outcomes}
    projected = dict(by_id)
    for molecule in dict.fromkeys(entry.molecule for entry in entries):
        originals, excluded = [], []
        for entry in entries:
            if entry.molecule != molecule:
                continue
            item_id = entry.cohort_id if isinstance(entry, CohortEntry) else entry.reference_id
            outcome = by_id[item_id]
            inputs = outcome.descriptor_inputs
            if outcome.status.state != "resolved" or inputs is None or not inputs.regions:
                if outcome.status.state == "resolved" and (outcome.projection is not None or outcome.references):
                    raise ValueError(f"Resolved item {item_id!r} is missing native descriptor inputs.")
                excluded.append({
                    "item_id": item_id, "state": outcome.status.state,
                    "reason": "no_selected_region" if outcome.status.state == "resolved" else outcome.status.state,
                })
                continue
            originals.append({
                "item_id": item_id, "plan_sha256": inputs.plan_sha256,
                "input_sha256": inputs.content_sha256(),
                "source_bindings": [{"record_id": path, "raw_sha256": digest}
                                    for path, digest in inputs.source_bindings],
                "regions": [{"region_id": region.region_id, "bounds_cm1": list(region.original_bounds_cm1)}
                            for region in inputs.regions],
            })
        windows = [region["bounds_cm1"] for item in originals for region in item["regions"]]
        intersection = (max(b[0] for b in windows), min(b[1] for b in windows)) if windows else None
        reason = (
            "no_selected_region" if not originals else
            "unmatched_multiple_regions" if any(len(item["regions"]) != 1 for item in originals) else
            "empty_intersection" if intersection is not None and intersection[0] >= intersection[1] else None
        )
        bounds = intersection if reason is None else None
        for original in originals:
            item_id = original["item_id"]
            outcome = by_id[item_id]
            assert outcome.descriptor_inputs is not None
            projection, references = project_comparison_inputs(
                outcome.descriptor_inputs, ca_bounds_cm1=bounds, unavailable_reason=reason,
                rel_a_convention=request.rel_a_convention,
            )
            audit = {
                "schema_version": COMPARISON_WINDOW_VERSION, "policy": COMPARISON_WINDOW_POLICY,
                "item_id": item_id, "molecule": molecule,
                "contributors": [item["item_id"] for item in originals],
                "original_windows": originals, "excluded_items": excluded,
                "intersection_bounds_cm1": intersection, "common_bounds_cm1": bounds,
                "unavailable_reason": reason, "input_owner_id": item_id,
                "input_sha256": original["input_sha256"],
                "projection_sha256": comparison_item_sha256(projection, references),
            }
            projected[item_id] = replace(outcome, projection=projection, references=references, comparison_window=audit)
    return [projected[outcome.status.item_id] for outcome in outcomes]


def run_comparison(
    request: ComparisonRequest, output_root: str | Path, *,
    config: AnalysisConfig | None = None, progress: Callable[[ItemStatus], None] | None = None,
    compatibility: Callable[[WindowCompatibility], None] | None = None,
    cancel: CancellationToken | None = None,
    progress_callback: Callable[[ComparisonProgress], None] | None = None,
) -> ComparisonRun:
    """Fit independently once, freeze molecule windows, then publish new items."""
    from multiprocessing import Manager
    template = default_config(request) if config is None else config
    if template.acquisition_profile.profile_id != request.profile_id:
        raise ValueError("Template profile differs from the comparison request.")
    store = ComparisonStore(output_root, request)
    cancelled = CancellationToken() if cancel is None else cancel
    outcomes: list[ItemOutcome] = []

    def check() -> None:
        if cancelled.is_set():
            raise ComparisonCancelled()

    if request.workers == 1:
        for cohort in request.cohorts:
            outcomes.append(_run_captured_item(cohort, request, template, check, progress_callback))
    else:
        with Manager() as manager:
            shared_cancel = manager.Event()
            unsubscribe = cancelled.subscribe(shared_cancel.set)
            progress_queue = manager.Queue() if progress_callback is not None else None
            relay_errors: list[Exception] = []

            def relay() -> None:
                assert progress_queue is not None and progress_callback is not None
                while (event := progress_queue.get()) is not None:
                    try:
                        progress_callback(event)
                    except Exception as exc:
                        # Keep draining so workers and shutdown cannot deadlock.
                        if not relay_errors:
                            relay_errors.append(exc)

            relay_thread = Thread(target=relay, name="comparison-progress", daemon=True) if progress_queue else None
            if relay_thread is not None:
                relay_thread.start()
            try:
                with ProcessPoolExecutor(max_workers=request.workers) as executor:
                    options = () if progress_queue is None else (progress_queue,)
                    futures = [executor.submit(_process_item, c, request, template, shared_cancel, *options)
                               for c in request.cohorts]
                    for future in futures:
                        outcomes.append(future.result())
            finally:
                unsubscribe()
                if relay_thread is not None:
                    progress_queue.put(None)
                    relay_thread.join()
            if relay_errors:
                raise relay_errors[0]
    for reference in request.references:
        if reference.in_cohort_id is None:
            outcomes.append(_run_captured_item(reference, request, template, check, progress_callback))
    if not cancelled.is_set() and not any(outcome.status.state == "cancelled" for outcome in outcomes):
        outcomes = _freeze_windows(request, outcomes)
    if cancelled.is_set() or any(outcome.status.state == "cancelled" for outcome in outcomes):
        outcomes = [ItemOutcome(ItemStatus(o.status.item_id, o.status.kind, "cancelled", ("cancelled",)),
                                admission=o.admission) for o in outcomes]
    by_id = {outcome.status.item_id: outcome for outcome in outcomes}
    for reference in request.references:
        if reference.in_cohort_id is None:
            continue
        parent = by_id[reference.in_cohort_id]
        if parent.status.state == "resolved":
            rows = tuple(
                replace(row, owner_id=reference.reference_id) for row in parent.references
                if row.record_id in reference.member_paths
            )
            audit = dict(parent.comparison_window) if parent.comparison_window is not None else None
            if audit is not None:
                audit.update(item_id=reference.reference_id, projection_sha256=comparison_item_sha256(None, rows))
            outcome = ItemOutcome(ItemStatus(reference.reference_id, "reference", "resolved"),
                                  references=rows, comparison_window=audit)
        else:
            outcome = ItemOutcome(ItemStatus(
                reference.reference_id, "reference", parent.status.state,
                (f"cohort_{parent.status.state}:{reference.in_cohort_id}",),
            ))
        by_id[reference.reference_id] = outcome
    order = [entry.cohort_id for entry in request.cohorts] + [entry.reference_id for entry in request.references]
    published = []
    if progress_callback is not None:
        progress_callback(ComparisonProgress("", "comparison_save", 0, len(order)))
    for item_id in order:
        published.append(_persist(store, by_id[item_id]))
        if progress_callback is not None:
            progress_callback(ComparisonProgress("", "comparison_save", len(published), len(order)))
        if progress is not None:
            progress(published[-1].status)
    if progress_callback is not None:
        progress_callback(ComparisonProgress("", "comparison_validate", 0, 1))
    result = ComparisonRun(load_comparison(output_root), tuple(published))
    if progress_callback is not None:
        progress_callback(ComparisonProgress("", "comparison_validate", 1, 1))
    if compatibility is not None:
        compatibility(result.compatibility)
    return result
