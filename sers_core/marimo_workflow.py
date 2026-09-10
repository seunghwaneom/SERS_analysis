"""Native marimo adapter for the shared, scientifically guarded staged workflow.

Long operations run on a private state snapshot. Only ``poll`` publishes that
snapshot, so cancellation, reset and failed operations cannot replace UI state.
This module deliberately has no marimo dependency.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread, local
from typing import Callable

from .config import AnalysisConfig, build_analysis_plan_draft, built_in_acquisition_profile, derive_acquisition_profile
from .explorer_redesign import StagedExplorerController, _analysis_config
from .fit_window_review import padded_peak_region
from .io import AdmissionEntry, AdmissionResult, InputAdmissionError, load_spectral_data, load_spectral_record
from .pipeline import run_analysis_on_records
from .types import AnalysisResult, BaselineSpec, CandidateSet, ModelChoice, SpectralRecord, freeze_json_mapping


@dataclass
class _WorkflowState:
    source: str = ""
    controller: StagedExplorerController | None = None
    config: AnalysisConfig | None = None
    records: list[SpectralRecord] = field(default_factory=list)
    full_candidates: CandidateSet | None = None
    warnings: tuple[str, ...] = ()
    result: AnalysisResult | None = None
    publication_package: object | None = None
    last_export: Path | None = None


class MarimoWorkflow:
    """One analyst session; call ``poll`` from the notebook's refresh cell."""

    def __init__(self) -> None:
        self._published = _WorkflowState()
        self._local = local()
        self._events: Queue = Queue()
        self._worker: Thread | None = None
        self._cancel = Event()
        self._generation = 0
        self._closed = False
        self.status = "Configure a source and discover candidates."
        self.error: str | None = None
        self.busy = False
        self.revision = 0

    @property
    def _state(self) -> _WorkflowState:
        return getattr(self._local, "state", self._published)

    @property
    def controller(self):
        return self._state.controller

    @property
    def draft(self):
        return self.controller.draft if self.controller is not None else None

    @property
    def config(self):
        return self._state.config

    @property
    def records(self):
        return self._state.records

    @property
    def warnings(self):
        return self._state.warnings

    admission_warnings = warnings

    @property
    def result(self):
        return self._state.result

    @property
    def publication_package(self):
        return self._state.publication_package

    @property
    def last_export(self):
        return self._state.last_export

    def _guard(self) -> None:
        if self._closed:
            raise ValueError("This workflow is closed.")
        if self.busy and not hasattr(self._local, "state"):
            raise ValueError("Wait for the current operation or cancel it first.")

    def _require_controller(self) -> StagedExplorerController:
        self._guard()
        if self.controller is None:
            raise ValueError("Configure an ASC source before continuing.")
        return self.controller

    def _check_cancel(self) -> None:
        event = getattr(self._local, "cancel", None)
        if event is not None and event.is_set():
            raise CancelledError("Operation cancelled.")

    def _changed(self, message: str) -> None:
        if hasattr(self._local, "state"):
            self._local.message = message
        else:
            self.status, self.error = message, None
            self.revision += 1

    def _progress(self, stage: str, current: int, total: int) -> None:
        self._check_cancel()
        if hasattr(self._local, "state"):
            self._events.put((self._local.generation, "progress", f"{stage}: {current}/{total}"))

    def configure(self, source: str, low: float, high: float, baseline: str = "arpls",
                  endpoint_leveling: bool = False, *, assessment_fit_attempts: int = 2,
                  assessment_fit_maxfev: int = 1200) -> None:
        self._guard()
        for name, value in (("assessment_fit_attempts", assessment_fit_attempts),
                            ("assessment_fit_maxfev", assessment_fit_maxfev)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not source.strip():
            raise ValueError("Provide a local ASC file or directory.")
        source_path = Path(source.strip()).expanduser().resolve(strict=True)
        if source_path.is_file() and source_path.suffix.lower() != ".asc":
            raise ValueError("Choose an ASC file or a directory containing ASC files.")
        if baseline not in {"arpls", "endpoint"}:
            raise ValueError("Choose arpls or endpoint baseline.")
        if not isinstance(endpoint_leveling, bool):
            raise ValueError("endpoint_leveling must be boolean.")
        profile = built_in_acquisition_profile()
        selected_baseline = profile.discovery.baseline
        if baseline == "endpoint":
            selected_baseline = BaselineSpec(
                method="endpoint", parameters=freeze_json_mapping({}),
                context_pad_cm1=selected_baseline.context_pad_cm1,
                provider="project_endpoint", provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            )
        profile = derive_acquisition_profile(
            profile,
            region_search=replace(profile.region_search, search_range_cm1=(float(low), float(high)),
                                  fallback_region_cm1=(float(low), float(high))),
            discovery=replace(profile.discovery, baseline=selected_baseline),
        )
        controller = StagedExplorerController(
            mode="advanced", acquisition_profile=profile, profile_source_kind="ui_override",
            discover_candidates=lambda _paths, _profile: self._discover_in_window(),
            assess_regions=lambda _paths, draft: self._run_pipeline(draft, assessment_only=True),
        )
        controller.invalidate_for_preprocessing_change(
            despike_enabled=True, endpoint_leveling_enabled=endpoint_leveling,
        )
        provenance = dict(controller.draft.preprocessing_provenance)
        fitting = dict(provenance["fitting"])
        fitting.update({
            "assessment_fit_attempts": assessment_fit_attempts,
            "assessment_fit_maxfev": assessment_fit_maxfev,
        })
        provenance["fitting"] = fitting
        controller._publish(build_analysis_plan_draft(
            lifecycle=controller.draft.lifecycle,
            acquisition_profile=controller.draft.acquisition_profile,
            preprocessing_provenance=provenance,
        ))
        state = _WorkflowState(source=str(source_path), controller=controller)
        state.config = _analysis_config(state.source, profile, source_kind="ui_override",
                                        provenance=controller.draft.preprocessing_provenance)
        if hasattr(self._local, "state"):
            self._local.state = state
        else:
            self._published = state
        self._changed("Source configured; discover candidates next.")

    def _run_pipeline(self, plan=None, *, assessment_only: bool = False):
        controller = self._require_controller()
        config = _analysis_config(
            self._state.source, controller.draft.acquisition_profile,
            source_kind=controller.profile_source_kind,
            provenance=controller.draft.preprocessing_provenance,
        )
        self._state.config = config
        return run_analysis_on_records(
            self.records, config, plan if plan is not None else controller.draft,
            assessment_only=assessment_only, cancel_check=self._check_cancel,
            progress_callback=self._progress,
        )

    def _discover_in_window(self):
        discovered = self._run_pipeline().draft
        if discovered is None or discovered.candidates is None:
            raise ValueError("Discovery did not return candidate evidence.")
        candidates = discovered.candidates
        self._state.full_candidates = candidates
        low, high = discovered.acquisition_profile.region_search.search_range_cm1
        native_low, native_high = candidates.search_range_cm1
        if low < native_low or high > native_high:
            raise ValueError(
                f"Requested candidate window {low:g}–{high:g} cm⁻¹ is outside "
                f"shared native coverage {native_low:g}–{native_high:g} cm⁻¹."
            )
        included = tuple(item for item in candidates.candidates if low <= item.center_cm1 <= high)
        provenance = dict(discovered.preprocessing_provenance)
        provenance["marimo_candidate_window"] = {
            "policy": "filter_full_domain_candidate_centers",
            "range_cm1": (low, high),
            "source_discovery_range_cm1": candidates.search_range_cm1,
            "included_candidate_ids": tuple(item.candidate_id for item in included),
            "excluded_candidate_ids": tuple(item.candidate_id for item in candidates.candidates
                                            if item not in included),
        }
        return build_analysis_plan_draft(
            lifecycle="discovered", acquisition_profile=discovered.acquisition_profile,
            candidates=replace(candidates, search_range_cm1=(low, high), candidates=included),
            preprocessing_provenance=provenance,
        )

    def discover(self):
        controller = self._require_controller()
        self._check_cancel()
        if Path(self._state.source).is_file():
            record = load_spectral_record(self._state.source)
            self._check_cancel()
            entry = AdmissionEntry(self._state.source, record=record)
            admission = AdmissionResult((self._state.source,), (entry,), ())
        else:
            admission = load_spectral_data(self._state.source, cancel_check=self._check_cancel)
        warnings = tuple(f"{item.filepath}: {item.reason}" for item in admission.skipped)
        if warnings:
            raise InputAdmissionError("Some ASC files could not be admitted:\n" + "\n".join(warnings))
        admission.require_complete()
        self._state.records = list(admission.records)
        controller.preview((self._state.source,))
        self._state.warnings = warnings + controller.draft.candidates.warnings
        self._state.result = None
        self._state.publication_package = None
        self._state.last_export = None
        self._changed(f"Discovered candidates in {len(self.records)} native spectra.")
        return self.draft

    def _invalidate_result(self) -> None:
        self._state.result = None
        self._state.publication_package = None
        self._state.last_export = None

    def select_candidates(self, ids: tuple[str, ...], merge: bool = False):
        controller = self._require_controller()
        controller.select_regions(candidate_ids=() if merge else tuple(ids),
                                  merged_candidate_groups=(tuple(ids),) if merge else ())
        self._invalidate_result()
        self._changed("Regions selected; assess the eligible models next.")
        return self.draft

    def select_manual_region(self, low: float, high: float):
        self._require_controller().select_regions(manual_bounds=((low, high),))
        self._invalidate_result()
        self._changed("Manual region selected; assess the eligible models next.")
        return self.draft

    def select_padded_candidates(self, ids: tuple[str, ...], padding_cm1: float = 200.0):
        """Prepare a broad native region without averaging or scaling fit inputs."""
        controller = self._require_controller()
        candidates = self._state.full_candidates or self.draft.candidates
        if candidates is None:
            raise ValueError("Discover candidates before requesting a padded fit window.")
        region, audit = padded_peak_region(candidates, ids, padding_cm1=padding_cm1)
        provenance = dict(self.draft.preprocessing_provenance)
        provenance["fit_window_review"] = audit
        controller._publish(build_analysis_plan_draft(
            lifecycle="regions_selected", acquisition_profile=self.draft.acquisition_profile,
            candidates=candidates, selected_regions=(region,),
            preprocessing_provenance=provenance,
        ))
        self._invalidate_result()
        self._changed(f"Padded region {region.bounds_cm1}; assess models next.")
        return self.draft

    def assess(self):
        controller = self._require_controller()
        controller.assess((self._state.source,))
        self._state.result = controller.result
        self._changed("Assessment complete; confirm an eligible model for each region.")
        return self.draft

    def decide(self, region_id: str, choice: ModelChoice):
        self._require_controller().decide(
            region_id, choice,
            override_reason=(f"Marimo analyst explicitly selected {choice.family}, "
                             f"{choice.component_count} component(s), from the eligible model checklist."),
        )
        self._invalidate_result()
        self._changed("Model decision saved.")
        return self.draft

    def accept_recommendations(self):
        self._require_controller().accept_recommendations()
        self._invalidate_result()
        self._changed("Recommended model decisions saved.")
        return self.draft

    def refit_region(self, region_id: str):
        controller = self._require_controller()
        controller.iterative_refit_region(region_id)
        self._invalidate_result()
        controller.assess((self._state.source,))
        self._state.result = controller.result
        provenance = dict(controller.draft.preprocessing_provenance)
        requests = dict(dict(provenance["iterative_refit"])["regions"])[region_id]
        latest = list(requests)[-1]
        outcome = dict(list(dict(latest)["attempts"])[-1])["outcome"]
        self._changed(f"Iterative refit complete: {outcome}.")
        return self.draft

    def widen_region(self, region_id: str):
        self._require_controller().widen_no_eligible_region(region_id)
        self._invalidate_result()
        return self.assess()

    def run_final(self):
        controller = self._require_controller()
        plan = controller.promote()
        result = self._run_pipeline(plan)
        if result.plan is None or result.draft is not None:
            raise ValueError("Final analysis did not produce a resolved result.")
        self._invalidate_result()
        controller.result = self._state.result = result
        self._changed("Final analysis complete; results and publication figures are ready.")
        return result

    def export_result(self, destination: str):
        from .reporting import write_report_manifest

        self._require_controller()
        if self.result is None or self.result.plan is None:
            raise ValueError("Run final analysis before exporting a resolved report.")
        if not str(destination).strip():
            raise ValueError("Provide an output directory.")
        output = Path(destination).expanduser().resolve()
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError("Report output already exists; choose a new or empty directory.")
        write_report_manifest(self.result, output, cancel_check=self._check_cancel)
        self._state.last_export = output / "summary_manifest.json"
        self._changed(f"Resolved report saved: {self.last_export}")
        return self.last_export

    def export_publication(self, destination: str):
        from .stark_publication_run import export_stark_publication_result

        self._require_controller()
        if self.result is None or self.result.plan is None or self.config is None:
            raise ValueError("Run final analysis before exporting a publication package.")
        if not str(destination).strip():
            raise ValueError("Provide a new publication output directory.")
        self._state.publication_package = export_stark_publication_result(
            self.result, self.config, destination, mode="characterize",
            cancel_check=self._check_cancel, progress_callback=self._progress,
        )
        self._changed(f"Publication package saved: {Path(destination).resolve()}")
        return self.publication_package

    def start(self, operation: Callable[[], object], label: str) -> None:
        self._guard()
        self._generation += 1
        generation = self._generation
        snapshot = replace(self._published, controller=copy(self.controller), records=list(self.records))
        cancellation = self._cancel = Event()
        self.busy, self.error, self.status = True, None, label
        self.revision += 1

        def run() -> None:
            self._local.state, self._local.cancel = snapshot, cancellation
            self._local.generation, self._local.message = generation, f"{label} complete."
            try:
                operation()
                self._check_cancel()
                outcome = (self._local.state, self._local.message, None)
            except CancelledError:
                outcome = (None, "Operation cancelled; previous valid state retained.", None)
            except Exception as error:
                outcome = (None, f"{label} failed.", f"{type(error).__name__}: {error}")
            self._events.put((generation, "complete", outcome))

        self._worker = Thread(target=run, daemon=True, name="sers-marimo-workflow")
        self._worker.start()

    def cancel(self) -> None:
        if self.busy:
            self._cancel.set()
            self.status = "Cancellation requested; waiting for the current operation to stop."
            self.revision += 1

    def poll(self) -> bool:
        changed = False
        while True:
            try:
                generation, kind, payload = self._events.get_nowait()
            except Empty:
                break
            if kind == "complete":
                self.busy = False
                self._worker = None
                changed = True
            if generation != self._generation or self._closed:
                continue
            if kind == "progress":
                if not self._cancel.is_set():
                    self.status = payload
                    changed = True
            else:
                state, message, error = payload
                if self._cancel.is_set():
                    self.status = "Operation cancelled; previous valid state retained."
                else:
                    if state is not None:
                        self._published = state
                    self.status, self.error = message, error
        if changed:
            self.revision += 1
        return changed

    def reset(self) -> None:
        self.cancel()
        self._generation += 1
        self._published = _WorkflowState()
        self.status, self.error = "Workflow reset. Configure a source to begin again.", None
        self.revision += 1

    def close(self) -> None:
        self.reset()
        self._closed = True
        self.status = "Workflow closed."
