"""Front-end-agnostic adapter for the shared, scientifically guarded staged workflow.

Long operations run on a private state snapshot. Only ``poll`` publishes that
snapshot, so cancellation, reset and failed operations cannot replace UI state.

This module must never import a UI framework. It is named for the analyst
session it represents, not for whichever surface happens to drive it, so that
moving to another front end does not require renaming it again.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from copy import copy, deepcopy
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread, local
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from .batch_plan import BatchExclusion, BatchPlanSource, FrozenBatchPlan, freeze_batch_plan
from .config import (
    AnalysisConfig,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    derive_acquisition_profile,
    resolve_analysis_plan,
)
from .cpa_preset import P0CPAPreset
from .frozen_export import BandResultPayload, assemble_frozen_export, make_band_result_payload, write_frozen_export
from .explorer_redesign import StagedExplorerController, _analysis_config
from .fit_window_review import padded_peak_region
from .io import (
    AdmissionEntry,
    AdmissionResult,
    InputAdmissionError,
    filter_batch_for_computation,
    load_spectral_data,
    load_spectral_record,
    partial_parse_warnings,
)
from .pipeline import run_analysis_on_records
from .potential_response_types import PotentialResponseResult, PotentialResponseSettings
from .potential_response_workflow import (
    PotentialJSONFileBinding,
    attach_potential_response_ancillary_bindings,
    load_potential_response_metadata_with_provenance,
    load_potential_response_settings_with_provenance,
    review_potential_response_records,
    run_reviewed_potential_response,
    validate_potential_response_result,
    validate_potential_response_settings,
    verify_potential_response_ancillary_bindings,
    verify_potential_response_source_current,
)
from .run_spec import NIRRunInputs, NIRRunSpec, build_run_spec
from .spot_summary import summary_cohort_id
from .types import AnalysisResult, BaselineSpec, CandidateSet, ModelChoice, SpectralRecord, canonical_sha256, freeze_json_mapping


P0_BATCH_REVISION = "sers-p0-session-batch/v1"


@dataclass(frozen=True, slots=True)
class CPABatchContext:
    """One immutable session-owned CPA batch snapshot and its published evidence."""

    preset: P0CPAPreset = field(default_factory=P0CPAPreset)
    selected_bands: tuple[str, ...] = ()
    run_spec: NIRRunSpec | None = None
    plan: FrozenBatchPlan | None = None
    band_results: tuple[tuple[str, str, BandResultPayload | None], ...] = ()
    log: tuple[str, ...] = ()
    html: str = ""
    last_export: Path | None = None


@dataclass
class _WorkflowState:
    source: str = ""
    controller: StagedExplorerController | None = None
    config: AnalysisConfig | None = None
    records: list[SpectralRecord] = field(default_factory=list)
    native_admission: AdmissionResult | None = None
    native_exclusions_acknowledged: bool = False
    native_cohort_id: str | None = None
    full_candidates: CandidateSet | None = None
    warnings: tuple[str, ...] = ()
    result: AnalysisResult | None = None
    publication_package: object | None = None
    last_export: Path | None = None
    # Potential-response state is deliberately task-local.  It never shares
    # the staged draft/result/export fields above.
    potential_source: str = ""
    potential_metadata: dict[str, Any] = field(default_factory=dict)
    potential_ancillary_bindings: tuple[PotentialJSONFileBinding, ...] = ()
    potential_window_cm1: tuple[float, float] = (1700.0, 2400.0)
    potential_intake_records: tuple[SpectralRecord, ...] = ()
    potential_experiment_id: str | None = None
    potential_records: tuple[SpectralRecord, ...] = ()
    potential_review: dict[str, Any] | None = None
    potential_settings: PotentialResponseSettings | None = None
    potential_result: PotentialResponseResult | None = None
    potential_last_export: Path | None = None
    potential_warnings: tuple[str, ...] = ()
    potential_approval_identity: str | None = None
    cpa_batch: CPABatchContext = field(default_factory=CPABatchContext)


@dataclass(frozen=True)
class _PotentialExportCommit:
    """Evidence that an atomic potential-response report was published."""

    report_path: Path

_WorkerTask = Literal["staged", "potential_response"]


class SessionWorkflow:
    """One analyst session; the surface calls ``poll`` on its own refresh tick.

    Staged NIR and direct potential-response state share only the worker
    lifecycle; their records, reviews, results, and exporters stay separate.
    """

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
        self._potential_form_blocked = False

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
    def native_admission(self) -> AdmissionResult | None:
        return self._state.native_admission

    @property
    def native_exclusions_acknowledged(self) -> bool:
        return self._state.native_exclusions_acknowledged

    @property
    def native_cohort_id(self) -> str | None:
        return self._state.native_cohort_id

    @property
    def native_cohorts(self) -> tuple[str, ...]:
        admission = self._state.native_admission
        if admission is None:
            return ()
        return tuple(sorted({summary_cohort_id(record) for record in admission.records}))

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

    @property
    def cpa_batch(self) -> CPABatchContext:
        return self._state.cpa_batch

    @property
    def cpa_batch_plan(self) -> FrozenBatchPlan | None:
        return self._state.cpa_batch.plan

    @property
    def cpa_batch_results(self) -> tuple[tuple[str, str, BandResultPayload | None], ...]:
        return self._state.cpa_batch.band_results

    @property
    def potential_source(self) -> str:
        return self._state.potential_source

    @property
    def potential_metadata(self) -> Mapping[str, Any]:
        return self._state.potential_metadata

    @property
    def potential_window_cm1(self) -> tuple[float, float]:
        return self._state.potential_window_cm1

    @property
    def potential_ancillary_bindings(self) -> tuple[PotentialJSONFileBinding, ...]:
        return self._state.potential_ancillary_bindings

    @property
    def potential_records(self) -> tuple[SpectralRecord, ...]:
        return self._state.potential_records

    @property
    def potential_experiment_id(self) -> str | None:
        return self._state.potential_experiment_id

    @property
    def potential_experiments(self) -> tuple[str, ...]:
        return tuple(sorted({
            summary_cohort_id(record)
            for record in self._state.potential_intake_records
        }))

    @property
    def potential_review(self) -> Mapping[str, Any] | None:
        return self._state.potential_review

    @property
    def potential_settings(self) -> PotentialResponseSettings | None:
        return self._state.potential_settings

    @property
    def potential_result(self) -> PotentialResponseResult | None:
        return self._state.potential_result

    @property
    def potential_last_export(self) -> Path | None:
        return self._state.potential_last_export

    @property
    def potential_warnings(self) -> tuple[str, ...]:
        return self._state.potential_warnings

    @property
    def potential_form_blocked(self) -> bool:
        """Whether a form submission was rejected while a worker was busy."""
        return self._potential_form_blocked

    @property
    def potential_approved(self) -> bool:
        identity = self._potential_approval_identity()
        return identity is not None and identity == self._state.potential_approval_identity

    def _potential_approval_identity(self) -> str | None:
        state = self._state
        if (not state.potential_records or state.potential_review is None
                or state.potential_settings is None):
            return None
        return canonical_sha256({
            "source": state.potential_source,
            "experiment_id": state.potential_experiment_id,
            "metadata": state.potential_metadata,
            "review": state.potential_review,
            "settings_sha256": state.potential_settings.settings_hash,
            "ancillary_bindings": [
                binding.to_dict() for binding in state.potential_ancillary_bindings
            ],
        })

    def _guard(self) -> None:
        if self._closed:
            raise ValueError("This workflow is closed.")
        if self.busy and not hasattr(self._local, "state"):
            raise ValueError("Wait for the current operation or cancel it first.")

    def _mark_worker_task(self, task: _WorkerTask) -> None:
        """Bind a worker generation to one state domain without inspecting UI labels."""
        if not hasattr(self._local, "state"):
            return
        active = getattr(self._local, "task", None)
        if active is not None and active != task:
            raise RuntimeError("One worker operation cannot mix staged and potential-response tasks.")
        self._local.task = task

    def _require_controller(self) -> StagedExplorerController:
        self._guard()
        self._mark_worker_task("staged")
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
        self._mark_worker_task("staged")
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
        prior = self._state
        state = _WorkflowState(
            source=str(source_path), controller=controller,
            potential_source=prior.potential_source,
            potential_metadata=deepcopy(prior.potential_metadata),
            potential_ancillary_bindings=tuple(prior.potential_ancillary_bindings),
            potential_window_cm1=prior.potential_window_cm1,
            potential_intake_records=tuple(prior.potential_intake_records),
            potential_experiment_id=prior.potential_experiment_id,
            potential_records=tuple(prior.potential_records),
            potential_review=(
                None if prior.potential_review is None else deepcopy(prior.potential_review)
            ),
            potential_settings=prior.potential_settings,
            potential_result=prior.potential_result,
            potential_last_export=prior.potential_last_export,
            potential_warnings=prior.potential_warnings,
            potential_approval_identity=prior.potential_approval_identity,
        )
        state.config = _analysis_config(state.source, profile, source_kind="ui_override",
                                        provenance=controller.draft.preprocessing_provenance)
        if hasattr(self._local, "state"):
            self._local.state = state
        else:
            self._published = state
        self._changed("Source configured; discover candidates next.")

    def block_form_submission_while_busy(self) -> None:
        """Retire a worker/result when visible potential settings change while busy."""
        if not self.busy:
            return
        self._cancel.set()
        self._generation += 1
        self._invalidate_potential_evidence()
        self._potential_form_blocked = True
        self.status = "Potential-response settings changed while busy; resubmit after cancellation."
        self.error = None
        self.revision += 1

    def _invalidate_potential_evidence(self) -> None:
        if hasattr(self._local, "state"):
            self._local.potential_evidence_invalidated = True
        self._state.potential_intake_records = ()
        self._state.potential_experiment_id = None
        self._state.potential_records = ()
        self._state.potential_review = None
        self._state.potential_result = None
        self._state.potential_last_export = None
        self._state.potential_warnings = ()
        self._state.potential_approval_identity = None

    @staticmethod
    def _without_potential_evidence(state: _WorkflowState) -> _WorkflowState:
        return replace(
            state,
            potential_intake_records=(),
            potential_experiment_id=None,
            potential_records=(),
            potential_review=None,
            potential_result=None,
            potential_last_export=None,
            potential_warnings=(),
            potential_approval_identity=None,
        )

    def configure_potential_response(
        self,
        source: str,
        settings: PotentialResponseSettings | Mapping[str, Any] | str | Path | None = None,
        metadata_overrides: Mapping[str, Any] | str | Path | None = None,
        *,
        window_cm1: Sequence[float] | None = None,
    ) -> None:
        """Configure the direct potential-response task without touching staged state."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Provide a local ASC file or directory for potential response.")
        source_path = Path(source.strip()).expanduser().resolve(strict=True)
        if source_path.is_file() and source_path.suffix.lower() != ".asc":
            raise ValueError("Choose an ASC file or a directory containing ASC files.")
        if settings is None:
            potential_settings = None
            settings_binding = None
        else:
            potential_settings, settings_binding = load_potential_response_settings_with_provenance(settings)
        metadata, metadata_binding = load_potential_response_metadata_with_provenance(
            metadata_overrides
        )
        bindings = tuple(
            binding for binding in (settings_binding, metadata_binding)
            if binding is not None
        )
        if window_cm1 is None:
            potential_window = (
                tuple(float(value) for value in potential_settings.window_cm1)
                if potential_settings is not None else (1700.0, 2400.0)
            )
        else:
            try:
                potential_window = tuple(float(value) for value in window_cm1)
            except (TypeError, ValueError) as exc:
                raise ValueError("Potential-response window must contain two finite numbers.") from exc
            if (len(potential_window) != 2
                    or not all(math.isfinite(value) for value in potential_window)
                    or potential_window[0] >= potential_window[1]):
                raise ValueError("Potential-response window must be a finite increasing pair.")
            if (potential_settings is not None
                    and tuple(potential_settings.window_cm1) != potential_window):
                raise ValueError("Potential-response window conflicts with settings.window_cm1.")
        state = replace(
            self._state,
            potential_source=str(source_path),
            potential_metadata=dict(metadata),
            potential_ancillary_bindings=bindings,
            potential_window_cm1=potential_window,
            potential_intake_records=(),
            potential_experiment_id=None,
            potential_records=(),
            potential_review=None,
            potential_settings=potential_settings,
            potential_result=None,
            potential_last_export=None,
            potential_warnings=(),
            potential_approval_identity=None,
        )
        if hasattr(self._local, "state"):
            self._local.state = state
        else:
            self._published = state
        if not hasattr(self._local, "state"):
            self._potential_form_blocked = False
        self._changed("Potential-response source configured; review candidates next.")

    def load_potential_response_records(self) -> tuple[SpectralRecord, ...]:
        """Load all task-local raw records without candidate discovery."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self._state.potential_source:
            raise ValueError("Configure a potential-response source before loading records.")
        self._check_cancel()
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
            from .potential_response_inputs import (
                load_potential_response_records as load_records,
            )

            records = load_records(
                self._state.potential_source,
                dict(self._state.potential_metadata),
                cancel_check=self._check_cancel,
            )
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except (OSError, InputAdmissionError, ValueError):
            self._invalidate_potential_evidence()
            raise
        self._state.potential_intake_records = tuple(records)
        self._state.potential_experiment_id = None
        self._state.potential_records = ()
        self._state.potential_review = None
        self._state.potential_result = None
        self._state.potential_last_export = None
        self._state.potential_warnings = ()
        self._state.potential_approval_identity = None
        self._changed(f"Loaded {len(records)} potential-response native spectra; select an experiment.")
        return self._state.potential_intake_records

    def select_potential_response_experiment(
        self, experiment_id: str,
    ) -> tuple[SpectralRecord, ...]:
        """Select one navigational experiment from retained task-local intake."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self._state.potential_intake_records:
            raise ValueError("Load potential-response records before selecting an experiment.")
        available = self.potential_experiments
        selected_id = experiment_id
        if not selected_id and len(available) == 1:
            selected_id = available[0]
        if selected_id not in available:
            raise ValueError("Select one available potential-response experiment explicitly.")
        selected = tuple(
            record for record in self._state.potential_intake_records
            if summary_cohort_id(record) == selected_id
        )
        self._state.potential_experiment_id = selected_id
        self._state.potential_records = selected
        self._state.potential_review = None
        self._state.potential_result = None
        self._state.potential_last_export = None
        self._state.potential_warnings = ()
        self._state.potential_approval_identity = None
        self._changed(f"Selected {len(selected)} potential-response spectra.")
        return selected

    def review_potential_response(
        self,
        *,
        window_cm1: Sequence[float] | None = None,
    ) -> Mapping[str, Any]:
        """Admit raw records and discover candidates, but do not fit models."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self._state.potential_source:
            raise ValueError("Configure a potential-response source before review.")
        if not self._state.potential_intake_records:
            self.load_potential_response_records()
        if self._state.potential_experiment_id is None:
            self.select_potential_response_experiment("")
        records = self._state.potential_records
        settings = self._state.potential_settings
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except ValueError:
            self._invalidate_potential_evidence()
            raise
        selected_window = (
            tuple(float(value) for value in settings.window_cm1)
            if settings is not None
            else tuple(float(value) for value in (window_cm1 or self._state.potential_window_cm1))
        )
        review = review_potential_response_records(
            records, window_cm1=selected_window, cancel_check=self._check_cancel,
        )
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except ValueError:
            self._invalidate_potential_evidence()
            raise
        review = attach_potential_response_ancillary_bindings(
            review, self._state.potential_ancillary_bindings,
        )
        source_review = review.get("source_review", {})
        source_exclusions = (
            source_review.get("exclusions", ())
            if isinstance(source_review, Mapping) else ()
        )
        warnings = tuple(
            f"{item.get('record_id', '<source>')}: {item.get('reason', 'excluded')}"
            for item in source_exclusions
            if isinstance(item, Mapping)
        )
        self._state.potential_records = tuple(records)
        self._state.potential_review = deepcopy(dict(review))
        self._state.potential_warnings = warnings
        self._state.potential_result = None
        self._state.potential_last_export = None
        self._state.potential_approval_identity = None
        self._changed(
            f"Potential-response review complete; {len(records)} native spectra and "
            f"{len(review.get('candidate_set', {}).get('candidates', ())) if isinstance(review.get('candidate_set'), Mapping) else 0} candidates reviewed."
        )
        return self._state.potential_review

    def apply_reviewed_potential_response_settings(
        self,
        settings: PotentialResponseSettings | Mapping[str, Any],
    ) -> PotentialResponseSettings:
        """Validate and bind guided settings to the current candidate review."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self._state.potential_records or self._state.potential_review is None:
            raise ValueError("Review potential-response candidates before applying settings.")
        if isinstance(settings, PotentialResponseSettings):
            candidate = settings
        elif isinstance(settings, Mapping):
            candidate = PotentialResponseSettings.from_dict(settings)
        else:
            raise TypeError("Reviewed settings must be PotentialResponseSettings or a mapping.")
        review_hash = self._state.potential_review.get("input_sha256")
        if not isinstance(review_hash, str) or len(review_hash) != 64:
            raise ValueError("Potential-response review is missing a valid input hash.")
        if candidate.review_input_sha256 is None:
            payload = candidate.to_dict()
            payload["review_input_sha256"] = review_hash
            candidate = PotentialResponseSettings.from_dict(payload)
        elif candidate.review_input_sha256 != review_hash:
            raise ValueError("Settings review_input_sha256 does not match the current source review.")
        validate_potential_response_settings(candidate, self._state.potential_review)
        current = self._state.potential_settings
        if current is not None and current.to_dict() == candidate.to_dict():
            return current
        self._state.potential_settings = candidate
        self._state.potential_result = None
        self._state.potential_last_export = None
        self._state.potential_approval_identity = None
        self._changed("Reviewed potential-response settings applied; approval is required.")
        return candidate

    def approve_potential_response(self) -> None:
        """Approve the current source, review, settings, metadata, and file identities."""
        self._guard()
        self._mark_worker_task("potential_response")
        identity = self._potential_approval_identity()
        if identity is None or self._state.potential_review is None or self._state.potential_settings is None:
            raise ValueError("Apply reviewed potential-response settings before approval.")
        validate_potential_response_settings(
            self._state.potential_settings, self._state.potential_review
        )
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
            verify_potential_response_source_current(
                self._state.potential_review, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except (OSError, ValueError):
            self._invalidate_potential_evidence()
            raise
        self._state.potential_approval_identity = identity
        self._changed("Current potential-response inputs approved.")

    def run_approved_potential_response(self) -> PotentialResponseResult:
        """Run through the existing direct API only while current approval holds."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self.potential_approved:
            raise ValueError("Approve the current potential-response inputs before running.")
        return self.run_potential_response()

    def run_potential_response(self) -> PotentialResponseResult:
        """Fit reviewed native records only after explicit bands and hash confirmation."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self._state.potential_records or self._state.potential_review is None:
            raise ValueError("Review potential-response candidates before running.")
        settings = self._state.potential_settings
        if settings is None:
            raise ValueError("Configure explicit potential-response settings before running.")
        review_hash = self._state.potential_review.get("input_sha256")
        if not isinstance(review_hash, str) or len(review_hash) != 64:
            raise ValueError("Potential-response review is missing a valid input hash.")
        settings_hash = getattr(settings, "review_input_sha256", None)
        if settings_hash not in (None, review_hash):
            raise ValueError("Settings review_input_sha256 does not match the current source review.")
        if settings_hash is None:
            # Bind an unbound settings file to this explicit review without
            # replacing its ancillary byte binding; the canonical settings
            # hash remains separate from that byte identity.
            settings_payload = settings.to_dict()
            settings_payload["review_input_sha256"] = review_hash
            settings = PotentialResponseSettings.from_dict(settings_payload)
            self._state.potential_settings = settings
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except ValueError:
            self._invalidate_potential_evidence()
            raise
        self._check_cancel()
        try:
            result = run_reviewed_potential_response(
                self._state.potential_records, settings, self._state.potential_review,
                cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except ValueError as error:
            if "stale" in str(error).casefold() or "changed" in str(error).casefold():
                self._invalidate_potential_evidence()
            raise
        self._check_cancel()
        self._state.potential_result = result
        self._state.potential_last_export = None
        status = result.to_payload().get("status", "complete")
        self._changed(f"Potential-response run {status}; observed profile remains uncalibrated.")
        return result

    def validate_potential_response(
        self,
        *,
        n_replicates: int = 0,
        block_size: int = 8,
        seed: int | None = None,
        shared_across_voltages: bool = False,
        model_id: str | None = None,
    ) -> PotentialResponseResult:
        """Optionally bootstrap the stored result after an explicit button call."""
        self._guard()
        self._mark_worker_task("potential_response")
        result = self._state.potential_result
        settings = self._state.potential_settings
        if result is None or settings is None:
            raise ValueError("Run potential-response analysis before validation.")
        self._check_cancel()
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except ValueError:
            self._invalidate_potential_evidence()
            raise
        try:
            validated = validate_potential_response_result(
                result, settings, n_replicates=n_replicates, block_size=block_size,
                seed=seed, shared_across_voltages=shared_across_voltages,
                model_id=model_id, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except Exception as error:
            if "stale" in str(error).casefold() or "changed" in str(error).casefold():
                self._invalidate_potential_evidence()
            else:
                self._state.potential_result = None
                self._state.potential_last_export = None
            raise
        self._check_cancel()
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except ValueError:
            self._invalidate_potential_evidence()
            raise
        self._state.potential_result = validated
        self._state.potential_last_export = None
        self._changed(
            "Potential-response validation "
            + ("completed." if n_replicates else "not requested (0 replicates).")
        )
        return validated

    def export_potential_response(self, destination: str) -> Path:
        """Export the stored potential result without re-admitting or refitting."""
        self._guard()
        self._mark_worker_task("potential_response")
        if self._state.potential_result is None:
            raise ValueError("Run potential-response analysis before exporting a report.")
        if not isinstance(destination, str) or not destination.strip():
            raise ValueError("Provide a new potential-response output directory.")
        self._check_cancel()
        try:
            verify_potential_response_ancillary_bindings(
                self._state.potential_ancillary_bindings, cancel_check=self._check_cancel,
            )
        except CancelledError:
            raise
        except ValueError:
            self._invalidate_potential_evidence()
            raise
        if self._state.potential_review is not None:
            try:
                verify_potential_response_source_current(
                    self._state.potential_review, cancel_check=self._check_cancel,
                )
            except CancelledError:
                raise
            except (OSError, ValueError):
                # A changed source invalidates the displayed result as well as
                # blocking export; never leave a stale result attached.
                self._invalidate_potential_evidence()
                raise
        from .potential_response_reporting import save_potential_response_report

        output = save_potential_response_report(
            self._state.potential_result, destination, cancel_check=self._check_cancel,
        )
        output_path = Path(output)
        self._state.potential_last_export = output_path
        self._changed(f"Potential-response report saved: {self._state.potential_last_export}")
        # The writer's successful return is the atomic publication commit
        # point.  Keep this marker separate from the fit snapshot so a late
        # cancellation can retain only the committed report path.
        if hasattr(self._local, "state"):
            self._local.potential_export_commit = _PotentialExportCommit(output_path)
        return output_path

    def _cpa_run_spec(self, preset: P0CPAPreset) -> NIRRunSpec:
        config = self._state.config
        if config is None or not self.records:
            raise ValueError("Load and select a native cohort before freezing a CPA batch.")
        spec = build_run_spec("nir", NIRRunInputs(
            source_paths=tuple(record.filepath for record in self.records),
            profile_id=config.acquisition_profile.profile_id,
            acquisition_profile=config.acquisition_profile,
            profile_source_kind=config.profile_source_kind,
            profile_base_id=config.profile_base_id,
            speed_profile="accurate",
            fit_maxfev=preset.cc_settings.max_nfev,
            fit_attempts=preset.cc_settings.starts,
            refinement_iterations=preset.cc_settings.max_optimization_rounds,
            random_seed=preset.cc_settings.random_seed,
            normalization="none",
            io_workers=config.io_workers,
            plot_scope="none",
            despike_enabled=False,
            despike_threshold=config.despike_threshold,
            despike_max_passes=config.despike_max_passes,
            despike_max_width_cm1=config.despike_max_width_cm1,
            endpoint_leveling_enabled=False,
            endpoint_leveling_fraction=config.endpoint_leveling_fraction,
        ))
        assert isinstance(spec, NIRRunSpec)
        return spec

    def _resolved_cn_plan(self, preset: P0CPAPreset):
        draft = self.draft
        if draft is None or draft.candidates is None:
            raise ValueError(
                "CN requires the existing staged candidate review and an explicit model decision."
            )
        search_range = tuple(
            draft.acquisition_profile.region_search.search_range_cm1
        )
        selected = tuple(draft.selected_regions)
        decided = {decision.region_id for decision in draft.partial_decisions}
        if (
            search_range != tuple(preset.cn_search_range_cm1)
            or len(selected) != 1
            or selected[0].region_id not in decided
        ):
            raise ValueError(
                "CN 2190–2260 must be reviewed through the existing staged path "
                "and have an explicit eligible model decision before batch freeze."
            )
        try:
            return resolve_analysis_plan(draft)
        except ValueError as exc:
            raise ValueError(
                "CN requires a resolved existing staged review and decision."
            ) from exc

    def freeze_cpa_batch(
        self,
        *,
        selected_bands: Sequence[str],
        permit_unconfirmed_analysis: bool,
        approvals: Mapping[str, bool],
        preset: P0CPAPreset | None = None,
        revision: str = P0_BATCH_REVISION,
    ) -> FrozenBatchPlan:
        """Freeze current intake, run-spec, metadata gate and explicit approvals."""
        self._guard()
        self._mark_worker_task("staged")
        if not self.records or self.native_cohort_id is None:
            raise ValueError("Load and explicitly select one native cohort before batch freeze.")
        if not isinstance(permit_unconfirmed_analysis, bool):
            raise TypeError("permit_unconfirmed_analysis must be boolean.")
        required = {"source", "candidate_model", "review", "roles"}
        if set(approvals) != required or any(
            not isinstance(value, bool) for value in approvals.values()
        ):
            raise ValueError(
                "Batch approvals must explicitly provide source, candidate_model, review and roles."
            )
        selected = tuple(
            band for band in ("CC", "CN")
            if band in {str(item).upper() for item in selected_bands}
        )
        if not selected:
            raise ValueError("Select CC and/or CN before batch freeze.")
        selected_preset = preset or P0CPAPreset()
        if not isinstance(selected_preset, P0CPAPreset):
            raise TypeError("preset must be P0CPAPreset.")

        resolved_cn = None
        cn_not_run_reason = None
        if "CN" in selected:
            try:
                resolved_cn = self._resolved_cn_plan(selected_preset)
            except ValueError as exc:
                if "CC" not in selected:
                    raise
                cn_not_run_reason = str(exc)
        run_spec = self._cpa_run_spec(selected_preset)
        gate = filter_batch_for_computation(
            self.records,
            permit_unconfirmed_analysis=permit_unconfirmed_analysis,
        )
        eligible = {entry.record.filepath: entry for entry in gate.eligible}
        blocked = {record.filepath: reason for record, reason in gate.not_run}
        sources = []
        for record in self.records:
            unconfirmed = tuple(record.metadata.get("unconfirmed_fields") or ())
            gate_entry = eligible.get(record.filepath)
            sources.append(BatchPlanSource(
                source_path=record.filepath,
                permitted_unconfirmed=(
                    gate_entry.permitted_unconfirmed if gate_entry is not None else False
                ),
                unconfirmed_fields=unconfirmed,
                metadata=record.metadata,
                not_run_reason=blocked.get(record.filepath),
            ))
        admission = self.native_admission
        if admission is not None:
            admission.require_complete(
                acknowledged=self.native_exclusions_acknowledged
            )
        exclusions = tuple(
            BatchExclusion(source_path=item.filepath, reason=item.reason or "excluded")
            for item in (admission.skipped if admission is not None else ())
        )
        settings = {
            "preset": {
                "display_range_cm1": list(selected_preset.display_range_cm1),
                **selected_preset.quantitative_settings(),
            },
            "input_policy": "native_raw_counts_no_resampling_no_rescaling",
            "metadata_policy": "preserve_unconfirmed_metadata",
            "source_cohort_id": self.native_cohort_id,
            "draft_content_sha256": self.draft.content_sha256 if self.draft else None,
        }
        if admission is not None and admission.skipped:
            settings["source_admission"] = {
                "discovered_count": len(admission.discovered),
                "admitted_count": len(admission.loaded),
                "excluded_count": len(exclusions),
                "exclusions_acknowledged": self.native_exclusions_acknowledged,
            }
        plan = freeze_batch_plan(
            sources=tuple(sources),
            settings_sha256=selected_preset.quantitative_fingerprint(),
            seed=selected_preset.cc_settings.random_seed,
            revision=revision,
            approvals=approvals,
            unconfirmed_analysis_permitted=permit_unconfirmed_analysis,
            bands=selected,
            settings=settings,
            run_spec=asdict(run_spec),
            staged_plan_sha256=(resolved_cn.content_sha256 if resolved_cn is not None else None),
            exclusions=exclusions,
            band_not_run_reasons=(
                {"CN": cn_not_run_reason}
                if cn_not_run_reason is not None else None
            ),
        )
        self._state.cpa_batch = CPABatchContext(
            preset=selected_preset,
            selected_bands=selected,
            run_spec=run_spec,
            plan=plan,
            log=(f"batch plan frozen: {plan.plan_id}",),
        )
        self._changed(
            f"CPA batch frozen: {len(plan.records)} targets · {', '.join(selected)}."
        )
        return plan

    @staticmethod
    def _cc_payload(
        record: SpectralRecord,
        result: Any,
        plan: FrozenBatchPlan,
        target_id: str,
    ) -> BandResultPayload:
        from .cpa_band_reporting import cpa_band_result_payload

        selected = next(
            (fit for fit in result.fits if fit.key == result.preferred_model),
            result.fits[0],
        )
        scores = {
            fit.key: {
                "aicc": fit.aicc,
                "bic": fit.bic,
                "rmse_counts": fit.rmse_counts,
                "success": fit.success,
                "eligible": fit.eligible,
                "flags": list(fit.flags),
            }
            for fit in result.fits
        }
        unconfirmed = tuple(record.metadata.get("unconfirmed_fields") or ())
        flags = tuple(sorted({
            *(flag for fit in result.fits for flag in fit.flags),
            *(f"metadata_unconfirmed:{name}" for name in unconfirmed),
        }))
        return make_band_result_payload(
            x=record.wavenumbers,
            raw_y=record.intensities,
            fitted_y=selected.fitted_y,
            components=selected.components,
            residuals=selected.raw_y - selected.fitted_y,
            scores=scores,
            flags=flags,
            model_evidence=cpa_band_result_payload(result),
            review_state={
                "status": result.status,
                "preferred_model": result.preferred_model,
                "preferred_component_count": result.preferred_component_count,
                "notes": list(result.notes),
                "user_reviewed": False,
            },
            metadata=record.metadata,
            provenance={
                "engine": "sers_core.cpa_band.compare_cpa_band",
                "model_set": "CPA_BAND_MODELS",
                "target_id": target_id,
                "plan_id": plan.plan_id,
                "source_sha256": next(
                    item.source_sha256 for item in plan.records
                    if item.target_id == target_id
                ),
                "input_sha256": result.input_sha256,
                "settings_sha256": plan.settings_sha256,
            },
        )

    @staticmethod
    def _cn_payload(
        record: SpectralRecord,
        fit: Any,
        plan: FrozenBatchPlan,
        target_id: str,
    ) -> BandResultPayload:
        from .models import asymmetric_pseudo_voigt, pseudo_voigt
        from .reporting import staged_fit_payload

        x_roi = np.asarray(fit.x_roi if fit.x_roi is not None else (), dtype=float)
        fitted = np.asarray(fit.fitted_y if fit.fitted_y is not None else (), dtype=float)
        observed = np.asarray(fit.y_roi if fit.y_roi is not None else (), dtype=float)
        component_curves = []
        for component in fit.components:
            if fit.model_family == "asymmetric_pseudo_voigt":
                curve = asymmetric_pseudo_voigt(
                    x_roi,
                    component.height,
                    component.center_cm1,
                    component.sigma_cm1,
                    component.eta,
                    component.asymmetry or 0.0,
                )
            else:
                curve = pseudo_voigt(
                    x_roi,
                    component.height,
                    component.center_cm1,
                    component.sigma_cm1,
                    component.eta,
                )
            component_curves.append(curve)
        model_key = f"{fit.model_family}/{len(fit.components)}"
        unconfirmed = tuple(record.metadata.get("unconfirmed_fields") or ())
        return make_band_result_payload(
            x=record.wavenumbers,
            raw_y=record.intensities,
            fitted_y=fitted,
            components=component_curves,
            residuals=(observed - fitted if observed.shape == fitted.shape else ()),
            scores={
                model_key: {
                    "aicc": fit.aicc,
                    "bic": fit.bic,
                    "rmse": fit.rmse,
                    "success": fit.success,
                    "eligible": bool(fit.success and fit.error is None),
                }
            },
            flags=tuple(sorted({
                *(f"metadata_unconfirmed:{name}" for name in unconfirmed),
                *((fit.error,) if fit.error else ()),
            })),
            model_evidence=staged_fit_payload(fit),
            review_state={
                "status": "approved_staged_fit" if fit.success else "failed",
                "staged_plan_sha256": plan.staged_plan_sha256,
                "user_reviewed": False,
            },
            metadata=record.metadata,
            provenance={
                "engine": "sers_core.pipeline.run_analysis_on_records",
                "execution": "resolved_staged_analysis_plan",
                "target_id": target_id,
                "plan_id": plan.plan_id,
                "settings_sha256": plan.settings_sha256,
            },
        )

    def run_cpa_batch(self) -> FrozenBatchPlan:
        """Execute frozen work through existing CC and staged CN engines."""
        self._guard()
        self._mark_worker_task("staged")
        context = self.cpa_batch
        plan = context.plan
        if plan is None or context.run_spec is None:
            raise ValueError("Freeze the current CPA batch before running.")
        if plan.settings_sha256 != context.preset.quantitative_fingerprint():
            self._invalidate_cpa_batch()
            raise ValueError("CPA batch settings became stale; freeze a new plan.")
        try:
            plan.verify_sources_current()
        except ValueError:
            self._invalidate_cpa_batch()
            raise
        current_cn = None
        if "CN" in plan.selected_bands and plan.staged_plan_sha256 is not None:
            current_cn = self._resolved_cn_plan(context.preset)
            if current_cn.content_sha256 != plan.staged_plan_sha256:
                self._invalidate_cpa_batch()
                raise ValueError("CN staged review changed after batch freeze; freeze a new plan.")

        runnable = tuple(
            record for record in plan.records
            if not (record.reason or "").startswith("unconfirmed_metadata_gate:")
        )
        if not runnable:
            reason = plan.records[0].reason or "No batch targets are runnable."
            raise ValueError(reason)

        # Preflight every consequential gate before the first numerical call.
        executable_bands = tuple(
            band for band in plan.selected_bands
            if band != "CN" or plan.staged_plan_sha256 is not None
        )
        probe = plan
        for record in runnable:
            for band in executable_bands:
                probe = probe.mark_running(record.target_id, band)

        by_path = {record.filepath: record for record in self.records}
        published: dict[tuple[str, str], BandResultPayload | None] = {
            (record.target_id, band.band): None
            for record in plan.records
            for band in record.bands
        }
        log = list(context.log)
        cc_completed: list[tuple[RecordLedgerEntry, SpectralRecord, Any]] = []

        if "CC" in plan.selected_bands:
            from .cpa_band import _assign_component_identities, compare_cpa_band

            for ledger_record in runnable:
                self._check_cancel()
                plan = plan.mark_running(ledger_record.target_id, "CC")
                source = by_path.get(ledger_record.source_path)
                if source is None:
                    reason = "selected source is no longer present in the session cohort"
                    plan = plan.mark_failed(ledger_record.target_id, "CC", reason)
                    log.append(f"CC {ledger_record.target_id}: failed: {reason}")
                    continue
                try:
                    result = compare_cpa_band(
                        source,
                        context.preset.cc_settings,
                        cancel_check=self._check_cancel,
                    )
                except CancelledError:
                    raise
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    plan = plan.mark_failed(ledger_record.target_id, "CC", reason)
                    log.append(f"CC {ledger_record.target_id}: failed: {reason}")
                    continue
                cc_completed.append((ledger_record, source, result))

            try:
                _assign_component_identities(
                    [item[2] for item in cc_completed],
                    source_records=[item[1] for item in cc_completed],
                    cancel_check=self._check_cancel,
                )
            except CancelledError:
                raise
            except Exception as exc:
                log.append(f"CC identity tracking unavailable: {type(exc).__name__}: {exc}")

            for ledger_record, source, result in cc_completed:
                self._check_cancel()
                payload = self._cc_payload(source, result, plan, ledger_record.target_id)
                published[(ledger_record.target_id, "CC")] = payload
                globally_eligible = bool(
                    result.preferred_model is not None
                    or result.preferred_component_count is not None
                )
                if result.status == "failed":
                    plan = plan.mark_failed(
                        ledger_record.target_id,
                        "CC",
                        "; ".join(result.notes) or "No CPA model converged.",
                    )
                elif globally_eligible:
                    plan = plan.mark_completed_eligible(ledger_record.target_id, "CC")
                else:
                    plan = plan.mark_completed_review_required(
                        ledger_record.target_id,
                        "CC",
                        f"cpa_model_review_required:{result.status}",
                    )
                plan = plan.with_record_outcome(
                    ledger_record.target_id,
                    global_eligible=globally_eligible,
                    exportable=globally_eligible,
                )
                log.append(f"CC {ledger_record.target_id}: {result.status}")

        cn_result = None
        if "CN" in executable_bands:
            assert current_cn is not None
            for ledger_record in runnable:
                plan = plan.mark_running(ledger_record.target_id, "CN")
            try:
                cn_result = self._run_pipeline(current_cn)
            except CancelledError:
                raise
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                for ledger_record in runnable:
                    plan = plan.mark_failed(ledger_record.target_id, "CN", reason)
                    log.append(f"CN {ledger_record.target_id}: failed: {reason}")
            else:
                if len(cn_result.region_results) != 1:
                    raise ValueError("Resolved CN staged execution must publish exactly one region.")
                fits = {
                    fit.filepath: fit
                    for fit in cn_result.region_results[0].fits
                }
                for ledger_record in runnable:
                    self._check_cancel()
                    source = by_path[ledger_record.source_path]
                    fit = fits.get(ledger_record.source_path)
                    if fit is None:
                        reason = "resolved staged CN result omitted this source"
                        plan = plan.mark_failed(ledger_record.target_id, "CN", reason)
                        log.append(f"CN {ledger_record.target_id}: failed: {reason}")
                        continue
                    payload = self._cn_payload(
                        source, fit, plan, ledger_record.target_id
                    )
                    published[(ledger_record.target_id, "CN")] = payload
                    if fit.success and fit.error is None:
                        plan = plan.mark_completed_eligible(ledger_record.target_id, "CN")
                        current = plan._find_record(ledger_record.target_id).global_eligible
                        plan = plan.with_record_outcome(
                            ledger_record.target_id,
                            global_eligible=bool(current is True or fit.success),
                            exportable=True,
                        )
                        log.append(f"CN {ledger_record.target_id}: completed")
                    else:
                        reason = fit.error or "staged CN fit failed"
                        plan = plan.mark_failed(ledger_record.target_id, "CN", reason)
                        log.append(f"CN {ledger_record.target_id}: failed: {reason}")
                self._state.result = cn_result
                self.controller.resolved_plan = current_cn
                self.controller.result = cn_result

        ordered_results = tuple(
            (record.target_id, band.band, published[(record.target_id, band.band)])
            for record in plan.records
            for band in record.bands
        )
        if cc_completed:
            from .cpa_band_reporting import render_cpa_band_report

            html = render_cpa_band_report([item[2] for item in cc_completed])
        else:
            html = "<html><body><h1>Frozen staged CN batch</h1></body></html>"
        if "CN" in plan.selected_bands:
            from .reporting import render_frozen_cn_report

            appendix = render_frozen_cn_report(cn_result, plan)
            html = html.replace("</body>", appendix + "</body>")
        log.append("batch complete")
        self._state.cpa_batch = replace(
            context,
            plan=plan,
            band_results=ordered_results,
            log=tuple(log),
            html=html,
            last_export=None,
        )
        self._changed(
            f"CPA batch complete: {len(plan.independent_results_view())} independent targets published."
        )
        return plan

    def export_cpa_batch(self, destination: str) -> Path:
        """Write stored complete work units; never re-fit or re-render at export."""
        self._guard()
        self._mark_worker_task("staged")
        context = self.cpa_batch
        if context.plan is None or not context.band_results or not context.html:
            raise ValueError("Run the frozen CPA batch before export.")
        if not isinstance(destination, str) or not destination.strip():
            raise ValueError("Provide a new frozen-export destination.")
        try:
            context.plan.verify_sources_current()
        except ValueError:
            self._invalidate_cpa_batch()
            raise
        frozen = assemble_frozen_export(
            context.plan,
            context.band_results,
            context.log,
            context.html,
        )
        output = write_frozen_export(frozen, Path(destination))
        self._state.cpa_batch = replace(
            context,
            plan=frozen.plan,
            last_export=output,
        )
        self._changed(f"Frozen CPA batch export saved: {output}")
        return output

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
        # This key reaches analysis_plan_content_sha256, so its spelling is part
        # of the plan digest.  It was renamed once, on 2026-09-18, to drop a
        # retired surface's name; archived plans keep the old spelling and still
        # load, because the loader carries their stored digest rather than
        # recomputing it.  Do not rename it again without the same deliberation.
        provenance["candidate_window"] = {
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

    def load_native_records(self) -> AdmissionResult:
        """Load a complete native admission ledger without candidate discovery."""
        controller = self._require_controller()
        self._check_cancel()
        if Path(self._state.source).is_file():
            record = load_spectral_record(self._state.source)
            self._check_cancel()
            entry = AdmissionEntry(self._state.source, record=record)
            admission = AdmissionResult((self._state.source,), (entry,), ())
        else:
            admission = load_spectral_data(
                self._state.source, cancel_check=self._check_cancel
            )
        controller.invalidate_for_source_change((self._state.source,))
        self._state.native_admission = admission
        self._state.native_exclusions_acknowledged = False
        self._state.native_cohort_id = None
        self._state.records = []
        self._state.full_candidates = None
        self._state.warnings = tuple(
            f"{item.filepath}: {item.reason}" for item in admission.skipped
        )
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed(f"Loaded admission ledger for {len(admission.discovered)} native files.")
        return admission

    def select_native_cohort(
        self,
        cohort_id: str,
        *,
        acknowledge_exclusions: bool = False,
    ) -> tuple[SpectralRecord, ...]:
        """Select one cohort, optionally acknowledging its current exclusion ledger."""
        controller = self._require_controller()
        if not isinstance(acknowledge_exclusions, bool):
            raise TypeError("acknowledge_exclusions must be boolean.")
        admission = self._state.native_admission
        if admission is None:
            raise ValueError("Load native records before selecting a cohort.")
        admission.require_complete(acknowledged=acknowledge_exclusions)
        available = self.native_cohorts
        selected_id = cohort_id
        if not selected_id and len(available) == 1:
            selected_id = available[0]
        if selected_id not in available:
            raise ValueError("Select one available native cohort explicitly.")
        selected = tuple(
            record for record in admission.records
            if summary_cohort_id(record) == selected_id
        )
        controller.invalidate_for_source_change((self._state.source,))
        self._state.native_exclusions_acknowledged = bool(
            admission.skipped and acknowledge_exclusions
        )
        self._state.native_cohort_id = selected_id
        self._state.records = list(selected)
        self._state.full_candidates = None
        self._state.warnings = partial_parse_warnings(selected)
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed(f"Selected {len(selected)} native spectra from one cohort.")
        return selected

    def discover(self):
        controller = self._require_controller()
        self._check_cancel()
        if self._state.native_admission is None:
            self.load_native_records()
        admission = self._state.native_admission
        if admission is None:
            raise RuntimeError("Native admission was not retained.")
        if self._state.native_cohort_id is None:
            self.select_native_cohort("")
        admission.require_complete(
            acknowledged=self.native_exclusions_acknowledged
        )
        warnings = partial_parse_warnings(self._state.records)
        controller.preview((self._state.source,))
        self._invalidate_cpa_batch()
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

    def _invalidate_cpa_batch(self) -> None:
        self._state.cpa_batch = CPABatchContext()
        if hasattr(self._local, "state"):
            self._local.cpa_batch_invalidated = True

    def select_candidates(self, ids: tuple[str, ...], merge: bool = False):
        controller = self._require_controller()
        controller.select_regions(candidate_ids=() if merge else tuple(ids),
                                  merged_candidate_groups=(tuple(ids),) if merge else ())
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Regions selected; assess the eligible models next.")
        return self.draft

    def select_manual_region(self, low: float, high: float):
        self._require_controller().select_regions(manual_bounds=((low, high),))
        self._invalidate_result()
        self._invalidate_cpa_batch()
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
        self._invalidate_cpa_batch()
        self._changed(f"Padded region {region.bounds_cm1}; assess models next.")
        return self.draft

    def assess(self):
        controller = self._require_controller()
        controller.assess((self._state.source,))
        self._invalidate_cpa_batch()
        self._state.result = controller.result
        self._changed("Assessment complete; confirm an eligible model for each region.")
        return self.draft

    def decide(self, region_id: str, choice: ModelChoice):
        self._require_controller().decide(
            region_id, choice,
            # Recorded on FinalRegionDecision and hashed with the plan, so this
            # wording is provenance rather than prose.  Same caveat as the key
            # above: renamed once to drop a retired surface's name.
            override_reason=(f"Analyst explicitly selected {choice.family}, "
                             f"{choice.component_count} component(s), from the eligible model checklist."),
        )
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Model decision saved.")
        return self.draft

    def accept_recommendations(self):
        self._require_controller().accept_recommendations()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Recommended model decisions saved.")
        return self.draft

    def refit_region(self, region_id: str):
        controller = self._require_controller()
        controller.iterative_refit_region(region_id)
        self._invalidate_result()
        self._invalidate_cpa_batch()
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
        self._invalidate_cpa_batch()
        return self.assess()

    def run_final(self):
        controller = self._require_controller()
        plan = controller.promote()
        self._invalidate_cpa_batch()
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
        snapshot = replace(
            self._published,
            controller=copy(self.controller),
            records=list(self.records),
            potential_metadata=deepcopy(self._published.potential_metadata),
            potential_ancillary_bindings=tuple(self._published.potential_ancillary_bindings),
            potential_records=tuple(self._published.potential_records),
            potential_review=(
                None if self._published.potential_review is None
                else deepcopy(self._published.potential_review)
            ),
        )
        cancellation = self._cancel = Event()
        self.busy, self.error, self.status = True, None, label
        self.revision += 1

        def run() -> None:
            self._local.state, self._local.cancel = snapshot, cancellation
            self._local.generation, self._local.message = generation, f"{label} complete."
            self._local.task = None
            self._local.potential_evidence_invalidated = False
            self._local.cpa_batch_invalidated = False
            self._local.potential_export_commit = None
            try:
                operation()
                commit = self._local.potential_export_commit
                if commit is None:
                    self._check_cancel()
                outcome = (self._local.state, self._local.message, None, commit)
            except CancelledError:
                commit = self._local.potential_export_commit
                if commit is None:
                    outcome = (None, "Operation cancelled; previous valid state retained.", None, None)
                else:
                    outcome = (self._local.state, self._local.message, None, commit)
            except Exception as error:
                outcome = (
                    self._local.state,
                    f"{label} failed.",
                    f"{type(error).__name__}: {error}",
                    None,
                )
            task = self._local.task or "staged"
            invalidated = bool(self._local.potential_evidence_invalidated)
            cpa_invalidated = bool(self._local.cpa_batch_invalidated)
            self._events.put((
                generation,
                "complete",
                (*outcome, task, invalidated, cpa_invalidated),
            ))

        self._worker = Thread(target=run, daemon=True, name="sers-session-workflow")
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
            stale = generation != self._generation or self._closed
            if kind == "complete":
                # A late completion must not mark a newer operation idle.  A
                # reset/close still needs to retire its finished old worker.
                active_worker = self._worker
                if (not stale) or active_worker is None or not active_worker.is_alive():
                    self.busy = False
                    self._worker = None
                    changed = True
            if stale:
                continue
            if kind == "progress":
                if not self._cancel.is_set():
                    self.status = payload
                    changed = True
            else:
                state, message, error, commit, task, invalidated, cpa_invalidated = payload
                if self._cancel.is_set() and commit is None:
                    self.status = "Operation cancelled; previous valid state retained."
                elif commit is not None:
                    # Do not reattach the worker's fit snapshot just to retain
                    # an export committed after that snapshot was taken.
                    self._published = replace(
                        self._published, potential_last_export=commit.report_path
                    )
                    self.status, self.error = message, error
                else:
                    attach_error: OSError | ValueError | None = None
                    if state is not None:
                        try:
                            if state.potential_review is not None:
                                verify_potential_response_source_current(
                                    state.potential_review
                                )
                            verify_potential_response_ancillary_bindings(
                                state.potential_ancillary_bindings
                            )
                        except (OSError, ValueError) as caught_error:
                            attach_error = caught_error
                    if attach_error is not None:
                        if error is None and task == "staged" and state is not None:
                            # Publish the completed staged work while retiring
                            # stale optional evidence carried by its snapshot.
                            self._published = self._without_potential_evidence(state)
                        else:
                            # Potential work with stale inputs, and failed work
                            # of either task, must not replace published state.
                            self._published = self._without_potential_evidence(
                                self._published
                            )
                        message = "Potential-response result became stale before attachment."
                        error = f"{type(attach_error).__name__}: {attach_error}"
                    elif error is None and state is not None:
                        self._published = state
                    elif error is not None and invalidated:
                        # The potential task explicitly retired its evidence
                        # before failing; propagate only that retirement.
                        self._published = self._without_potential_evidence(
                            self._published
                        )
                    if error is not None and cpa_invalidated:
                        self._published = replace(
                            self._published, cpa_batch=CPABatchContext()
                        )
                    self.status, self.error = message, error
        if changed:
            self.revision += 1
        return changed

    def reset(self) -> None:
        self.cancel()
        self._generation += 1
        self._published = _WorkflowState()
        self._potential_form_blocked = False
        self.status, self.error = "Workflow reset. Configure a source to begin again.", None
        self.revision += 1

    def close(self) -> None:
        self.reset()
        self._closed = True
        self.status = "Workflow closed."
