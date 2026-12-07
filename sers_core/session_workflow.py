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
from hashlib import sha256
import math
import os
import stat
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread, current_thread, local
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

if TYPE_CHECKING:
    from .adaptive_peak_search import AdaptivePeakSearchConfig
    from .sif_to_asc import Options as SIFOptions

import numpy as np

from .candidate_discovery import common_record_domain, record_content_digests
from .discovery_background import DiscoveryBackground, prepare_discovery_background
from .batch_plan import BatchExclusion, BatchPlanSource, FrozenBatchPlan, freeze_batch_plan
from .config import (
    RECOMMENDED_ACQUISITION_PROFILE_ID,
    AnalysisConfig,
    RegionProposal,
    RegionSelectionConflict,
    assert_region_selection_allowed,
    build_analysis_plan_draft,
    candidate_region_bounds,
    group_candidates_for_regions,
    built_in_acquisition_profile,
    can_accept_recommended_decisions,
    derive_acquisition_profile,
    resolve_analysis_plan,
)
from .cpa_preset import P0CPAPreset
from .frozen_export import BandResultPayload, assemble_frozen_export, make_band_result_payload, write_frozen_export
from .staged_views import (
    StagedExplorerController,
    _analysis_config,
    validate_proposed_regions,
)
from .fitters import (
    COVARIANCE_CONDITIONINGS,
    DEFAULT_COVARIANCE_CONDITIONING,
    DEFAULT_NOISE_MODEL,
    DEFAULT_VOLTAGE_SOLVER,
    DEFAULT_WIDTH_PARAMETRIZATION,
    NOISE_MODELS,
    VOLTAGE_SOLVERS,
    WIDTH_PARAMETRIZATIONS,
)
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
from .region_alignment import RegionExpansion, expanded_region_draft
from .spot_summary import summary_cohort_id
from .types import AnalysisPlanDraft, AnalysisResult, BaselineSpec, CandidateSet, ModelChoice, SelectedRegion, SpectralRecord, canonical_sha256, freeze_json_mapping, native_record_content_sha256


P0_BATCH_REVISION = "sers-p0-session-batch/v1"
WORKFLOW_DEFAULT_VOLTAGE_SOLVER = "dense_exact"
WORKFLOW_DEFAULT_COVARIANCE_CONDITIONING = "column_scaled"
WORKFLOW_DEFAULT_NOISE_MODEL = DEFAULT_NOISE_MODEL
_WIRE_BASELINE_FIT_OPTIONS = MappingProxyType({
    "covariance_conditioning": DEFAULT_COVARIANCE_CONDITIONING,
    "width_parametrization": DEFAULT_WIDTH_PARAMETRIZATION,
    "voltage_solver": DEFAULT_VOLTAGE_SOLVER,
    "noise_model": DEFAULT_NOISE_MODEL,
})


def _default_workflow_fit_options() -> dict[str, str]:
    return {
        "covariance_conditioning": WORKFLOW_DEFAULT_COVARIANCE_CONDITIONING,
        "width_parametrization": DEFAULT_WIDTH_PARAMETRIZATION,
        "voltage_solver": WORKFLOW_DEFAULT_VOLTAGE_SOLVER,
        "noise_model": WORKFLOW_DEFAULT_NOISE_MODEL,
    }

if TYPE_CHECKING:
    from .batch_plan import RecordLedgerEntry
    from .potential_response_reporting import (
        CReference,
        CReferenceBundle,
        PotentialFigureSelection,
        PotentialFigureSpec,
        PreparedPotentialFigure,
        PreparedPotentialFigureData,
    )
    from .publication_export import FixedPageSpec
    from .reporting import AReference, AReferenceBundle
    from .reviewed_a_publication import (
        AFigureSelection,
        PreparedAFigure,
        PreparedAFigureData,
    )


def build_c_references(result: PotentialResponseResult) -> CReferenceBundle:
    """Lazily delegate immutable C reference construction to its owner."""
    from .potential_response_reporting import (
        build_c_references as _build_c_references,
    )

    return _build_c_references(result)


def prepare_potential_response_figure(*args: Any, **kwargs: Any) -> Any:
    """Lazily delegate reviewed figure preparation to its reporting owner."""
    from .potential_response_reporting import (
        prepare_potential_response_figure as _prepare_potential_response_figure,
    )

    return _prepare_potential_response_figure(*args, **kwargs)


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


@dataclass(frozen=True, slots=True)
class PotentialResultReviewReceipt:
    """A reviewer acknowledgement bound to one published C result snapshot."""

    result_sha256: str
    evidence_sha256: str
    pre_run_approval_identity: str
    reviewer: str | None = None
    reviewed_at: str | None = None

    def __post_init__(self) -> None:
        for name in ("result_sha256", "evidence_sha256", "pre_run_approval_identity"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
        for name in ("reviewer", "reviewed_at"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None.")
            if isinstance(value, str):
                object.__setattr__(self, name, value.strip())

    def to_dict(self) -> dict[str, str | None]:
        return {
            "result_sha256": self.result_sha256,
            "evidence_sha256": self.evidence_sha256,
            "pre_run_approval_identity": self.pre_run_approval_identity,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
        }


@dataclass(frozen=True, slots=True)
class AResultReviewReceipt:
    """A reviewer acknowledgement bound to one published A result snapshot."""

    result_sha256: str
    evidence_sha256: str
    reviewer: str | None = None
    reviewed_at: str | None = None

    def __post_init__(self) -> None:
        for name in ("result_sha256", "evidence_sha256"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
        for name in ("reviewer", "reviewed_at"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty string or None.")
            if isinstance(value, str):
                object.__setattr__(self, name, value.strip())

    def to_dict(self) -> dict[str, str | None]:
        return {
            "result_sha256": self.result_sha256,
            "evidence_sha256": self.evidence_sha256,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
        }


@dataclass(frozen=True, slots=True)
class ReviewedFigureApprovalReceipt:
    """Immutable final approval for exact prepared bytes and one destination."""

    schema_version: Literal["sers-reviewed-figure-approval/v1"]
    domain: Literal["A", "C"]
    result_sha256: str
    evidence_sha256: str
    result_review_sha256: str
    prepared_sha256: str
    data_sha256: str
    destination: str
    reviewer: str | None = None
    reviewed_at: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != "sers-reviewed-figure-approval/v1":
            raise ValueError("Reviewed figure approval schema is unsupported.")
        if self.domain not in {"A", "C"}:
            raise ValueError("Reviewed figure approval domain is unsupported.")
        for name in (
            "result_sha256",
            "evidence_sha256",
            "result_review_sha256",
            "prepared_sha256",
            "data_sha256",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
        if not isinstance(self.destination, str) or not self.destination.strip():
            raise ValueError("Reviewed figure destination must be non-empty.")
        object.__setattr__(self, "destination", self.destination.strip())
        for name in ("reviewer", "reviewed_at"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty string or None.")
            if isinstance(value, str):
                object.__setattr__(self, name, value.strip())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "domain": self.domain,
            "result_sha256": self.result_sha256,
            "evidence_sha256": self.evidence_sha256,
            "result_review_sha256": self.result_review_sha256,
            "prepared_sha256": self.prepared_sha256,
            "data_sha256": self.data_sha256,
            "destination": self.destination,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
        }


@dataclass(frozen=True, slots=True)
class RegionPreview:
    """What a region proposal would select, computed without selecting it.

    ``retained`` are the regions the proposal would keep, ``proposed`` the
    regions it would add. ``conflict`` or ``error`` is the refusal the same
    selection would raise; both ``None`` means it would be accepted.
    """

    retained: tuple[SelectedRegion, ...]
    proposed: tuple[SelectedRegion, ...]
    conflict: RegionSelectionConflict | None = None
    error: str | None = None

    @property
    def allowed(self) -> bool:
        return self.conflict is None and self.error is None


@dataclass(frozen=True, slots=True)
class NativeRangeStatus:
    """Selected cohort's shared coverage and, in automatic mode, its range review."""

    code: Literal["awaiting_selection", "ready", "manual_outside_coverage", "no_common_coverage", "confirmation_required"]
    requested_low: float | None = None
    requested_high: float | None = None
    shared_low: float | None = None
    shared_high: float | None = None
    envelope: tuple[float, float] | None = None
    interval: tuple[float, float] | None = None
    narrowed: bool | None = None
    per_record_coverage: tuple[tuple[str, float, float], ...] = ()
    proposal_digest: str | None = None


class InclusionMismatchError(ValueError):
    """A and C do not admit exactly the same raw selected cohort."""

    reason_code = "inclusion_mismatch"


@dataclass(frozen=True, slots=True)
class JointRoleProposal:
    """Editable component-role proposal, not an approved C BandRole."""

    region_id: str
    component_index: int
    role: str
    candidate_id: str
    bounds_cm1: tuple[float, float]
    origin: str
    rationale: str = ""
    confirmed_by: str = ""
    center_mode: str = "linear"
    width_mode: str = "constant"


@dataclass(frozen=True, slots=True)
class JointRegionProposal:
    region_id: str
    region_label: str
    bounds_cm1: tuple[float, float]
    rows: tuple[JointRoleProposal, ...]


class _SourceScopeError(ValueError):
    """A captured source path, identity, type, canonical path or ancestry changed."""


@dataclass(frozen=True, slots=True)
class _SourceScopeEntry:
    path: Path
    kind: Literal["file", "directory", "other"]
    identity: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _PotentialSourceAdmission:
    """Immutable source scope captured when potential-response input is configured."""

    canonical_path: Path
    kind: Literal["file", "directory", "other"]
    directory_identity: tuple[int, int] | None = None
    source_identity: tuple[int, int] | None = None
    ancestry_identities: tuple[tuple[Path, tuple[int, int]], ...] | None = None
    scope_entries: tuple[_SourceScopeEntry, ...] | None = None


@dataclass(frozen=True, slots=True)
class _WorkerCompletion:
    """Typed completion payload sent from background workers to ``poll``."""

    state: Any
    message: str
    error: str | None
    commit: Any
    task: str
    invalidated: bool
    a_invalidated: bool
    cpa_invalidated: bool
    a_reference_failed: bool


@dataclass(frozen=True, slots=True)
class _ReviewedFigureAuthority:
    """Owner-held, epoch-bound authority deliberately excluded from workflow state."""

    owner: object
    domain: Literal["A", "C"]
    receipt: ReviewedFigureApprovalReceipt
    epoch: int


@dataclass
class _WorkflowState:
    source: str = ""
    controller: StagedExplorerController | None = None
    config: AnalysisConfig | None = None
    fit_options: dict[str, str] = field(default_factory=_default_workflow_fit_options)
    extra_search_prior: AnalysisPlanDraft | None = None
    extra_search_comparison: dict[str, object] | None = None
    adaptive_peak_search_results: dict[str, dict[str, object]] = field(default_factory=dict)
    random_refit_prior: AnalysisResult | None = None
    random_refit_receipt: dict[str, object] | None = None
    records: list[SpectralRecord] = field(default_factory=list)
    native_admission: AdmissionResult | None = None
    native_exclusions_acknowledged: bool = False
    native_cohort_id: str | None = None
    auto_range: bool = False
    native_range_status: NativeRangeStatus = field(default_factory=lambda: NativeRangeStatus("awaiting_selection"))
    full_candidates: CandidateSet | None = None
    background: DiscoveryBackground | None = None
    background_cohort_id: str | None = None
    background_config: AnalysisConfig | None = None
    joint_a_binding: str | None = None
    joint_role_proposals: tuple[JointRegionProposal, ...] = ()
    warnings: tuple[str, ...] = ()
    result: AnalysisResult | None = None
    publication_package: object | None = None
    last_export: Path | None = None
    a_source_admission: _PotentialSourceAdmission | None = None
    a_result_ref: AReference | None = None
    a_evidence_ref: AReference | None = None
    a_result_ref_result: AnalysisResult | None = None
    a_result_review: AResultReviewReceipt | None = None
    a_prepared_figure: PreparedAFigure | None = None
    a_prepared_data: PreparedAFigureData | None = None
    a_figure_review: ReviewedFigureApprovalReceipt | None = None
    a_reviewed_export: Path | None = None
    # Potential-response state is deliberately task-local.  It never shares
    # the staged draft/result/export fields above.
    potential_source: str = ""
    potential_source_admission: _PotentialSourceAdmission | None = None
    potential_metadata: dict[str, Any] = field(default_factory=dict)
    potential_ancillary_bindings: tuple[PotentialJSONFileBinding, ...] = ()
    potential_ancillary_admissions: tuple[_PotentialSourceAdmission, ...] = ()
    potential_window_cm1: tuple[float, float] = (1700.0, 2400.0)
    potential_intake_records: tuple[SpectralRecord, ...] = ()
    potential_experiment_id: str | None = None
    potential_records: tuple[SpectralRecord, ...] = ()
    potential_review: dict[str, Any] | None = None
    potential_settings: PotentialResponseSettings | None = None
    potential_result: PotentialResponseResult | None = None
    potential_result_ref: CReference | None = None
    potential_evidence_ref: CReference | None = None
    potential_result_ref_result: PotentialResponseResult | None = None
    potential_result_approval_identity: str | None = None
    potential_result_review: PotentialResultReviewReceipt | None = None
    potential_prepared_figure: PreparedPotentialFigure | None = None
    potential_prepared_data: PreparedPotentialFigureData | None = None
    potential_figure_review: ReviewedFigureApprovalReceipt | None = None
    potential_reviewed_export: Path | None = None
    potential_last_export: Path | None = None
    potential_warnings: tuple[str, ...] = ()
    potential_approval_identity: str | None = None
    cpa_batch: CPABatchContext = field(default_factory=CPABatchContext)


@dataclass(frozen=True)
class _PotentialExportCommit:
    """Evidence that an atomic potential-response report was published."""

    report_path: Path


@dataclass(frozen=True)
class _ReviewedExportCommit:
    """Evidence that an atomic reviewed package was published."""

    domain: Literal["A", "C"]
    manifest_path: Path


_WorkerTask = Literal["staged", "potential_response"]


class SessionWorkflow:
    """One analyst session; the surface calls ``poll`` on its own refresh tick.

    Staged NIR and direct potential-response state share only the worker
    lifecycle; their records, reviews, results, and exporters stay separate.
    """

    def __init__(self) -> None:
        self._owner_thread = current_thread()
        self._approval_owner = object()
        self._a_figure_authority_epoch = 0
        self._potential_figure_authority_epoch = 0
        self._a_figure_authority: _ReviewedFigureAuthority | None = None
        self._potential_figure_authority: _ReviewedFigureAuthority | None = None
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
    def fit_options(self) -> dict[str, str]:
        return dict(self._state.fit_options)

    @property
    def extra_search_prior(self) -> AnalysisPlanDraft | None:
        return self._state.extra_search_prior

    @property
    def extra_search_comparison(self) -> dict[str, object] | None:
        return deepcopy(self._state.extra_search_comparison)

    @property
    def adaptive_peak_search_results(self) -> dict[str, dict[str, object]]:
        """Detached exploratory evidence; never a final model decision."""
        return deepcopy(self._state.adaptive_peak_search_results)

    @property
    def random_refit_prior(self) -> AnalysisResult | None:
        return self._state.random_refit_prior

    @property
    def random_refit_receipt(self) -> Mapping[str, object] | None:
        receipt = self._state.random_refit_receipt
        return None if receipt is None else MappingProxyType(deepcopy(receipt))

    @property
    def random_refit_status(self) -> Mapping[str, object]:
        from .random_refit import RetryUnavailable, retry_targets

        config = self.config
        prior = self._state.random_refit_receipt
        status = {
            "eligible": False, "reason": "no_final_result", "target_count": 0,
            "seed": (
                None if config is None else int(prior["seed"] if prior is not None else config.random_seed) + 1
            ),
            "fit_attempts": None if config is None else config.fit_attempts,
        }
        if self.busy and not hasattr(self._local, "state"):
            status["reason"] = "busy"
        elif self.result is not None and self.result.plan is not None and config is not None:
            try:
                targets = retry_targets(self.result)
            except RetryUnavailable as error:
                status["reason"] = error.reason
            except (KeyError, TypeError, ValueError):
                status["reason"] = "input_integrity_error"
            else:
                try:
                    from .pipeline import _admission_ledger_snapshot

                    # Rendering eligibility reads published bindings only.
                    # The worker and attachment gate rehash the actual files.
                    ledger = self.result.input_admission
                    if self._state.a_source_admission is None or ledger is None:
                        raise ValueError("Source admission binding is unavailable.")
                    if ledger != _admission_ledger_snapshot(
                        self.native_admission, tuple(self.records),
                    ):
                        raise ValueError("Source admission selection changed.")
                    sources = tuple(self.result.source_records or self.result.raw_records)
                    bindings = {entry.record_id: entry.binding for entry in ledger.admitted}
                    if tuple(record.filepath for record in sources) != ledger.selected_record_ids or any(
                        record.admission_binding != bindings.get(record.filepath) for record in sources
                    ):
                        raise ValueError("Source admission bindings changed.")
                except (TypeError, ValueError):
                    status["reason"] = "source_binding_error"
                else:
                    status.update(eligible=True, reason="eligible", target_count=len(targets))
        return MappingProxyType(status)

    @property
    def records(self):
        return self._state.records

    @property
    def native_admission(self) -> AdmissionResult | None:
        return self._state.native_admission

    @property
    def background(self) -> DiscoveryBackground | None:
        return self._state.background

    @property
    def joint_role_proposals(self) -> tuple[JointRegionProposal, ...]:
        return self._state.joint_role_proposals

    @property
    def staged_result_rows(self):
        from .staged_result_projection import staged_result_rows

        return staged_result_rows(self.result) if self.result is not None and self.result.plan is not None else ()

    @property
    def staged_result_failures(self):
        from .staged_result_projection import failed_fit_rows

        return failed_fit_rows(self.result) if self.result is not None and self.result.plan is not None else ()

    @property
    def potential_summary_rows(self):
        from .staged_result_projection import potential_summary_rows

        return potential_summary_rows(self.result) if self.result is not None and self.result.plan is not None else ()

    @property
    def native_exclusions_acknowledged(self) -> bool:
        return self._state.native_exclusions_acknowledged

    @property
    def native_cohort_id(self) -> str | None:
        return self._state.native_cohort_id

    @property
    def native_range_status(self) -> NativeRangeStatus:
        return self._state.native_range_status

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
    def a_result_references(self) -> AReferenceBundle | None:
        result_ref = self._state.a_result_ref
        evidence_ref = self._state.a_evidence_ref
        if result_ref is None or evidence_ref is None:
            return None
        from .reporting import AReferenceBundle as _AReferenceBundle

        return _AReferenceBundle(result_ref, evidence_ref)

    @property
    def a_result_review(self) -> AResultReviewReceipt | None:
        return self._state.a_result_review

    @property
    def a_prepared_figure(self) -> PreparedAFigure | None:
        return self._state.a_prepared_figure

    @property
    def a_prepared_data(self) -> PreparedAFigureData | None:
        return self._state.a_prepared_data

    @property
    def a_figure_review(self) -> ReviewedFigureApprovalReceipt | None:
        return self._state.a_figure_review

    @property
    def a_reviewed_export(self) -> Path | None:
        return self._state.a_reviewed_export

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
    def potential_result_ref(self) -> CReference | None:
        return self._state.potential_result_ref

    @property
    def potential_evidence_ref(self) -> CReference | None:
        return self._state.potential_evidence_ref

    @property
    def potential_result_references(self) -> CReferenceBundle | None:
        result_ref = self._state.potential_result_ref
        evidence_ref = self._state.potential_evidence_ref
        if result_ref is None or evidence_ref is None:
            return None
        from .potential_response_reporting import CReferenceBundle as _CReferenceBundle

        return _CReferenceBundle(result_ref, evidence_ref)

    @property
    def potential_result_review(self) -> PotentialResultReviewReceipt | None:
        return self._state.potential_result_review

    @property
    def potential_prepared_figure(self) -> PreparedPotentialFigure | None:
        """The last successfully prepared reviewed figure, if still current."""
        return self._state.potential_prepared_figure

    @property
    def potential_prepared_data(self) -> PreparedPotentialFigureData | None:
        return self._state.potential_prepared_data

    @property
    def potential_figure_review(self) -> ReviewedFigureApprovalReceipt | None:
        return self._state.potential_figure_review

    @property
    def potential_reviewed_export(self) -> Path | None:
        return self._state.potential_reviewed_export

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
        if state.joint_a_binding is not None and state.joint_a_binding != self._joint_a_identity(state):
            return None
        payload = {
            "source": state.potential_source,
            "experiment_id": state.potential_experiment_id,
            "metadata": state.potential_metadata,
            "review": state.potential_review,
            "settings_sha256": state.potential_settings.settings_hash,
            "ancillary_bindings": [
                binding.to_dict() for binding in state.potential_ancillary_bindings
            ],
        }
        if state.joint_a_binding is not None:
            payload["joint_a_binding"] = state.joint_a_binding
        return canonical_sha256(payload)

    @staticmethod
    def _joint_a_identity(state: _WorkflowState) -> str | None:
        result = state.result
        if not isinstance(result, AnalysisResult) or result.plan is None or state.native_cohort_id is None:
            return None
        raw = tuple(result.raw_records)
        if (not raw or tuple(record.filepath for record in raw)
                != tuple(record.filepath for record in state.records)):
            return None
        return canonical_sha256({
            "source": state.source,
            "cohort": state.native_cohort_id,
            "plan": result.plan.content_sha256,
            "records": [(record.filepath, native_record_content_sha256(record)) for record in raw],
        })

    def _retire_joint(self) -> None:
        if self._state.joint_a_binding is None:
            return
        self._invalidate_potential_evidence()
        self._state.joint_a_binding = None
        self._state.joint_role_proposals = ()
        self._state.potential_source = ""
        self._state.potential_source_admission = None
        self._state.potential_metadata = {}
        self._state.potential_ancillary_bindings = ()
        self._state.potential_ancillary_admissions = ()
        self._state.potential_settings = None

    def _retire_potential_result_review(self) -> None:
        self._state.potential_result_ref = None
        self._state.potential_evidence_ref = None
        self._state.potential_result_ref_result = None
        self._state.potential_result_review = None
        self._state.potential_prepared_figure = None
        self._state.potential_prepared_data = None
        self._retire_potential_figure_review()

    def _revoke_a_figure_authority(self) -> None:
        self._a_figure_authority_epoch += 1
        self._a_figure_authority = None

    def _revoke_potential_figure_authority(self) -> None:
        self._potential_figure_authority_epoch += 1
        self._potential_figure_authority = None

    def _retire_potential_figure_review(self) -> None:
        self._state.potential_figure_review = None
        self._state.potential_reviewed_export = None
        if not hasattr(self._local, "state"):
            self._revoke_potential_figure_authority()

    def _retire_a_result_review(self) -> None:
        self._state.a_result_ref = None
        self._state.a_evidence_ref = None
        self._state.a_result_ref_result = None
        self._state.a_result_review = None
        self._state.a_prepared_figure = None
        self._state.a_prepared_data = None
        self._retire_a_figure_review()

    def _retire_a_figure_review(self) -> None:
        self._state.a_figure_review = None
        self._state.a_reviewed_export = None
        if not hasattr(self._local, "state"):
            self._revoke_a_figure_authority()

    def _sync_reviewed_authorities(self) -> None:
        a_authority = self._a_figure_authority
        if (
            a_authority is not None
            and self._published.a_figure_review is not a_authority.receipt
        ):
            self._revoke_a_figure_authority()
        potential_authority = self._potential_figure_authority
        if (
            potential_authority is not None
            and self._published.potential_figure_review
            is not potential_authority.receipt
        ):
            self._revoke_potential_figure_authority()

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

    @staticmethod
    def _directory_identity(path: Path) -> tuple[int, int] | None:
        try:
            metadata = path.stat()
        except (OSError, ValueError):
            return None
        if not stat.S_ISDIR(metadata.st_mode):
            return None
        try:
            device = int(metadata.st_dev)
            inode = int(metadata.st_ino)
        except (AttributeError, TypeError, ValueError):
            return None
        if device < 0 or inode <= 0:
            return None
        return device, inode

    @staticmethod
    def _source_identity(path: Path) -> tuple[int, int] | None:
        try:
            metadata = path.stat()
            device = int(metadata.st_dev)
            inode = int(metadata.st_ino)
        except (OSError, AttributeError, TypeError, ValueError):
            return None
        if device < 0 or inode <= 0:
            return None
        return device, inode

    @staticmethod
    def _same_path(left: Path, right: Path) -> bool:
        return os.path.normcase(os.path.normpath(str(left))) == os.path.normcase(
            os.path.normpath(str(right))
        )

    @staticmethod
    def _lexical_absolute(path: str | Path) -> Path:
        return Path(os.path.abspath(os.fspath(Path(path).expanduser())))

    @classmethod
    def _capture_source_ancestry(
        cls,
        source_path: Path,
    ) -> tuple[tuple[Path, tuple[int, int]], ...] | None:
        ancestry: list[tuple[Path, tuple[int, int]]] = []
        for parent in source_path.parents:
            identity = cls._directory_identity(parent)
            if identity is None:
                return None
            ancestry.append((parent, identity))
        return tuple(ancestry)

    @classmethod
    def _capture_scope_entries(
        cls,
        source_path: Path,
        kind: Literal["file", "directory", "other"],
    ) -> tuple[_SourceScopeEntry, ...] | None:
        try:
            info = source_path.lstat()
            resolved = source_path.resolve(strict=True)
            mode = resolved.stat().st_mode
        except (OSError, RuntimeError, ValueError):
            return None
        if stat.S_ISLNK(info.st_mode) or not cls._same_path(
            resolved,
            source_path,
        ):
            return None
        actual_kind: Literal["file", "directory", "other"]
        if stat.S_ISREG(mode):
            actual_kind = "file"
        elif stat.S_ISDIR(mode):
            actual_kind = "directory"
        else:
            actual_kind = "other"
        identity = cls._source_identity(resolved)
        if actual_kind != kind or identity is None:
            return None
        return (_SourceScopeEntry(source_path, actual_kind, identity),)

    @classmethod
    def _capture_potential_source_admission(
        cls, source_path: Path,
    ) -> _PotentialSourceAdmission:
        try:
            mode = source_path.stat().st_mode
        except (OSError, ValueError):
            return _PotentialSourceAdmission(source_path, "other")
        if stat.S_ISDIR(mode):
            return _PotentialSourceAdmission(
                source_path,
                "directory",
                cls._directory_identity(source_path),
                cls._source_identity(source_path),
                cls._capture_source_ancestry(source_path),
                cls._capture_scope_entries(source_path, "directory"),
            )
        if stat.S_ISREG(mode):
            return _PotentialSourceAdmission(
                source_path,
                "file",
                source_identity=cls._source_identity(source_path),
                ancestry_identities=cls._capture_source_ancestry(source_path),
                scope_entries=cls._capture_scope_entries(source_path, "file"),
            )
        return _PotentialSourceAdmission(source_path, "other")

    @classmethod
    def _validate_source_admission(
        cls,
        admission: _PotentialSourceAdmission | None,
        *,
        label: str,
    ) -> Path:
        if admission is None or admission.kind not in {"file", "directory"}:
            raise _SourceScopeError(
                f"Reviewed {label} intake scope was not captured."
            )
        if (
            admission.source_identity is None
            or admission.ancestry_identities is None
            or admission.scope_entries is None
        ):
            raise _SourceScopeError(
                f"Reviewed {label} intake scope is not stable."
            )
        lexical = admission.canonical_path
        try:
            info = lexical.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise _SourceScopeError(
                    f"Reviewed {label} intake scope became an alias."
                )
            current = lexical.resolve(strict=True)
            mode = current.stat().st_mode
        except _SourceScopeError:
            raise
        except (OSError, RuntimeError, ValueError) as error:
            raise _SourceScopeError(
                f"Reviewed {label} intake scope is unavailable."
            ) from error
        if not cls._same_path(current, lexical):
            raise _SourceScopeError(
                f"Reviewed {label} intake scope has been replaced by an alias."
            )
        if (
            admission.kind == "file" and not stat.S_ISREG(mode)
        ) or (
            admission.kind == "directory" and not stat.S_ISDIR(mode)
        ):
            raise _SourceScopeError(
                f"Reviewed {label} intake type has changed."
            )
        if cls._source_identity(current) != admission.source_identity:
            raise _SourceScopeError(
                f"Reviewed {label} intake identity is not current."
            )
        for ancestor, expected_identity in admission.ancestry_identities:
            try:
                info = ancestor.lstat()
                if stat.S_ISLNK(info.st_mode):
                    raise _SourceScopeError(
                        f"Reviewed {label} intake ancestry became an alias."
                    )
                resolved = ancestor.resolve(strict=True)
            except _SourceScopeError:
                raise
            except (OSError, RuntimeError, ValueError) as error:
                raise _SourceScopeError(
                    f"Reviewed {label} intake ancestry is unavailable."
                ) from error
            if (
                not cls._same_path(resolved, ancestor)
                or cls._directory_identity(resolved) != expected_identity
            ):
                raise _SourceScopeError(
                    f"Reviewed {label} intake ancestry has changed."
                )
        return current

    @classmethod
    def _capture_admitted_scope(
        cls,
        admission: _PotentialSourceAdmission | None,
        paths: Sequence[str | Path],
        *,
        label: str,
    ) -> _PotentialSourceAdmission:
        root = cls._validate_source_admission(admission, label=label)
        assert admission is not None
        entries = {
            os.path.normcase(os.path.normpath(str(entry.path))): entry
            for entry in admission.scope_entries or ()
        }

        def capture(
            path: Path,
            expected_kind: Literal["file", "directory"],
        ) -> None:
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    raise _SourceScopeError(
                        f"Reviewed {label} source became an alias: {path}"
                    )
                resolved = path.resolve(strict=True)
                mode = resolved.stat().st_mode
            except _SourceScopeError:
                raise
            except (OSError, RuntimeError, ValueError) as error:
                raise _SourceScopeError(
                    f"Reviewed {label} source is unavailable: {path}"
                ) from error
            if not cls._same_path(resolved, path):
                raise _SourceScopeError(
                    f"Reviewed {label} source ancestry became an alias: {path}"
                )
            actual_kind: Literal["file", "directory", "other"]
            if stat.S_ISREG(mode):
                actual_kind = "file"
            elif stat.S_ISDIR(mode):
                actual_kind = "directory"
            else:
                actual_kind = "other"
            identity = cls._source_identity(resolved)
            if actual_kind != expected_kind or identity is None:
                raise _SourceScopeError(
                    f"Reviewed {label} source identity or type is unstable: {path}"
                )
            key = os.path.normcase(os.path.normpath(str(path)))
            prior = entries.get(key)
            current = _SourceScopeEntry(path, actual_kind, identity)
            if prior is not None and prior != current:
                raise _SourceScopeError(
                    f"Reviewed {label} source identity changed during intake: {path}"
                )
            entries[key] = current

        for raw_path in paths:
            lexical = cls._lexical_absolute(raw_path)
            if admission.kind == "file":
                if not cls._same_path(lexical, root):
                    raise _SourceScopeError(
                        f"Reviewed {label} source is outside its file intake."
                    )
            elif not lexical.is_relative_to(root):
                raise _SourceScopeError(
                    f"Reviewed {label} source is outside its directory intake."
                )
            capture(lexical, "file")
            if admission.kind == "directory":
                parent = lexical.parent
                while True:
                    capture(parent, "directory")
                    if cls._same_path(parent, root):
                        break
                    next_parent = parent.parent
                    if next_parent == parent:
                        raise _SourceScopeError(
                            f"Reviewed {label} source ancestry escaped its intake."
                        )
                    parent = next_parent
        ordered = tuple(
            entries[key]
            for key in sorted(entries)
        )
        return replace(admission, scope_entries=ordered)

    @classmethod
    def _validate_admitted_file(
        cls,
        admission: _PotentialSourceAdmission,
        path: str | Path,
        *,
        label: str,
    ) -> Path:
        root = cls._validate_source_admission(admission, label=label)
        lexical = cls._lexical_absolute(path)
        try:
            info = lexical.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise _SourceScopeError(
                    f"Reviewed {label} source became an alias: {lexical}"
                )
            current = lexical.resolve(strict=True)
        except _SourceScopeError:
            raise
        except (OSError, RuntimeError, ValueError) as error:
            raise _SourceScopeError(
                f"Reviewed {label} source is unavailable: {lexical}"
            ) from error
        if not cls._same_path(current, lexical):
            raise _SourceScopeError(
                f"Reviewed {label} source ancestry became an alias: {lexical}"
            )
        if admission.kind == "file":
            if not cls._same_path(lexical, root):
                raise _SourceScopeError(
                    f"Reviewed {label} source is outside its captured file intake."
                )
        elif not lexical.is_relative_to(root):
            raise _SourceScopeError(
                f"Reviewed {label} source is outside its captured directory intake."
            )
        entries = {
            os.path.normcase(os.path.normpath(str(entry.path))): entry
            for entry in admission.scope_entries or ()
        }
        key = os.path.normcase(os.path.normpath(str(lexical)))
        expected = entries.get(key)
        if expected is None or expected.kind != "file":
            raise _SourceScopeError(
                f"Reviewed {label} source was not present in the captured intake."
            )
        if (
            not lexical.is_file()
            or cls._source_identity(lexical) != expected.identity
        ):
            raise _SourceScopeError(
                f"Reviewed {label} source identity or type has changed: {lexical}"
            )
        if admission.kind == "directory":
            parent = lexical.parent
            while True:
                parent_key = os.path.normcase(os.path.normpath(str(parent)))
                expected_parent = entries.get(parent_key)
                if expected_parent is None or expected_parent.kind != "directory":
                    raise _SourceScopeError(
                        f"Reviewed {label} source ancestry was not captured."
                    )
                try:
                    parent_info = parent.lstat()
                    resolved_parent = parent.resolve(strict=True)
                except (OSError, RuntimeError, ValueError) as error:
                    raise _SourceScopeError(
                        f"Reviewed {label} source ancestry is unavailable."
                    ) from error
                if (
                    stat.S_ISLNK(parent_info.st_mode)
                    or not cls._same_path(resolved_parent, parent)
                    or cls._directory_identity(parent)
                    != expected_parent.identity
                ):
                    raise _SourceScopeError(
                        f"Reviewed {label} source ancestry has changed."
                    )
                if cls._same_path(parent, root):
                    break
                parent = parent.parent
        return current

    @staticmethod
    def _resolve_reviewed_destination(
        destination: Path,
    ) -> tuple[Path, bool]:
        """Resolve output ancestry without creating anything.

        The second return value records whether the requested final path
        already has a directory entry, including a dangling link.
        """
        try:
            final_info = destination.lstat()
        except FileNotFoundError:
            final_exists = False
        except OSError as error:
            raise ValueError(
                "Reviewed potential-response destination ancestry is unavailable."
            ) from error
        else:
            final_exists = True
            # A dangling final link is rejected as an existing destination,
            # but its parent still needs a resolvable ancestry.
            if stat.S_ISLNK(final_info.st_mode):
                destination_for_ancestry = destination.parent
            else:
                destination_for_ancestry = destination

        probe = destination_for_ancestry if final_exists else destination
        while True:
            try:
                probe.lstat()
            except FileNotFoundError:
                parent = probe.parent
                if parent == probe:
                    raise ValueError(
                        "Reviewed potential-response destination ancestry is unavailable."
                    )
                probe = parent
                continue
            except OSError as error:
                raise ValueError(
                    "Reviewed potential-response destination ancestry is unavailable."
                ) from error
            try:
                probe.resolve(strict=True)
            except (OSError, RuntimeError, ValueError) as error:
                raise ValueError(
                    "Reviewed potential-response destination ancestry is unavailable."
                ) from error
            break
        try:
            canonical = destination.resolve(strict=False)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(
                "Reviewed potential-response destination cannot be resolved."
            ) from error
        return canonical, final_exists

    def validate_reviewed_potential_destination(
        self, destination: str | Path,
    ) -> Path:
        """Validate a fresh reviewed output path without granting save authority.

        This check is metadata-only and does not create, delete, or write any
        path; the eventual writer remains responsible for atomic no-replace
        publication.
        """
        self._guard()
        self._mark_worker_task("potential_response")
        admission = self._state.potential_source_admission
        if admission is None or admission.kind != "directory":
            raise ValueError(
                "Reviewed potential-response destinations require a captured directory intake."
            )
        try:
            return self._validate_reviewed_destination_scope(
                admission,
                destination,
                label="potential-response",
            )
        except _SourceScopeError:
            self._invalidate_potential_evidence()
            raise

    @staticmethod
    def _destination_in_intake(
        destination: Path,
        root: Path,
        admission: _PotentialSourceAdmission,
    ) -> bool:
        return destination == root or (
            admission.kind == "directory" and destination.is_relative_to(root)
        )

    def _validate_reviewed_destination_scope(
        self,
        admission: _PotentialSourceAdmission | None,
        destination: str | Path,
        *,
        label: str,
    ) -> Path:
        current_root = self._validate_source_admission(admission, label=label)
        if isinstance(destination, str):
            raw_destination = destination.strip()
            if not raw_destination:
                raise ValueError(f"Provide a reviewed {label} destination.")
        elif isinstance(destination, Path):
            raw_destination = destination
        else:
            raise TypeError(f"Reviewed {label} destination must be a path.")
        try:
            destination_path = Path(raw_destination).expanduser()
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Reviewed {label} destination must be a valid path."
            ) from error
        canonical_destination, final_exists = self._resolve_reviewed_destination(
            destination_path,
        )
        assert admission is not None
        if self._destination_in_intake(canonical_destination, current_root, admission):
            raise ValueError(
                f"Reviewed {label} destination must be outside the original intake."
            )
        if final_exists:
            raise FileExistsError(
                f"Reviewed {label} destination already exists."
            )
        return canonical_destination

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
                  assessment_fit_maxfev: int = 1200, auto_range: bool = False,
                  minimum_relative_prominence: float | None = None) -> None:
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
        if baseline not in {"arpls", "arpls_stable", "iarpls", "endpoint"}:
            raise ValueError("Choose arpls, arpls_stable, iarpls, or endpoint baseline.")
        if not isinstance(endpoint_leveling, bool):
            raise ValueError("endpoint_leveling must be boolean.")
        if not isinstance(auto_range, bool):
            raise ValueError("auto_range must be boolean.")
        profile = (
            built_in_acquisition_profile(RECOMMENDED_ACQUISITION_PROFILE_ID)
            if baseline == "iarpls"
            else built_in_acquisition_profile("nir-cn-stable-v2")
            if baseline == "arpls_stable"
            else built_in_acquisition_profile()
        )
        discovery = profile.discovery
        if minimum_relative_prominence is not None:
            discovery = replace(discovery, minimum_relative_prominence=minimum_relative_prominence)
        selected_baseline = discovery.baseline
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
            discovery=replace(discovery, baseline=selected_baseline),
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
        self._retire_joint()
        state = _WorkflowState(
            source=str(source_path), controller=controller, auto_range=auto_range,
            a_source_admission=self._capture_potential_source_admission(
                source_path
            ),
            potential_source_admission=prior.potential_source_admission,
            potential_source=prior.potential_source,
            potential_metadata=deepcopy(prior.potential_metadata),
            potential_ancillary_bindings=tuple(prior.potential_ancillary_bindings),
            potential_ancillary_admissions=tuple(
                prior.potential_ancillary_admissions
            ),
            potential_window_cm1=prior.potential_window_cm1,
            potential_intake_records=tuple(prior.potential_intake_records),
            potential_experiment_id=prior.potential_experiment_id,
            potential_records=tuple(prior.potential_records),
            potential_review=(
                None if prior.potential_review is None else deepcopy(prior.potential_review)
            ),
            potential_settings=prior.potential_settings,
            potential_result=prior.potential_result,
            potential_result_ref=prior.potential_result_ref,
            potential_evidence_ref=prior.potential_evidence_ref,
            potential_result_ref_result=prior.potential_result_ref_result,
            potential_result_approval_identity=prior.potential_result_approval_identity,
            potential_result_review=prior.potential_result_review,
            potential_prepared_figure=prior.potential_prepared_figure,
            potential_prepared_data=prior.potential_prepared_data,
            potential_figure_review=prior.potential_figure_review,
            potential_reviewed_export=prior.potential_reviewed_export,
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
            self._sync_reviewed_authorities()
        self._changed("Source configured; discover candidates next.")

    def _validate_fit_options(
        self,
        *,
        covariance_conditioning: str,
        width_parametrization: str,
        voltage_solver: str | None = None,
        noise_model: str | None = None,
    ) -> dict[str, str]:
        resolved_solver = (
            self._state.fit_options.get("voltage_solver", WORKFLOW_DEFAULT_VOLTAGE_SOLVER)
            if voltage_solver is None
            else voltage_solver
        )
        resolved_noise = (
            self._state.fit_options.get("noise_model", WORKFLOW_DEFAULT_NOISE_MODEL)
            if noise_model is None
            else noise_model
        )
        if covariance_conditioning not in COVARIANCE_CONDITIONINGS:
            raise ValueError(f"covariance_conditioning must be one of {COVARIANCE_CONDITIONINGS}.")
        if width_parametrization not in WIDTH_PARAMETRIZATIONS:
            raise ValueError(f"width_parametrization must be one of {WIDTH_PARAMETRIZATIONS}.")
        if resolved_solver not in VOLTAGE_SOLVERS:
            raise ValueError(f"voltage_solver must be one of {VOLTAGE_SOLVERS}.")
        if resolved_noise not in NOISE_MODELS:
            raise ValueError(f"noise_model must be one of {NOISE_MODELS}.")
        return {
            "covariance_conditioning": covariance_conditioning,
            "width_parametrization": width_parametrization,
            "voltage_solver": resolved_solver,
            "noise_model": resolved_noise,
        }

    def set_fit_options(
        self,
        *,
        covariance_conditioning: str,
        width_parametrization: str,
        voltage_solver: str | None = None,
        noise_model: str | None = None,
    ) -> None:
        controller = self._require_controller()
        validated = self._validate_fit_options(
            covariance_conditioning=covariance_conditioning,
            width_parametrization=width_parametrization,
            voltage_solver=voltage_solver,
            noise_model=noise_model,
        )
        if controller.draft.lifecycle != "regions_selected":
            raise ValueError("Select regions before setting fit options for the next assessment.")
        self._state.fit_options = validated
        self._changed("Fit options selected; assess the candidate models next.")

    def reassess_with_fit_options(
        self,
        *,
        covariance_conditioning: str,
        width_parametrization: str,
        voltage_solver: str | None = None,
        noise_model: str | None = None,
        runner: Callable[..., AnalysisResult] | None = None,
    ) -> AnalysisPlanDraft:
        """Re-run model assessment on the current selected regions with updated fit options."""
        controller = self._require_controller()
        prior = controller.draft
        if prior.lifecycle not in {"assessed", "awaiting_decisions"}:
            raise ValueError("Assess selected regions before changing fit options in step 4.")
        if prior.partial_decisions:
            raise ValueError("Cannot change fit options after confirming model decisions.")
        validated = self._validate_fit_options(
            covariance_conditioning=covariance_conditioning,
            width_parametrization=width_parametrization,
            voltage_solver=voltage_solver,
            noise_model=noise_model,
        )
        controller._publish(build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=prior.acquisition_profile,
            candidates=prior.candidates,
            suggested_regions=prior.suggested_regions,
            selected_regions=prior.selected_regions,
            preprocessing_provenance=prior.preprocessing_provenance,
            schema_version=prior.schema_version,
        ))
        self._state.fit_options = validated
        return self.assess(runner=runner)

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
        self._retire_potential_result_review()
        self._state.potential_result_approval_identity = None
        self._state.potential_last_export = None
        self._state.potential_warnings = ()
        self._state.potential_approval_identity = None

    def _invalidate_a_evidence(self) -> None:
        if hasattr(self._local, "state"):
            self._local.a_evidence_invalidated = True
        self._invalidate_result()

    @staticmethod
    def _without_potential_evidence(state: _WorkflowState) -> _WorkflowState:
        bound = state.joint_a_binding is not None
        return replace(
            state,
            potential_source="" if bound else state.potential_source,
            potential_source_admission=None if bound else state.potential_source_admission,
            potential_metadata={} if bound else state.potential_metadata,
            potential_ancillary_bindings=() if bound else state.potential_ancillary_bindings,
            potential_ancillary_admissions=() if bound else state.potential_ancillary_admissions,
            potential_settings=None if bound else state.potential_settings,
            potential_intake_records=(),
            potential_experiment_id=None,
            potential_records=(),
            potential_review=None,
            potential_result=None,
            potential_result_ref=None,
            potential_evidence_ref=None,
            potential_result_ref_result=None,
            potential_result_approval_identity=None,
            potential_result_review=None,
            potential_prepared_figure=None,
            potential_prepared_data=None,
            potential_figure_review=None,
            potential_reviewed_export=None,
            potential_last_export=None,
            potential_warnings=(),
            potential_approval_identity=None,
            joint_a_binding=None,
            joint_role_proposals=(),
        )

    @staticmethod
    def _without_a_evidence(state: _WorkflowState) -> _WorkflowState:
        if state.joint_a_binding is not None:
            state = SessionWorkflow._without_potential_evidence(state)
        return replace(
            state,
            result=None,
            publication_package=None,
            last_export=None,
            a_result_ref=None,
            a_evidence_ref=None,
            a_result_ref_result=None,
            a_result_review=None,
            a_prepared_figure=None,
            a_prepared_data=None,
            a_figure_review=None,
            a_reviewed_export=None,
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
        ancillary_admissions = tuple(
            self._capture_potential_source_admission(
                Path(binding.path).resolve(strict=True)
            )
            for binding in bindings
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
        potential_source_admission = self._capture_potential_source_admission(source_path)
        state = replace(
            self._state,
            potential_source=str(source_path),
            potential_source_admission=potential_source_admission,
            potential_metadata=dict(metadata),
            potential_ancillary_bindings=bindings,
            potential_ancillary_admissions=ancillary_admissions,
            potential_window_cm1=potential_window,
            potential_intake_records=(),
            potential_experiment_id=None,
            potential_records=(),
            potential_review=None,
            potential_settings=potential_settings,
            potential_result=None,
            potential_result_ref=None,
            potential_evidence_ref=None,
            potential_result_ref_result=None,
            potential_result_approval_identity=None,
            potential_result_review=None,
            potential_prepared_figure=None,
            potential_prepared_data=None,
            potential_figure_review=None,
            potential_reviewed_export=None,
            potential_last_export=None,
            potential_warnings=(),
            potential_approval_identity=None,
            joint_a_binding=None,
            joint_role_proposals=(),
        )
        if hasattr(self._local, "state"):
            self._local.state = state
        else:
            self._published = state
            self._sync_reviewed_authorities()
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
            scoped_admission = self._capture_admitted_scope(
                self._state.potential_source_admission,
                tuple(record.filepath for record in records),
                label="potential-response",
            )
        except CancelledError:
            raise
        except (OSError, InputAdmissionError, ValueError):
            self._invalidate_potential_evidence()
            raise
        self._state.potential_source_admission = scoped_admission
        self._state.potential_intake_records = tuple(records)
        self._state.potential_experiment_id = None
        self._state.potential_records = ()
        self._state.potential_review = None
        self._state.potential_result = None
        self._retire_potential_result_review()
        self._state.potential_result_approval_identity = None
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
        self._retire_potential_result_review()
        self._state.potential_result_approval_identity = None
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
        self._retire_potential_result_review()
        self._state.potential_result_approval_identity = None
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
        self._retire_potential_result_review()
        self._state.potential_result_approval_identity = None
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
            self._verify_potential_current_files(self._state)
        except CancelledError:
            raise
        except (OSError, ValueError):
            self._invalidate_potential_evidence()
            raise
        if self._state.potential_approval_identity != identity:
            self._retire_potential_result_review()
        self._state.potential_approval_identity = identity
        self._changed("Current potential-response inputs approved.")

    def _verify_a_result_sources(
        self,
        state: _WorkflowState,
    ) -> AnalysisResult:
        result = state.result
        if not isinstance(result, AnalysisResult) or result.plan is None:
            raise ValueError("A current resolved A result is required.")
        admission = state.a_source_admission
        self._validate_source_admission(admission, label="A")
        assert admission is not None
        ledger = result.input_admission
        if ledger is None:
            raise ValueError("The A result is missing its input admission ledger.")
        if state.native_admission is None:
            raise ValueError("The retained intake admission ledger is missing.")
        from .pipeline import _admission_ledger_snapshot

        retained = _admission_ledger_snapshot(
            state.native_admission, tuple(state.records),
        )
        if ledger != retained:
            raise ValueError("The A result ledger differs from retained intake and selection.")
        from .types import verify_record_admission_binding

        sources = tuple(result.source_records or result.raw_records)
        if tuple(record.filepath for record in sources) != ledger.selected_record_ids:
            raise ValueError("The A result sources differ from the retained selection.")
        for record in (*state.native_admission.records, *sources):
            verify_record_admission_binding(record)
        bindings = {entry.record_id: entry.binding for entry in ledger.admitted}
        if any(record.admission_binding != bindings[record.filepath] for record in sources):
            raise ValueError("The A result source bindings differ from retained admission.")
        for admitted in ledger.admitted:
            self._check_cancel()
            path = self._validate_admitted_file(
                admission,
                admitted.record_id,
                label="A",
            )
            try:
                raw = path.read_bytes()
            except OSError as error:
                raise ValueError(
                    f"A raw source changed since analysis: {admitted.record_id}"
                ) from error
            if (
                len(raw) != admitted.binding.raw_byte_length
                or sha256(raw).hexdigest()
                != admitted.binding.raw_bytes_sha256
            ):
                raise ValueError(
                    f"A raw source changed since analysis: {admitted.record_id}"
                )
            self._check_cancel()
        return result

    def _verify_a_result_current_state(
        self,
        state: _WorkflowState,
    ) -> AReferenceBundle:
        """Strictly recheck references before attachment, cancellation or commit."""
        result = self._verify_a_result_sources(state)
        from .reporting import build_a_references

        return build_a_references(result)

    def _current_a_references(self) -> AReferenceBundle:
        try:
            result = self._verify_a_result_sources(self._state)
        except CancelledError:
            raise
        except (OSError, TypeError, ValueError):
            self._invalidate_a_evidence()
            raise
        from .reporting import build_a_references

        try:
            return build_a_references(result)
        except CancelledError:
            raise
        except (OSError, TypeError, ValueError):
            # Construction failure is not proof that retained sources are stale.
            # Revoke publication authority, but keep the result for inspection/retry.
            self._retire_a_result_review()
            if hasattr(self._local, "state"):
                self._local.a_reference_failed = True
            raise

    def prepare_a_result_review(self) -> AReferenceBundle:
        """Build current A references without fitting or granting approval."""
        self._guard()
        self._mark_worker_task("staged")
        self._retire_a_result_review()
        references = self._current_a_references()
        state = self._state
        state.a_result_ref = references.result_ref
        state.a_evidence_ref = references.evidence_ref
        state.a_result_ref_result = state.result
        self._changed("Stored A result references prepared for review.")
        return references

    def approve_a_result_review(
        self,
        *,
        reviewer: str | None = None,
        reviewed_at: str | None = None,
    ) -> AResultReviewReceipt:
        """Acknowledge the exact current A result/evidence on the owner thread."""
        self._guard()
        if self.busy or hasattr(self._local, "state"):
            raise ValueError(
                "Result review approval is allowed only on the published idle state."
            )
        if current_thread() is not self._owner_thread:
            raise ValueError(
                "Result review approval requires the workflow owner thread."
            )
        self._mark_worker_task("staged")
        state = self._published
        if (
            not isinstance(state.result, AnalysisResult)
            or state.a_result_ref is None
            or state.a_evidence_ref is None
            or state.a_result_ref_result is not state.result
        ):
            self._retire_a_result_review()
            raise ValueError(
                "Prepare the current A result references before approval."
            )
        references = self._current_a_references()
        if (
            references.result_ref.sha256 != state.a_result_ref.sha256
            or references.evidence_ref.sha256 != state.a_evidence_ref.sha256
        ):
            self._invalidate_a_evidence()
            raise ValueError("The prepared A result references are stale.")
        receipt = AResultReviewReceipt(
            result_sha256=state.a_result_ref.sha256,
            evidence_sha256=state.a_evidence_ref.sha256,
            reviewer=reviewer,
            reviewed_at=reviewed_at,
        )
        state.a_result_review = receipt
        self._retire_a_figure_review()
        self._changed("Current A result review acknowledged.")
        return receipt

    def prepare_a_figure(
        self,
        selection: AFigureSelection,
        spec: FixedPageSpec,
    ) -> PreparedAFigure:
        """Prepare exact reviewed A figure and CSV bytes without refitting."""
        self._guard()
        self._mark_worker_task("staged")
        state = self._state
        receipt = state.a_result_review
        if (
            not isinstance(state.result, AnalysisResult)
            or state.a_result_ref is None
            or state.a_evidence_ref is None
            or receipt is None
            or state.a_result_ref_result is not state.result
        ):
            raise ValueError(
                "A current acknowledged A result/evidence receipt is required "
                "before preparing a reviewed figure."
            )
        references = self._current_a_references()
        if (
            receipt.result_sha256 != references.result_ref.sha256
            or receipt.evidence_sha256 != references.evidence_ref.sha256
            or references.result_ref.sha256 != state.a_result_ref.sha256
            or references.evidence_ref.sha256 != state.a_evidence_ref.sha256
        ):
            self._invalidate_a_evidence()
            raise ValueError(
                "The A result review is not bound to the current result."
            )
        previous = state.a_prepared_figure
        if previous is not None and previous.selection != selection:
            previous = None
        from .reviewed_a_publication import (
            prepare_a_figure as prepare_reviewed,
            prepare_a_figure_data,
        )

        prepared = prepare_reviewed(
            state.result,
            references,
            selection,
            spec,
            cancel_check=self._check_cancel,
            previous=previous,
        )
        data = prepare_a_figure_data(prepared)
        current = self._current_a_references()
        if (
            current.result_ref.sha256 != prepared.result_ref.sha256
            or current.evidence_ref.sha256 != prepared.evidence_ref.sha256
        ):
            self._invalidate_a_evidence()
            raise ValueError("The A result changed during figure preparation.")
        self._check_cancel()
        state.a_prepared_figure = prepared
        state.a_prepared_data = data
        self._retire_a_figure_review()
        self._changed("Reviewed A figure and data prepared.")
        return prepared

    def clear_a_figure_review(self) -> None:
        """Retire only final A approval and its export marker."""
        self._guard()
        self._mark_worker_task("staged")
        self._retire_a_figure_review()
        self._changed("Reviewed A figure approval cleared.")

    def approve_a_figure_review(
        self,
        destination: str | Path,
        *,
        reviewer: str | None = None,
        reviewed_at: str | None = None,
    ) -> ReviewedFigureApprovalReceipt:
        """Approve exact prepared A figure/data bytes and one destination."""
        self._guard()
        if self.busy or hasattr(self._local, "state"):
            raise ValueError(
                "Figure approval is allowed only on the published idle state."
            )
        if current_thread() is not self._owner_thread:
            raise ValueError(
                "Figure approval requires the workflow owner thread."
            )
        self._mark_worker_task("staged")
        state = self._published
        prepared = state.a_prepared_figure
        data = state.a_prepared_data
        result_review = state.a_result_review
        if prepared is None or data is None or result_review is None:
            raise ValueError(
                "Prepare and review the current A figure before approval."
            )
        if data.prepared is not prepared:
            raise ValueError(
                "Prepared A data is not bound to the current figure."
            )
        references = self._current_a_references()
        if (
            prepared.result_ref.sha256 != references.result_ref.sha256
            or prepared.evidence_ref.sha256
            != references.evidence_ref.sha256
            or result_review.result_sha256
            != references.result_ref.sha256
            or result_review.evidence_sha256
            != references.evidence_ref.sha256
        ):
            self._invalidate_a_evidence()
            raise ValueError("Prepared A figure bindings are stale.")
        try:
            canonical_destination = self._validate_reviewed_destination_scope(
                state.a_source_admission,
                destination,
                label="A",
            )
        except _SourceScopeError:
            self._invalidate_a_evidence()
            raise
        receipt = ReviewedFigureApprovalReceipt(
            schema_version="sers-reviewed-figure-approval/v1",
            domain="A",
            result_sha256=prepared.result_ref.sha256,
            evidence_sha256=prepared.evidence_ref.sha256,
            result_review_sha256=canonical_sha256(
                result_review.to_dict()
            ),
            prepared_sha256=prepared.prepared_sha256,
            data_sha256=data.csv_sha256,
            destination=str(canonical_destination),
            reviewer=reviewer,
            reviewed_at=reviewed_at,
        )
        self._revoke_a_figure_authority()
        state.a_figure_review = receipt
        self._a_figure_authority = _ReviewedFigureAuthority(
            self._approval_owner,
            "A",
            receipt,
            self._a_figure_authority_epoch,
        )
        state.a_reviewed_export = None
        self._changed("Reviewed A figure, data and destination approved.")
        return receipt

    def _require_a_figure_approval(
        self,
        destination: str | Path,
    ) -> tuple[
        PreparedAFigure,
        PreparedAFigureData,
        ReviewedFigureApprovalReceipt,
        Path,
    ]:
        state = self._state
        prepared = state.a_prepared_figure
        data = state.a_prepared_data
        result_review = state.a_result_review
        receipt = state.a_figure_review
        authority = self._a_figure_authority
        if (
            prepared is None
            or data is None
            or result_review is None
            or receipt is None
        ):
            raise ValueError("Current reviewed A figure approval is required.")
        if (
            authority is None
            or authority.owner is not self._approval_owner
            or authority.domain != "A"
            or authority.receipt is not receipt
            or authority.epoch != self._a_figure_authority_epoch
        ):
            raise ValueError("A live figure approval is required.")
        if data.prepared is not prepared:
            raise ValueError(
                "Prepared A data is not bound to the current figure."
            )
        references = self._current_a_references()
        expected = {
            "result_sha256": references.result_ref.sha256,
            "evidence_sha256": references.evidence_ref.sha256,
            "result_review_sha256": canonical_sha256(
                result_review.to_dict()
            ),
            "prepared_sha256": prepared.prepared_sha256,
            "data_sha256": data.csv_sha256,
        }
        if any(
            getattr(receipt, name) != value
            for name, value in expected.items()
        ):
            self._invalidate_a_evidence()
            raise ValueError("The reviewed A figure approval is stale.")
        try:
            canonical_destination = self._validate_reviewed_destination_scope(
                state.a_source_admission,
                destination,
                label="A",
            )
        except _SourceScopeError:
            self._invalidate_a_evidence()
            raise
        if receipt.destination != str(canonical_destination):
            raise ValueError(
                "The destination does not match the approved destination."
            )
        return prepared, data, receipt, canonical_destination

    def export_reviewed_a_package(
        self,
        destination: str | Path,
    ) -> Path:
        """Atomically publish exact approved A bytes without rendering."""
        self._guard()
        self._mark_worker_task("staged")
        prepared, data, receipt, output = (
            self._require_a_figure_approval(destination)
        )

        def before_commit() -> None:
            self._check_cancel()
            self._require_a_figure_approval(output)

        from .reviewed_a_publication import save_reviewed_a_package

        manifest = save_reviewed_a_package(
            prepared,
            data,
            receipt.to_dict(),
            output,
            cancel_check=self._check_cancel,
            before_commit=before_commit,
        )
        manifest_path = Path(manifest)
        self._state.a_reviewed_export = manifest_path
        if hasattr(self._local, "state"):
            self._local.reviewed_export_commit = _ReviewedExportCommit(
                "A",
                manifest_path,
            )
        self._changed(f"Reviewed A package saved: {manifest_path}")
        return manifest_path

    def approve_potential_result_review(
        self,
        *,
        reviewer: str | None = None,
        reviewed_at: str | None = None,
    ) -> PotentialResultReviewReceipt:
        """Acknowledge the currently published C result/evidence snapshot.

        This is intentionally an owner-thread action.  A receipt is created
        from the current references and pre-run approval identity only after
        the existing source and ancillary bindings are rechecked.
        """
        self._guard()
        if self.busy or hasattr(self._local, "state"):
            raise ValueError("Result review approval is allowed only on the published idle state.")
        if current_thread() is not self._owner_thread:
            raise ValueError("Result review approval requires the workflow owner thread.")
        self._mark_worker_task("potential_response")
        state = self._published
        result = state.potential_result
        result_ref = state.potential_result_ref
        evidence_ref = state.potential_evidence_ref
        identity = (
            self._potential_approval_identity()
            if isinstance(state.potential_settings, PotentialResponseSettings)
            else None
        )
        if identity is None or identity != state.potential_approval_identity:
            self._retire_potential_result_review()
            raise ValueError("Current pre-run potential-response approval is required.")
        if (
            result is None
            or result_ref is None
            or evidence_ref is None
            or state.potential_result_ref_result is not result
            or state.potential_review is None
            or state.potential_settings is None
        ):
            self._retire_potential_result_review()
            raise ValueError("Run the reviewed potential-response path before approving its result.")
        try:
            validate_potential_response_settings(
                state.potential_settings, state.potential_review
            )
            if result.to_payload().get("settings_sha256") != state.potential_settings.settings_hash:
                raise ValueError(
                    "The published potential-response result is not bound to current settings."
                )
            from .potential_response_reporting import CReferenceBundle as _CReferenceBundle

            _CReferenceBundle(result_ref, evidence_ref)
            self._verify_potential_current_files(
                state,
                result=result,
            )
        except (OSError, ValueError):
            self._invalidate_potential_evidence()
            raise
        receipt = PotentialResultReviewReceipt(
            result_sha256=result_ref.sha256,
            evidence_sha256=evidence_ref.sha256,
            pre_run_approval_identity=identity,
            reviewer=reviewer,
            reviewed_at=reviewed_at,
        )
        state.potential_result_review = receipt
        self._retire_potential_figure_review()
        self._changed("Current potential-response result review acknowledged.")
        return receipt

    def run_approved_potential_response(self) -> PotentialResponseResult:
        """Run through the existing direct API only while current approval holds."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self.potential_approved:
            raise ValueError("Approve the current potential-response inputs before running.")
        return self.run_potential_response()

    def _capture_potential_result_review(self) -> CReferenceBundle:
        """Capture refs for the stored result after currentness/authority checks."""
        state = self._state
        result = state.potential_result
        settings = state.potential_settings
        review = state.potential_review
        identity = (
            self._potential_approval_identity()
            if isinstance(settings, PotentialResponseSettings)
            else None
        )
        self._retire_potential_result_review()
        if not isinstance(result, PotentialResponseResult):
            raise ValueError("A current immutable potential-response result is required.")
        if (
            not isinstance(settings, PotentialResponseSettings)
            or not isinstance(review, Mapping)
            or identity is None
            or identity != state.potential_approval_identity
            or identity != state.potential_result_approval_identity
        ):
            raise ValueError(
                "The stored potential-response result is not bound to current approved inputs."
            )
        # Keep this linkage check limited to the existing reviewed-settings
        # contract.  The C result's input hash and the review's input hash are
        # separate producer domains; do not compare them here.
        validate_potential_response_settings(settings, review)
        payload = result.to_payload()
        if payload.get("settings_sha256") != settings.settings_hash:
            raise ValueError(
                "The stored potential-response result is not bound to current settings."
            )
        self._check_cancel()
        try:
            self._verify_potential_current_files(
                state,
                result=result,
            )
        except CancelledError:
            raise
        except (OSError, ValueError):
            self._invalidate_potential_evidence()
            raise
        references = build_c_references(result)
        self._check_cancel()
        state.potential_result_ref = references.result_ref
        state.potential_evidence_ref = references.evidence_ref
        state.potential_result_ref_result = result
        state.potential_result_review = None
        return references

    def prepare_potential_result_review(self) -> CReferenceBundle:
        """Prepare refs for a stored result without rerunning or approving it."""
        self._guard()
        self._mark_worker_task("potential_response")
        references = self._capture_potential_result_review()
        self._changed("Stored potential-response result references prepared for review.")
        return references

    def prepare_potential_figure(
        self,
        selection: PotentialFigureSelection | Mapping[str, Any],
        spec: PotentialFigureSpec,
    ) -> PreparedPotentialFigure:
        """Prepare one reviewed figure from the currently acknowledged C result.

        This method never accepts a receipt from the caller.  The published
        state must already contain the current Stage2 receipt and its matching
        references; private worker snapshots attach the prepared bytes only
        through the normal ``start``/``poll`` generation boundary.
        """

        self._guard()
        self._mark_worker_task("potential_response")
        state = self._state
        references, _receipt = self._current_potential_review_context()
        prepared = prepare_potential_response_figure(
            references,
            selection,
            spec,
            cancel_check=self._check_cancel,
        )
        from .potential_response_reporting import (
            prepare_potential_response_figure_data,
        )

        data = prepare_potential_response_figure_data(prepared)
        current, _receipt = self._current_potential_review_context()
        if (
            prepared.result_sha256 != current.result_ref.sha256
            or prepared.evidence_sha256 != current.evidence_ref.sha256
        ):
            self._invalidate_potential_evidence()
            raise ValueError("The C result changed during figure preparation.")
        self._check_cancel()
        state.potential_prepared_figure = prepared
        state.potential_prepared_data = data
        self._retire_potential_figure_review()
        self._changed("Reviewed potential-response figure and data prepared.")
        return prepared

    @staticmethod
    def _potential_memory_source(row: Mapping[str, Any]) -> bool:
        markers = [row.get("source_kind")]
        metadata = row.get("metadata")
        if isinstance(metadata, Mapping):
            markers.append(metadata.get("source_kind"))
        return any(
            isinstance(marker, str)
            and marker.strip().casefold()
            in {"synthetic", "in_memory_raw"}
            for marker in markers
        )

    def _verify_c_producer_source_coverage(
        self,
        state: _WorkflowState,
        result: PotentialResponseResult,
        *,
        require_final_sources: bool,
    ) -> None:
        review = state.potential_review
        if not isinstance(review, Mapping):
            raise ValueError(
                "Current reviewed source evidence is required for C publication."
            )
        payload = result.to_payload()
        audit = payload.get("audit")
        producer_rows = (
            audit.get("records")
            if isinstance(audit, Mapping)
            else None
        )
        if not isinstance(producer_rows, list) or not producer_rows:
            raise ValueError(
                "C producer evidence omits its source records."
            )
        source_review = review.get("source_review")
        review_rows = (
            source_review.get("records")
            if isinstance(source_review, Mapping)
            else None
        )
        if not isinstance(review_rows, (list, tuple)):
            review_rows = ()

        admission = state.potential_source_admission
        if admission is None:
            if (
                not require_final_sources
                and all(
                    isinstance(row, Mapping)
                    and self._potential_memory_source(row)
                    for row in producer_rows
                )
            ):
                return
            raise _SourceScopeError(
                "Reviewed C final publication requires a captured intake scope."
            )

        producer_by_id: dict[str, Mapping[str, Any]] = {}
        for row in producer_rows:
            if not isinstance(row, Mapping):
                raise ValueError("C producer source evidence is malformed.")
            record_id = row.get("record_id")
            if (
                not isinstance(record_id, str)
                or not record_id
                or record_id in producer_by_id
            ):
                raise ValueError(
                    "C producer source identities are missing or duplicated."
                )
            if self._potential_memory_source(row):
                raise ValueError(
                    "C final publication cannot omit a producer file source."
                )
            producer_by_id[record_id] = row

        review_by_id: dict[str, Mapping[str, Any]] = {}
        for row in review_rows:
            if not isinstance(row, Mapping):
                raise ValueError("C reviewed source evidence is malformed.")
            record_id = row.get("record_id")
            if (
                not isinstance(record_id, str)
                or not record_id
                or record_id in review_by_id
            ):
                raise ValueError(
                    "C reviewed source identities are missing or duplicated."
                )
            review_by_id[record_id] = row
        if set(producer_by_id) != set(review_by_id):
            raise ValueError(
                "C producer source coverage differs from the reviewed sources."
            )

        for record_id, producer in producer_by_id.items():
            self._check_cancel()
            reviewed = review_by_id[record_id]
            producer_hash = producer.get("raw_file_sha256")
            reviewed_hash = reviewed.get("raw_file_sha256")
            if (
                not isinstance(producer_hash, str)
                or len(producer_hash) != 64
                or producer_hash != reviewed_hash
            ):
                raise ValueError(
                    "C producer raw-byte binding differs from source review."
                )
            producer_source = producer.get("source_id", record_id)
            reviewed_source = reviewed.get("source_id", record_id)
            if (
                not isinstance(producer_source, str)
                or not isinstance(reviewed_source, str)
                or not self._same_path(
                    self._lexical_absolute(producer_source),
                    self._lexical_absolute(reviewed_source),
                )
            ):
                raise ValueError(
                    "C producer source identity differs from source review."
                )
            self._validate_admitted_file(
                admission,
                producer_source,
                label="potential-response",
            )
        self._check_cancel()

    def _verify_potential_current_files(
        self,
        state: _WorkflowState,
        *,
        result: PotentialResponseResult | None = None,
        require_final_sources: bool = False,
    ) -> None:
        if state.joint_a_binding is not None and state.joint_a_binding != self._joint_a_identity(state):
            raise ValueError("The joint-fit approval is stale against its confirmed A source and plan.")
        admission = state.potential_source_admission
        if admission is not None:
            self._validate_source_admission(
                admission,
                label="potential-response",
            )
        elif require_final_sources:
            raise _SourceScopeError(
                "Reviewed C final publication requires a captured intake scope."
            )

        bindings = state.potential_ancillary_bindings
        ancillary_admissions = state.potential_ancillary_admissions
        if len(bindings) != len(ancillary_admissions):
            if bindings:
                raise _SourceScopeError(
                    "Potential ancillary source scope is incomplete."
                )
        for binding, ancillary_admission in zip(
            bindings,
            ancillary_admissions,
            strict=True,
        ):
            self._validate_admitted_file(
                ancillary_admission,
                binding.path,
                label=f"potential-response ancillary {binding.field}",
            )
        verify_potential_response_ancillary_bindings(
            bindings,
            cancel_check=self._check_cancel,
        )

        review = state.potential_review
        if isinstance(review, Mapping):
            verify_potential_response_source_current(
                review,
                cancel_check=self._check_cancel,
            )
            if admission is not None:
                source_review = review.get("source_review")
                rows = (
                    source_review.get("records", ())
                    if isinstance(source_review, Mapping)
                    else ()
                )
                for row in rows:
                    if (
                        isinstance(row, Mapping)
                        and row.get("raw_file_sha256") is not None
                    ):
                        source_id = row.get(
                            "source_id",
                            row.get("record_id"),
                        )
                        if not isinstance(source_id, str):
                            raise ValueError(
                                "Potential source review is missing a source identity."
                            )
                        self._validate_admitted_file(
                            admission,
                            source_id,
                            label="potential-response",
                        )
        if result is not None:
            self._verify_c_producer_source_coverage(
                state,
                result,
                require_final_sources=require_final_sources,
            )

    def _current_potential_review_context(
        self,
        *,
        require_final_sources: bool = False,
    ) -> tuple[CReferenceBundle, PotentialResultReviewReceipt]:
        state = self._state
        result = state.potential_result
        result_ref = state.potential_result_ref
        evidence_ref = state.potential_evidence_ref
        receipt = state.potential_result_review
        settings = state.potential_settings
        review = state.potential_review
        if (
            not isinstance(result, PotentialResponseResult)
            or result_ref is None
            or evidence_ref is None
            or receipt is None
            or state.potential_result_ref_result is not result
            or not isinstance(settings, PotentialResponseSettings)
            or not isinstance(review, Mapping)
        ):
            raise ValueError(
                "A current acknowledged C result/evidence receipt is required."
            )
        identity = self._potential_approval_identity()
        if (
            identity is None
            or identity != state.potential_approval_identity
            or identity != state.potential_result_approval_identity
            or receipt.pre_run_approval_identity != identity
        ):
            raise ValueError(
                "Current pre-run approval is not bound to the reviewed C result."
            )
        try:
            validate_potential_response_settings(settings, review)
            self._verify_potential_current_files(
                state,
                result=result,
                require_final_sources=require_final_sources,
            )
            current = build_c_references(result)
        except CancelledError:
            raise
        except (OSError, TypeError, ValueError):
            self._invalidate_potential_evidence()
            raise
        if (
            receipt.result_sha256 != result_ref.sha256
            or receipt.evidence_sha256 != evidence_ref.sha256
            or current.result_ref.sha256 != result_ref.sha256
            or current.evidence_ref.sha256 != evidence_ref.sha256
        ):
            self._invalidate_potential_evidence()
            raise ValueError(
                "The Stage2 receipt is not bound to the current C result."
            )
        return current, receipt

    def clear_potential_figure_review(self) -> None:
        """Retire only final C approval and its export marker."""
        self._guard()
        self._mark_worker_task("potential_response")
        self._retire_potential_figure_review()
        self._changed("Reviewed potential-response figure approval cleared.")

    def approve_potential_figure_review(
        self,
        destination: str | Path,
        *,
        reviewer: str | None = None,
        reviewed_at: str | None = None,
    ) -> ReviewedFigureApprovalReceipt:
        """Approve exact prepared C figure/data bytes and one destination."""
        self._guard()
        if self.busy or hasattr(self._local, "state"):
            raise ValueError(
                "Figure approval is allowed only on the published idle state."
            )
        if current_thread() is not self._owner_thread:
            raise ValueError(
                "Figure approval requires the workflow owner thread."
            )
        self._mark_worker_task("potential_response")
        state = self._published
        prepared = state.potential_prepared_figure
        data = state.potential_prepared_data
        if prepared is None or data is None:
            raise ValueError(
                "Prepare the current potential-response figure before approval."
            )
        if data.prepared is not prepared:
            raise ValueError(
                "Prepared C data is not bound to the current figure."
            )
        references, result_review = self._current_potential_review_context(
            require_final_sources=True,
        )
        if (
            prepared.result_sha256 != references.result_ref.sha256
            or prepared.evidence_sha256 != references.evidence_ref.sha256
        ):
            self._invalidate_potential_evidence()
            raise ValueError("Prepared C figure bindings are stale.")
        try:
            canonical_destination = self.validate_reviewed_potential_destination(
                destination,
            )
        except _SourceScopeError:
            self._invalidate_potential_evidence()
            raise
        receipt = ReviewedFigureApprovalReceipt(
            schema_version="sers-reviewed-figure-approval/v1",
            domain="C",
            result_sha256=prepared.result_sha256,
            evidence_sha256=prepared.evidence_sha256,
            result_review_sha256=canonical_sha256(
                result_review.to_dict()
            ),
            prepared_sha256=prepared.prepared_sha256,
            data_sha256=data.csv_sha256,
            destination=str(canonical_destination),
            reviewer=reviewer,
            reviewed_at=reviewed_at,
        )
        self._revoke_potential_figure_authority()
        state.potential_figure_review = receipt
        self._potential_figure_authority = _ReviewedFigureAuthority(
            self._approval_owner,
            "C",
            receipt,
            self._potential_figure_authority_epoch,
        )
        state.potential_reviewed_export = None
        self._changed(
            "Reviewed potential-response figure, data and destination approved."
        )
        return receipt

    def _require_potential_figure_approval(
        self,
        destination: str | Path,
    ) -> tuple[
        PreparedPotentialFigure,
        PreparedPotentialFigureData,
        ReviewedFigureApprovalReceipt,
        Path,
    ]:
        state = self._state
        prepared = state.potential_prepared_figure
        data = state.potential_prepared_data
        receipt = state.potential_figure_review
        authority = self._potential_figure_authority
        if prepared is None or data is None or receipt is None:
            raise ValueError(
                "Current reviewed potential-response figure approval is required."
            )
        if (
            authority is None
            or authority.owner is not self._approval_owner
            or authority.domain != "C"
            or authority.receipt is not receipt
            or authority.epoch != self._potential_figure_authority_epoch
        ):
            raise ValueError("A live figure approval is required.")
        if data.prepared is not prepared:
            raise ValueError(
                "Prepared C data is not bound to the current figure."
            )
        references, result_review = self._current_potential_review_context(
            require_final_sources=True,
        )
        expected = {
            "result_sha256": references.result_ref.sha256,
            "evidence_sha256": references.evidence_ref.sha256,
            "result_review_sha256": canonical_sha256(
                result_review.to_dict()
            ),
            "prepared_sha256": prepared.prepared_sha256,
            "data_sha256": data.csv_sha256,
        }
        if any(
            getattr(receipt, name) != value
            for name, value in expected.items()
        ):
            self._invalidate_potential_evidence()
            raise ValueError("The reviewed C figure approval is stale.")
        try:
            canonical_destination = self.validate_reviewed_potential_destination(
                destination,
            )
        except _SourceScopeError:
            self._invalidate_potential_evidence()
            raise
        if receipt.destination != str(canonical_destination):
            raise ValueError(
                "The destination does not match the approved destination."
            )
        return prepared, data, receipt, canonical_destination

    def export_reviewed_potential_package(
        self,
        destination: str | Path,
    ) -> Path:
        """Atomically publish exact approved C bytes without fitting or rendering."""
        self._guard()
        self._mark_worker_task("potential_response")
        prepared, data, receipt, output = (
            self._require_potential_figure_approval(destination)
        )

        def before_commit() -> None:
            self._check_cancel()
            self._require_potential_figure_approval(output)

        from .potential_response_reporting import (
            save_reviewed_potential_response_package,
        )

        manifest = save_reviewed_potential_response_package(
            prepared,
            data,
            receipt.to_dict(),
            output,
            cancel_check=self._check_cancel,
            before_commit=before_commit,
        )
        manifest_path = Path(manifest)
        self._state.potential_reviewed_export = manifest_path
        if hasattr(self._local, "state"):
            self._local.reviewed_export_commit = _ReviewedExportCommit(
                "C",
                manifest_path,
            )
        self._changed(
            f"Reviewed potential-response package saved: {manifest_path}"
        )
        return manifest_path

    def _run_potential_response_result(self) -> PotentialResponseResult:
        """Run the existing reviewed solver without publishing its result."""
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
        except OSError:
            self._invalidate_potential_evidence()
            raise
        except ValueError as error:
            if "stale" in str(error).casefold() or "changed" in str(error).casefold():
                self._invalidate_potential_evidence()
            raise
        self._check_cancel()
        return result

    def run_potential_response(self) -> PotentialResponseResult:
        """Fit reviewed native records only after explicit bands and hash confirmation."""
        self._guard()
        self._mark_worker_task("potential_response")
        result = self._run_potential_response_result()
        self._state.potential_result = result
        self._state.potential_result_approval_identity = (
            self._potential_approval_identity()
            if isinstance(self._state.potential_settings, PotentialResponseSettings)
            and self.potential_approved
            else None
        )
        self._retire_potential_result_review()
        self._state.potential_last_export = None
        status = result.to_payload().get("status", "complete")
        self._changed(f"Potential-response run {status}; observed profile remains uncalibrated.")
        return result

    def run_potential_response_for_review(self) -> PotentialResponseResult:
        """Run an approved C analysis and publish immutable refs with its result."""
        self._guard()
        self._mark_worker_task("potential_response")
        if not self.potential_approved:
            raise ValueError("Approve the current potential-response inputs before running.")
        result = self._run_potential_response_result()
        self._retire_potential_result_review()
        self._state.potential_last_export = None
        self._state.potential_result = result
        self._state.potential_result_approval_identity = self._potential_approval_identity()
        self._capture_potential_result_review()
        self._check_cancel()
        self._state.potential_last_export = None
        status = result.to_payload().get("status", "complete")
        self._changed(f"Potential-response review run {status}; immutable references ready.")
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
                self._retire_potential_result_review()
                self._state.potential_result_approval_identity = None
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
        self._retire_potential_result_review()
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
        from .models import evaluate_component
        from .reporting import staged_fit_payload

        x_roi = np.asarray(fit.x_roi if fit.x_roi is not None else (), dtype=float)
        fitted = np.asarray(fit.fitted_y if fit.fitted_y is not None else (), dtype=float)
        observed = np.asarray(fit.y_roi if fit.y_roi is not None else (), dtype=float)
        component_curves = [
            evaluate_component(x_roi, component, fit.model_family)
            for component in fit.components
        ]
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
                self._invalidate_result()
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
        active = plan if plan is not None else controller.draft
        background = (
            self._state.background
            if (active.lifecycle == "needs_discovery" and self._state.background_config == config
                and self._state.background_cohort_id == self._state.native_cohort_id)
            else None
        )
        fit_options: dict[str, Any] = {
            name: value for name, value in self._state.fit_options.items()
            if value != _WIRE_BASELINE_FIT_OPTIONS[name]
        }
        runner = (
            getattr(self._local, "assessment_runner", None) if assessment_only else None
        ) or run_analysis_on_records
        return runner(
            self.records, config, active,
            assessment_only=assessment_only, cancel_check=self._check_cancel,
            progress_callback=self._progress,
            input_admission=self.native_admission, discovery_background=background,
            **fit_options,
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

    def load_native_records(self, *, sif_options: SIFOptions | None = None) -> AdmissionResult:
        """Load a complete native admission ledger without candidate discovery."""
        controller = self._require_controller()
        self._check_cancel()
        if Path(self._state.source).is_file():
            self._progress("load", 0, 1)
            record = load_spectral_record(self._state.source)
            self._check_cancel()
            self._progress("load", 1, 1)
            entry = AdmissionEntry(self._state.source, record=record)
            admission = AdmissionResult((self._state.source,), (entry,), ())
        else:
            conversion = {} if sif_options is None else {"sif_options": sif_options}
            admission = load_spectral_data(
                self._state.source, cancel_check=self._check_cancel, progress_callback=self._progress, **conversion
            )
        try:
            self._state.a_source_admission = self._capture_admitted_scope(
                self._state.a_source_admission,
                tuple(record.filepath for record in admission.records),
                label="A",
            )
        except (OSError, ValueError):
            self._invalidate_a_evidence()
            raise
        controller.invalidate_for_source_change((self._state.source,))
        self._state.native_admission = admission
        self._state.native_exclusions_acknowledged = False
        self._state.native_cohort_id = None
        self._state.native_range_status = NativeRangeStatus("awaiting_selection")
        self._state.records = []
        self._state.full_candidates = None
        self._state.background = None
        self._state.background_cohort_id = None
        self._state.background_config = None
        self._state.warnings = tuple(
            f"{item.filepath}: {item.reason}" for item in admission.skipped
        )
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed(f"Loaded admission ledger for {len(admission.discovered)} native files.")
        return admission

    @staticmethod
    def _native_range_status(
        records: Sequence[SpectralRecord], controller: StagedExplorerController,
    ) -> NativeRangeStatus:
        low, high = controller.draft.acquisition_profile.region_search.search_range_cm1
        try:
            shared_low, shared_high = common_record_domain(list(records))
        except ValueError as error:
            if str(error) != "Spectral records do not share a common full-spectrum domain.":
                raise
            shared_low = max(float(np.min(record.wavenumbers)) for record in records)
            shared_high = min(float(np.max(record.wavenumbers)) for record in records)
            return NativeRangeStatus("no_common_coverage", low, high, shared_low, shared_high)
        code = "ready" if (math.isfinite(low) and math.isfinite(high)
                           and shared_low <= low < high <= shared_high) else "manual_outside_coverage"
        return NativeRangeStatus(code, low, high, shared_low, shared_high)

    def _automatic_native_range_status(
        self, records: Sequence[SpectralRecord], controller: StagedExplorerController,
    ) -> NativeRangeStatus:
        coverage = tuple(
            (record.filepath, float(np.min(record.wavenumbers)), float(np.max(record.wavenumbers)))
            for record in records
        )
        envelope = (min(row[1] for row in coverage), max(row[2] for row in coverage))
        interval = (max(row[1] for row in coverage), min(row[2] for row in coverage))
        narrowed = interval != envelope
        shared_low, shared_high = interval
        if math.isfinite(shared_low) and math.isfinite(shared_high) and shared_low < shared_high:
            interval = common_record_domain(list(records))
        else:
            return NativeRangeStatus(
                "no_common_coverage", shared_low=shared_low, shared_high=shared_high,
                envelope=envelope, interval=interval, narrowed=narrowed,
                per_record_coverage=coverage,
            )
        # Bind the proposal to the current processing settings, not to the
        # placeholder bounds (or the range-dependent profile ID).
        profile = controller.draft.acquisition_profile
        search_settings = asdict(profile.region_search)
        search_settings.pop("search_range_cm1")
        search_settings.pop("fallback_region_cm1")
        provenance = dict(controller.draft.preprocessing_provenance)
        digest = canonical_sha256({
            "source": self._state.source,
            "selected_record_ids": [row[0] for row in coverage],
            "envelope": envelope,
            "interval": interval,
            "processing_settings": {
                "discovery": asdict(profile.discovery),
                "region_search": search_settings,
                "preprocessing": {
                    key: provenance[key] for key in (
                        "normalization", "despike", "endpoint_leveling", "fitting"
                    ) if key in provenance
                },
            },
        }) if narrowed else None
        return NativeRangeStatus(
            "confirmation_required" if narrowed else "ready",
            shared_low=shared_low, shared_high=shared_high,
            envelope=envelope, interval=interval, narrowed=narrowed,
            per_record_coverage=coverage, proposal_digest=digest,
        )

    def _apply_native_range(self, status: NativeRangeStatus) -> None:
        controller = self._require_controller()
        assert status.interval is not None and status.envelope is not None
        profile = controller.draft.acquisition_profile
        interval = status.interval
        updated = derive_acquisition_profile(
            profile,
            region_search=replace(
                profile.region_search,
                search_range_cm1=interval, fallback_region_cm1=interval,
            ),
        )
        controller._publish(build_analysis_plan_draft(
            lifecycle="needs_discovery", acquisition_profile=updated,
            preprocessing_provenance=dict(controller.draft.preprocessing_provenance),
        ))
        controller.invalidate_for_source_change((self._state.source,))
        provenance = dict(controller.draft.preprocessing_provenance)
        provenance["search_range_review"] = {
            "schema": "cohort-search-range/v1",
            "mode": "automatic",
            "envelope": status.envelope,
            "interval": interval,
            "narrowed": status.narrowed,
            "proposal_digest": status.proposal_digest,
            "confirmed": True,
        }
        controller._publish(build_analysis_plan_draft(
            lifecycle="needs_discovery", acquisition_profile=updated,
            preprocessing_provenance=provenance,
        ))
        self._state.config = _analysis_config(
            self._state.source, updated, source_kind=controller.profile_source_kind,
            provenance=controller.draft.preprocessing_provenance,
        )
        self._state.native_range_status = replace(
            status, code="ready", requested_low=interval[0], requested_high=interval[1],
        )

    def confirm_native_range(self, proposal_digest: str) -> None:
        """Apply only the current selected cohort's exact narrowing proposal."""
        self._guard()
        status = self._state.native_range_status
        if (not self._state.auto_range or status.code != "confirmation_required"
                or not isinstance(proposal_digest, str)
                or status.proposal_digest != proposal_digest
                or self._automatic_native_range_status(
                    self._state.records, self._require_controller(),
                ) != status):
            raise ValueError("Automatic search range proposal is absent or stale.")
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._state.full_candidates = None
        self._state.background = None
        self._state.background_cohort_id = None
        self._state.background_config = None
        self._apply_native_range(status)
        self._changed("Selected cohort's automatic search range confirmed.")

    def _preflight_native_range(self, controller: StagedExplorerController) -> None:
        status = (self._state.native_range_status if self._state.auto_range
                  else self._native_range_status(self._state.records, controller))
        if status.code == "ready":
            return
        if self._state.auto_range:
            raise ValueError(f"Automatic search range is not ready: {status.code}.")
        raise ValueError(
            f"Requested candidate window {status.requested_low:g}-{status.requested_high:g} cm^-1 "
            f"is outside shared native coverage {status.shared_low:g}-{status.shared_high:g} cm^-1"
            + (" (no common coverage)." if status.code == "no_common_coverage" else ".")
        )

    def select_native_cohort(
        self,
        cohort_id: str,
        *,
        acknowledge_exclusions: bool = False,
        member_paths: tuple[str, ...] | None = None,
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
        if member_paths is not None:
            requested = set(member_paths)
            if (
                not requested
                or len(requested) != len(member_paths)
                or not requested <= {record.filepath for record in selected}
            ):
                raise ValueError("Select unique admitted members of the chosen native cohort.")
            selected = tuple(record for record in selected if record.filepath in requested)
        range_status = (self._automatic_native_range_status(selected, controller)
                        if self._state.auto_range else self._native_range_status(selected, controller))
        controller.invalidate_for_source_change((self._state.source,))
        self._state.native_exclusions_acknowledged = bool(
            admission.skipped and acknowledge_exclusions
        )
        self._state.native_cohort_id = selected_id
        self._state.native_range_status = range_status
        self._state.records = list(selected)
        self._state.full_candidates = None
        self._state.background = None
        self._state.background_cohort_id = None
        self._state.background_config = None
        self._state.warnings = partial_parse_warnings(selected)
        self._invalidate_result()
        self._invalidate_cpa_batch()
        if self._state.auto_range and range_status.code == "ready":
            self._apply_native_range(range_status)
        self._changed(f"Selected {len(selected)} native spectra from one cohort.")
        return selected

    def initialize_joint_from_confirmed_a(self) -> Mapping[str, Any]:
        """Opt in to C using exactly the A-admitted raw cohort and C's raw review."""
        self._guard()
        self._mark_worker_task("potential_response")
        state = self._state
        if not isinstance(state.result, AnalysisResult) or state.result.plan is None:
            raise ValueError("A resolved A result is required before optional joint fitting.")
        self._current_a_references()
        binding = self._joint_a_identity(state)
        if binding is None:
            raise ValueError("The confirmed A result, cohort and raw records differ.")
        raw = tuple(state.result.raw_records)
        from .potential_response_inputs import load_potential_response_records

        try:
            strict = load_potential_response_records(state.source, cancel_check=self._check_cancel)
        except (InputAdmissionError, OSError, ValueError) as error:
            raise InclusionMismatchError(
                "inclusion_mismatch: C strict raw admission differs from A's acknowledged intake."
            ) from error
        selected = tuple(record for record in strict if summary_cohort_id(record) == state.native_cohort_id)
        expected = tuple((record.filepath, native_record_content_sha256(record)) for record in raw)
        actual = tuple((record.filepath, native_record_content_sha256(record)) for record in selected)
        if actual != expected:
            raise InclusionMismatchError(
                "inclusion_mismatch: C strict loader selected a different A-admitted raw cohort."
            )
        if not selected:
            raise InclusionMismatchError("inclusion_mismatch: C has no matching A-admitted raw cohort.")
        scope = self._capture_admitted_scope(
            state.a_source_admission, tuple(record.filepath for record in raw), label="potential-response",
        )
        low = max(float(min(record.wavenumbers)) for record in raw)
        high = min(float(max(record.wavenumbers)) for record in raw)
        if low >= high:
            raise ValueError("The A raw cohort has no common C review window.")
        bounds = (low, high)
        review = review_potential_response_records(raw, window_cm1=bounds, cancel_check=self._check_cancel)
        self._check_cancel()
        reviewed = review.get("candidate_set", {})
        candidate_ids = {
            item["candidate_id"] for item in reviewed.get("candidates", ())
            if isinstance(item, Mapping) and isinstance(item.get("candidate_id"), str)
        } if isinstance(reviewed, Mapping) else set()
        proposals = []
        used_ids: set[str] = set()
        for region, decision in zip(
            state.result.plan.selected_regions, state.result.plan.final_decisions, strict=True,
        ):
            rows = []
            for index in range(decision.choice.component_count):
                original = region.candidate_ids[index] if index < len(region.candidate_ids) else None
                automatic = original in candidate_ids and original not in used_ids
                candidate_id = original if automatic else f"{region.region_id}-component-{index + 1}"
                if not automatic:
                    suffix = 2
                    while candidate_id in used_ids or candidate_id in candidate_ids:
                        candidate_id = f"{region.region_id}-component-{index + 1}-{suffix}"
                        suffix += 1
                used_ids.add(candidate_id)
                rows.append(JointRoleProposal(
                    region.region_id, index, f"{region.region_id}_component_{index + 1}",
                    candidate_id, region.bounds_cm1,
                    "automatic" if automatic else "manual",
                ))
            proposals.append(JointRegionProposal(
                region.region_id, region.region_id, region.bounds_cm1, tuple(rows),
            ))
        self._retire_potential_result_review()
        state.potential_source = state.source
        state.potential_source_admission = scope
        state.potential_metadata = {}
        state.potential_ancillary_bindings = ()
        state.potential_ancillary_admissions = ()
        state.potential_window_cm1 = bounds
        state.potential_intake_records = raw
        state.potential_experiment_id = state.native_cohort_id
        state.potential_records = raw
        state.potential_review = deepcopy(dict(review))
        state.potential_settings = None
        state.potential_result = None
        state.potential_result_approval_identity = None
        state.potential_approval_identity = None
        state.potential_last_export = None
        state.potential_warnings = ()
        state.joint_a_binding = binding
        state.joint_role_proposals = tuple(proposals)
        self._changed("C native review prepared from the confirmed A raw cohort; confirm component roles.")
        return state.potential_review

    def prepare_background_view(self) -> DiscoveryBackground:
        """Publish the selected cohort's corrected evidence without discovery."""
        controller = self._require_controller()
        state = self._state
        if state.config is None or state.native_cohort_id is None or not state.records:
            raise ValueError("Select a native cohort before preparing its background view.")
        self._preflight_native_range(controller)
        self._check_cancel()
        config = _analysis_config(
            state.source, controller.draft.acquisition_profile,
            source_kind=controller.profile_source_kind,
            provenance=controller.draft.preprocessing_provenance,
        )
        digests = record_content_digests(state.records)
        background = state.background
        if (background is not None and background.profile_sha256 == config.acquisition_profile_sha256
                and background.record_digests == digests
                and state.background_cohort_id == state.native_cohort_id
                and state.background_config == config):
            return background
        prepared = prepare_discovery_background(
            state.records, config, cancel_check=self._check_cancel, progress_callback=self._progress,
        )
        self._check_cancel()
        state.config = config
        state.background = prepared
        state.background_config = config
        state.background_cohort_id = state.native_cohort_id
        self._changed("Selected native background view prepared.")
        return prepared

    def discover(self):
        controller = self._require_controller()
        self._check_cancel()
        if self._state.native_admission is None:
            self.load_native_records()
        admission = self._state.native_admission
        if admission is None:
            raise RuntimeError("Native admission was not retained.")
        if self._state.native_cohort_id is None:
            if self._state.auto_range:
                raise ValueError("Select a native cohort before resolving its automatic search range.")
            self.select_native_cohort("")
        admission.require_complete(
            acknowledged=self.native_exclusions_acknowledged
        )
        self._preflight_native_range(controller)
        self._retire_joint()
        warnings = partial_parse_warnings(self._state.records)
        self.prepare_background_view()
        controller.preview((self._state.source,))
        self._invalidate_cpa_batch()
        self._state.warnings = warnings + controller.draft.candidates.warnings
        self._invalidate_result()
        self._changed(f"Discovered candidates in {len(self.records)} native spectra.")
        return self.draft

    def _invalidate_result(self) -> None:
        self._retire_joint()
        self._state.adaptive_peak_search_results = {}
        self._state.result = None
        self._state.random_refit_prior = None
        self._state.random_refit_receipt = None
        self._state.publication_package = None
        self._state.last_export = None
        self._retire_a_result_review()

    def _invalidate_cpa_batch(self) -> None:
        self._state.cpa_batch = CPABatchContext()
        if hasattr(self._local, "state"):
            self._local.cpa_batch_invalidated = True

    def _clear_extra_search(self) -> None:
        self._state.extra_search_prior = None
        self._state.extra_search_comparison = None

    def select_candidates(self, ids: tuple[str, ...], merge: bool = False):
        controller = self._require_controller()
        controller.select_regions(candidate_ids=() if merge else tuple(ids),
                                  merged_candidate_groups=(tuple(ids),) if merge else ())
        self._clear_extra_search()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Regions selected; fit the candidate models next.")
        return self.draft

    def select_all_candidates(self):
        """Replace the regions with every candidate; close candidates share a multi-peak region."""
        draft = self.draft
        candidates = None if draft is None else draft.candidates
        if draft is None or candidates is None:
            raise ValueError("Discover candidates before selecting fitting regions.")
        groups = group_candidates_for_regions(
            draft.acquisition_profile, candidates.candidates, candidates.search_range_cm1,
        )
        if not groups:
            raise ValueError("No peak candidate was found to make regions from.")
        controller = self._require_controller()
        controller.select_regions(merged_candidate_groups=groups)
        self._clear_extra_search()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Regions selected; fit the candidate models next.")
        return self.draft

    def _retained_regions(self) -> tuple[SelectedRegion, ...]:
        return self.draft.selected_regions if self.draft.lifecycle == "regions_selected" else ()

    @staticmethod
    def _next_region_id(regions: tuple[SelectedRegion, ...], offset: int = 0) -> str:
        used = {region.region_id for region in regions}
        number = 1
        while f"region-{number}" in used:
            number += 1
        number += offset
        while f"region-{number}" in used:
            number += 1
        return f"region-{number}"

    def _materialize_region_proposal(
        self, proposal: RegionProposal, retained: tuple[SelectedRegion, ...],
    ) -> tuple[tuple[SelectedRegion, ...], CandidateSet, dict[str, object] | None]:
        draft = self.draft
        candidates = (self._state.full_candidates or draft.candidates) if proposal.kind == "padded" else draft.candidates
        if candidates is None:
            raise ValueError("Discover candidates before selecting fitting regions.")
        provenance = None
        if proposal.kind == "padded":
            region, audit = padded_peak_region(
                candidates, proposal.candidate_ids, padding_cm1=(
                    proposal.padding_cm1 if proposal.padding_cm1 is not None else 200.0
                ),
            )
            existing = dict(draft.preprocessing_provenance).get("fit_window_review")
            history = [] if existing is None else (
                [existing] if isinstance(existing, Mapping) else list(existing)
            )
            provenance = dict(draft.preprocessing_provenance)
            provenance["fit_window_review"] = [*history, audit]
            return (replace(region, region_id=self._next_region_id(retained)),), candidates, provenance
        if proposal.kind == "manual":
            if proposal.bounds_cm1 is None:
                raise ValueError("Manual region bounds are required.")
            try:
                low, high = (float(value) for value in proposal.bounds_cm1)
            except (TypeError, ValueError) as error:
                raise ValueError("Manual region bounds must be two finite numbers.") from error
            return (SelectedRegion(
                self._next_region_id(retained), (low, high), (), "manual",
                "Analyst-defined manual region.",
            ),), candidates, provenance
        if proposal.kind != "candidates":
            raise ValueError("Unknown region proposal kind.")
        catalogue = {item.candidate_id: item for item in candidates.candidates}
        ids = proposal.candidate_ids
        if not ids or set(ids) - catalogue.keys():
            raise ValueError("Select known candidate IDs before adding a region.")
        groups = (ids,) if proposal.merge else tuple((candidate_id,) for candidate_id in ids)
        regions = tuple(
            SelectedRegion(
                self._next_region_id(retained, index),
                candidate_region_bounds(
                    draft.acquisition_profile,
                    tuple(catalogue[key] for key in group), candidates.search_range_cm1,
                ),
                group, "automatic", "Analyst selected candidate region.",
            )
            for index, group in enumerate(groups)
        )
        return regions, candidates, provenance

    def preview_region_proposal(
        self, proposal: RegionProposal, *, replace_existing: bool = False,
    ) -> RegionPreview | None:
        """The regions a proposal would select, and why it would be refused.

        Read-only: it runs the materialization and guards of the additive
        actions (or, with ``replace_existing``, of ``select_candidates``) and
        publishes nothing. A replacement publishes the same region identities,
        bounds and members with the controller's own rationale wording.
        ``None`` while busy or before a published draft can take regions.
        """
        draft = self.draft
        if self.busy or draft is None or draft.lifecycle not in {"discovered", "regions_selected"}:
            return None
        retained = () if replace_existing else self._retained_regions()
        try:
            proposed, candidates, _provenance = self._materialize_region_proposal(proposal, retained)
        except ValueError as error:
            return RegionPreview(retained, (), error=str(error))
        try:
            validate_proposed_regions(proposed, candidates)
            assert_region_selection_allowed(
                retained, proposed, candidates=candidates.candidates, proposal=proposal,
            )
        except RegionSelectionConflict as conflict:
            return RegionPreview(retained, proposed, conflict=conflict)
        except ValueError as error:
            return RegionPreview(retained, proposed, error=str(error))
        return RegionPreview(retained, proposed)

    def _add_proposal(self, proposal: RegionProposal):
        controller = self._require_controller()
        retained = self._retained_regions()
        proposed, candidates, provenance = self._materialize_region_proposal(proposal, retained)
        controller.select_selected_regions(
            proposed, retained=retained, candidates=candidates,
            provenance=provenance, proposal=proposal,
        )
        self._clear_extra_search()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Regions selected; fit the candidate models next.")
        return self.draft

    def add_candidate_regions(self, ids: tuple[str, ...], merge: bool = False):
        return self._add_proposal(RegionProposal("candidates", tuple(ids), merge=merge))

    def select_manual_region(self, low: float, high: float):
        return self._add_proposal(RegionProposal("manual", bounds_cm1=(low, high)))

    def preview_region_alignment(
        self, changes: Sequence[RegionExpansion],
    ) -> AnalysisPlanDraft:
        """Validate an expansion without changing published analysis state."""
        self._guard()
        if self.draft is None:
            raise ValueError("Select fitting regions before aligning their bounds.")
        domain = common_record_domain(list(self.records)) if self.records else None
        return expanded_region_draft(self.draft, changes, native_domain=domain)

    def align_regions(
        self, changes: Sequence[RegionExpansion], *, expected_plan_sha256: str,
    ) -> AnalysisPlanDraft:
        """Publish expanded native fit domains and require a fresh assessment."""
        controller = self._require_controller()
        if controller.draft.content_sha256 != expected_plan_sha256:
            raise ValueError("Region alignment is stale; review the current plan again.")
        draft = self.preview_region_alignment(changes)
        if draft is controller.draft:
            return draft
        controller._publish(draft)
        self._clear_extra_search()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Fitting regions aligned; reassess models and refit before comparing results.")
        return self.draft

    def remove_region(self, region_id: str):
        controller = self._require_controller()
        controller.remove_selected_region(region_id)
        self._clear_extra_search()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Region removed; assess the remaining regions next.")
        return self.draft

    def select_padded_candidates(self, ids: tuple[str, ...], padding_cm1: float = 200.0):
        """Prepare an additive broad native region and retain its review history."""
        return self._add_proposal(RegionProposal(
            "padded", tuple(ids), padding_cm1=padding_cm1,
        ))

    def merge_overlapping_region(self, proposal: RegionProposal):
        """Merge the current proposal's entire closed-interval connected component."""
        controller = self._require_controller()
        retained = self._retained_regions()
        proposed, candidates, provenance = self._materialize_region_proposal(proposal, retained)
        try:
            assert_region_selection_allowed(
                retained, proposed, candidates=candidates.candidates, proposal=proposal,
            )
        except RegionSelectionConflict as conflict:
            if conflict.reason_code != "overlap":
                raise
        else:
            raise ValueError("The current region proposal has no overlap to merge.")
        nodes = (*retained, *proposed)
        components: list[set[int]] = []
        pending = set(range(len(nodes)))
        while pending:
            component = {min(pending)}
            pending -= component
            while True:
                neighbors = {
                    index for index in pending
                    if any(
                        nodes[index].bounds_cm1[0] <= nodes[member].bounds_cm1[1]
                        and nodes[member].bounds_cm1[0] <= nodes[index].bounds_cm1[1]
                        for member in component
                    )
                }
                if not neighbors:
                    break
                component.update(neighbors)
                pending.difference_update(neighbors)
            components.append(component)
        ordered: list[tuple[int, SelectedRegion]] = []
        for component in components:
            members = tuple(nodes[index] for index in sorted(component))
            if len(component) == 1:
                region = members[0]
            else:
                explicit = {candidate_id for item in members for candidate_id in item.candidate_ids}
                ids = tuple(item.candidate_id for item in candidates.candidates if item.candidate_id in explicit)
                earliest = next((nodes[index] for index in sorted(component) if index < len(retained)), members[0])
                region = SelectedRegion(
                    earliest.region_id,
                    (min(item.bounds_cm1[0] for item in members),
                     max(item.bounds_cm1[1] for item in members)),
                    ids, "automatic" if ids else "manual", "Analyst merged overlapping regions.",
                )
            ordered.append((min(component), region))
        result = tuple(region for _, region in sorted(ordered))
        assert_region_selection_allowed((), result, candidates=candidates.candidates, proposal=proposal)
        controller.select_selected_regions(result, candidates=candidates, provenance=provenance)
        self._clear_extra_search()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Overlapping regions merged; assess models next.")
        return self.draft

    def assess(self, *, runner: Callable[..., AnalysisResult] | None = None):
        controller = self._require_controller()
        self._clear_extra_search()
        self._retire_joint()
        previous_runner = getattr(self._local, "assessment_runner", None)
        self._local.assessment_runner = runner
        try:
            controller.assess((self._state.source,))
        finally:
            self._local.assessment_runner = previous_runner
        self._invalidate_cpa_batch()
        self._invalidate_result()
        self._state.result = controller.result
        if any(item.assessment_operation == "peak_selection_required" for item in self.draft.recommendations):
            self._changed("Select one or more peak candidates before assessing models.")
        elif any(item.status == "fit_failed" for item in self.draft.recommendations):
            self._changed("No finite fit was found; select the region again.")
        elif any(item.status == "review_required_no_finite_aicc" for item in self.draft.recommendations):
            self._changed("No model has a finite AICc to recommend; review the fitted models directly.")
        else:
            self._changed("Assessment complete; confirm a fitted model for each region.")
        return self.draft

    def extra_search(self, factor: int = 2) -> AnalysisPlanDraft:
        """Reassess undecided regions with a larger recorded screening budget."""
        from .extra_search import compare_extra_search
        from .scenarios import analysis_plan_to_dict

        controller = self._require_controller()
        if isinstance(factor, bool) or not isinstance(factor, int) or factor < 2:
            raise ValueError("Extra-search factor must be an integer of at least 2.")
        prior = controller.draft
        if prior.lifecycle not in {"assessed", "awaiting_decisions"}:
            raise ValueError("Assess selected regions before running extra search.")
        if prior.partial_decisions:
            raise ValueError("Extra search requires a draft without partial decisions.")
        payload = analysis_plan_to_dict(prior)
        prior_plan_sha256 = canonical_sha256(payload)
        provenance_value = payload["preprocessing_provenance"]
        assert isinstance(provenance_value, dict)
        provenance = dict(provenance_value)
        fitting_value = provenance["fitting"]
        assert isinstance(fitting_value, dict)
        fitting = dict(fitting_value)
        prior_fit_attempts = fitting["assessment_fit_attempts"]
        prior_fit_maxfev = fitting["assessment_fit_maxfev"]
        assert isinstance(prior_fit_attempts, int)
        assert isinstance(prior_fit_maxfev, int)
        fitting.update({
            "assessment_fit_attempts": prior_fit_attempts * factor,
            "assessment_fit_maxfev": prior_fit_maxfev * factor,
        })
        provenance["fitting"] = fitting
        controller._publish(build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=prior.acquisition_profile,
            candidates=prior.candidates,
            suggested_regions=prior.suggested_regions,
            selected_regions=prior.selected_regions,
            preprocessing_provenance=provenance,
            schema_version=prior.schema_version,
        ))
        self.assess()
        new = controller.draft
        self._state.extra_search_prior = prior
        self._state.extra_search_comparison = compare_extra_search(
            prior, new, factor=factor, prior_plan_sha256=prior_plan_sha256,
            prior_fit_attempts=prior_fit_attempts, prior_fit_maxfev=prior_fit_maxfev,
        )
        self._changed(f"Extra search complete with {factor} times the prior assessment budget; review the comparison.")
        return new

    def decide(self, region_id: str, choice: ModelChoice):
        self._require_controller().decide(
            region_id, choice,
            # Recorded on FinalRegionDecision and hashed with the v2 plan.
            override_reason=(f"Analyst explicitly selected {choice.family}, "
                             f"{choice.component_count} component(s), from the fitted models."),
        )
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Model decision saved.")
        return self.draft

    def set_peak_names(self, region_id: str, names: tuple[str, ...]) -> AnalysisPlanDraft:
        """Annotate confirmed component slots before final fitting."""
        controller = self._require_controller()
        if controller.resolved_plan is not None or (
            self.result is not None and self.result.plan is not None
        ):
            raise ValueError("Set peak names before final analysis.")
        prior = controller.draft
        decision = next(
            (item for item in prior.partial_decisions if item.region_id == region_id),
            None,
        )
        if decision is None:
            raise ValueError("Confirm a model decision for the region before naming peaks.")
        named = replace(decision, peak_names=names)
        draft = build_analysis_plan_draft(
            lifecycle=prior.lifecycle,
            acquisition_profile=prior.acquisition_profile,
            candidates=prior.candidates,
            suggested_regions=prior.suggested_regions,
            selected_regions=prior.selected_regions,
            recommendations=prior.recommendations,
            partial_decisions=tuple(
                named if item.region_id == region_id else item
                for item in prior.partial_decisions
            ),
            preprocessing_provenance=prior.preprocessing_provenance,
            schema_version=prior.schema_version,
        )
        assessment_result = controller.result
        controller._publish(draft)
        if assessment_result is not None:
            controller.result = replace(assessment_result, draft=draft)
        if self._state.result is not None:
            self._state.result = replace(self._state.result, draft=draft)
        self._changed("Peak names saved.")
        return draft

    def accept_recommendations(self):
        controller = self._require_controller()
        draft = controller.draft
        if (can_accept_recommended_decisions(draft)
                and len(draft.partial_decisions) == len(draft.selected_regions)):
            return draft
        controller.accept_recommendations()
        self._invalidate_result()
        self._invalidate_cpa_batch()
        self._changed("Recommended model decisions saved.")
        return self.draft

    def run_final(self):
        controller = self._require_controller()
        self._retire_joint()
        plan = controller.promote()
        self._invalidate_cpa_batch()
        result = self._run_pipeline(plan)
        if result.plan is None or result.draft is not None:
            raise ValueError("Final analysis did not produce a resolved result.")
        self._invalidate_result()
        controller.result = self._state.result = result
        self._changed("Final analysis complete; results and publication figures are ready.")
        return result

    def _verify_adaptive_peak_sources(self, state: _WorkflowState) -> None:
        """Check admitted native bytes before computation and publication."""
        from .pipeline import _validate_staged_record_identity
        from .types import verify_record_admission_binding

        if state.controller is None or state.controller.draft.candidates is None:
            raise ValueError("Discover and select a current region before peak search.")
        _validate_staged_record_identity(state.records, state.controller.draft)
        admission = state.a_source_admission
        self._validate_source_admission(admission, label="A")
        assert admission is not None
        for record in state.records:
            self._check_cancel()
            verify_record_admission_binding(record)
            binding = record.admission_binding
            if binding is None:
                raise ValueError("Exploratory search requires admitted native records.")
            path = self._validate_admitted_file(admission, record.filepath, label="A")
            raw = path.read_bytes()
            if len(raw) != binding.raw_byte_length or sha256(raw).hexdigest() != binding.raw_bytes_sha256:
                raise ValueError(f"Raw source changed since discovery: {record.filepath}")

    def run_adaptive_peak_search(
        self, region_id: str, settings: AdaptivePeakSearchConfig,
    ) -> dict[str, object]:
        """Run a submitted exploratory search; only owner poll publishes it."""
        from .adaptive_peak_workflow import search_staged_region

        controller = self._require_controller()
        if not hasattr(self._local, "state"):
            raise ValueError("Start peak search through SessionWorkflow.start and publish through poll.")
        if not any(region.region_id == region_id for region in controller.draft.selected_regions):
            raise ValueError("Select a current region before exploratory peak search.")
        self._verify_adaptive_peak_sources(self._state)
        config = _analysis_config(
            self._state.source, controller.draft.acquisition_profile,
            source_kind=controller.profile_source_kind,
            provenance=controller.draft.preprocessing_provenance,
        )
        result = search_staged_region(
            list(self.records), config, controller.draft, region_id, settings,
            cancel_check=self._check_cancel,
            progress_callback=lambda current, total: self._progress("adaptive_peak_search", current, total),
        ).to_dict()
        self._check_cancel()
        self._verify_adaptive_peak_sources(self._state)
        # Replace the map rather than mutating the shallow worker snapshot.
        self._state.adaptive_peak_search_results = {
            **self._state.adaptive_peak_search_results, region_id: result,
        }
        self._changed("Exploratory peak search complete; ranking and suitability are separate.")
        return deepcopy(result)

    def retry_withheld(self) -> AnalysisResult:
        """Run one bounded retry on a worker; only owner ``poll`` may attach it."""
        from .random_refit import retry_withheld_matrices

        controller = self._require_controller()
        if not hasattr(self._local, "state"):
            raise ValueError("Start the retry through SessionWorkflow.start and publish through poll.")
        status = self.random_refit_status
        if not status["eligible"]:
            raise ValueError(f"Randomized retry unavailable: {status['reason']}.")
        original = self._verify_a_result_sources(self._state)
        assert original is not None and self.config is not None
        result, receipt = retry_withheld_matrices(
            original, self.config, seed=int(status["seed"]),
            cancel_check=self._check_cancel, progress_callback=self._progress,
        )
        self._check_cancel()
        self._verify_a_result_sources(self._state)
        if receipt["adopted"]:
            # These retirements belong to the proposed snapshot. Cancellation
            # or stale completion must retain the original reviews and caches.
            invalidated = self._local.potential_evidence_invalidated
            cpa_invalidated = self._local.cpa_batch_invalidated
            self._invalidate_result()
            self._invalidate_cpa_batch()
            self._local.potential_evidence_invalidated = invalidated
            self._local.cpa_batch_invalidated = cpa_invalidated
            controller.result = self._state.result = result
        self._state.random_refit_prior = original
        self._state.random_refit_receipt = receipt
        self._changed(
            "Randomized retry selected a lower native loss; permissions reassessed."
            if receipt["adopted"] else
            "Randomized retry found no lower native loss; original result retained."
        )
        return result

    def export_result(self, destination: str):
        from .reporting import write_report_manifest

        self._require_controller()
        if self.result is None or self.result.plan is None:
            raise ValueError("Run final analysis before exporting a resolved report.")
        if not str(destination).strip():
            raise ValueError("Provide an output directory.")
        admission = self._state.a_source_admission
        if admission is not None:
            current_root = self._validate_source_admission(admission, label="A")
        output = Path(destination).expanduser().resolve()
        if admission is not None and self._destination_in_intake(output, current_root, admission):
            raise ValueError("Report output must be outside the original intake.")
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
            potential_ancillary_admissions=tuple(
                self._published.potential_ancillary_admissions
            ),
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
            self._local.a_evidence_invalidated = False
            self._local.a_reference_failed = False
            self._local.cpa_batch_invalidated = False
            self._local.potential_export_commit = None
            self._local.reviewed_export_commit = None
            try:
                operation()
                commit = (
                    self._local.reviewed_export_commit
                    or self._local.potential_export_commit
                )
                if commit is None:
                    self._check_cancel()
                outcome = (self._local.state, self._local.message, None, commit)
            except CancelledError:
                commit = (
                    self._local.reviewed_export_commit
                    or self._local.potential_export_commit
                )
                if commit is None:
                    outcome = (None, "Operation cancelled; previous valid state retained.", None, None)
                else:
                    outcome = (self._local.state, self._local.message, None, commit)
            except Exception as error:
                commit = (
                    self._local.reviewed_export_commit
                    or self._local.potential_export_commit
                )
                outcome = (
                    self._local.state,
                    f"{label} failed.",
                    f"{type(error).__name__}: {error}",
                    commit,
                )
            task = self._local.task or "staged"
            invalidated = bool(self._local.potential_evidence_invalidated)
            a_invalidated = bool(self._local.a_evidence_invalidated)
            cpa_invalidated = bool(self._local.cpa_batch_invalidated)
            self._events.put((
                generation,
                "complete",
                _WorkerCompletion(
                    state=outcome[0],
                    message=outcome[1],
                    error=outcome[2],
                    commit=outcome[3],
                    task=task,
                    invalidated=invalidated,
                    a_invalidated=a_invalidated,
                    cpa_invalidated=cpa_invalidated,
                    a_reference_failed=bool(self._local.a_reference_failed),
                ),
            ))

        self._worker = Thread(target=run, daemon=True, name="sers-session-workflow")
        self._worker.start()

    def cancel(self) -> None:
        if self.busy:
            self._cancel.set()
            self.status = "Cancellation requested; waiting for the current operation to stop."
            self.revision += 1

    def _verify_published_references(
        self,
        candidate: _WorkflowState,
        *,
        invalidated: bool,
        a_invalidated: bool,
        cpa_invalidated: bool,
        stale_context: str,
    ) -> _WorkflowState:
        """Retire invalidated or source-stale C, A, and CPA references on ``poll``."""
        if invalidated:
            candidate = self._without_potential_evidence(candidate)
        if a_invalidated:
            candidate = self._without_a_evidence(candidate)
        try:
            if candidate.potential_result_ref is not None:
                self._verify_potential_current_files(
                    candidate,
                    result=candidate.potential_result,
                    require_final_sources=(
                        candidate.potential_figure_review is not None
                    ),
                )
        except (OSError, TypeError, ValueError):
            candidate = self._without_potential_evidence(candidate)
        try:
            if candidate.a_result_ref is not None:
                current_a = self._verify_a_result_current_state(candidate)
                if (
                    current_a.result_ref.sha256
                    != candidate.a_result_ref.sha256
                    or current_a.evidence_ref.sha256
                    != candidate.a_evidence_ref.sha256
                ):
                    raise ValueError(f"A references became stale {stale_context}.")
        except (OSError, TypeError, ValueError):
            candidate = self._without_a_evidence(candidate)
        if cpa_invalidated:
            candidate = replace(candidate, cpa_batch=CPABatchContext())
        return candidate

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
                completion: _WorkerCompletion = payload
                state = completion.state
                message = completion.message
                error = completion.error
                commit = completion.commit
                task = completion.task
                invalidated = completion.invalidated
                a_invalidated = completion.a_invalidated
                cpa_invalidated = completion.cpa_invalidated
                a_reference_failed = completion.a_reference_failed
                if self._cancel.is_set() and commit is None:
                    self._published = self._verify_published_references(
                        self._published,
                        invalidated=invalidated,
                        a_invalidated=a_invalidated,
                        cpa_invalidated=cpa_invalidated,
                        stale_context="after cancellation",
                    )
                    self.status = "Operation cancelled; previous valid state retained."
                    self.error = None
                elif commit is not None:
                    # Retain only the commit path. Never reattach a worker
                    # snapshot merely because publication already committed.
                    candidate = self._verify_published_references(
                        self._published,
                        invalidated=invalidated,
                        a_invalidated=a_invalidated,
                        cpa_invalidated=cpa_invalidated,
                        stale_context="after commit",
                    )
                    if isinstance(commit, _PotentialExportCommit):
                        candidate = replace(
                            candidate,
                            potential_last_export=commit.report_path,
                        )
                    elif commit.domain == "A":
                        candidate = replace(
                            candidate,
                            a_reviewed_export=commit.manifest_path,
                        )
                    else:
                        candidate = replace(
                            candidate,
                            potential_reviewed_export=commit.manifest_path,
                        )
                    self._published = candidate
                    self.status, self.error = message, error
                else:
                    potential_attach_error: OSError | ValueError | None = None
                    a_attach_error: OSError | ValueError | None = None
                    retry_attachment = (
                        state is not None and state.random_refit_receipt is not None
                        and state.random_refit_receipt is not self._published.random_refit_receipt
                    )
                    if state is not None:
                        try:
                            if state.potential_review is not None:
                                self._verify_potential_current_files(
                                    state,
                                    result=state.potential_result,
                                    require_final_sources=(
                                        state.potential_figure_review is not None
                                    ),
                                )
                        except (OSError, TypeError, ValueError) as caught_error:
                            potential_attach_error = caught_error
                        try:
                            if (
                                state.adaptive_peak_search_results
                                and state.adaptive_peak_search_results is not self._published.adaptive_peak_search_results
                            ):
                                self._verify_adaptive_peak_sources(state)
                            if retry_attachment:
                                if self._published.result is not state.random_refit_prior:
                                    raise ValueError("Retry parent result changed before attachment.")
                                self._verify_a_result_sources(state)
                            if state.a_result_ref is not None:
                                current_a = self._verify_a_result_current_state(
                                    state
                                )
                                if (
                                    current_a.result_ref.sha256
                                    != state.a_result_ref.sha256
                                    or current_a.evidence_ref.sha256
                                    != state.a_evidence_ref.sha256
                                ):
                                    raise ValueError(
                                        "A references became stale before attachment."
                                    )
                        except (OSError, TypeError, ValueError) as caught_error:
                            a_attach_error = caught_error

                    own_domain_stale = (
                        task == "potential_response"
                        and potential_attach_error is not None
                    ) or (
                        task == "staged"
                        and a_attach_error is not None
                    )
                    if error is None and state is not None and not own_domain_stale:
                        candidate = state
                        if invalidated or potential_attach_error is not None:
                            candidate = self._without_potential_evidence(
                                candidate
                            )
                        if a_invalidated or a_attach_error is not None:
                            candidate = self._without_a_evidence(candidate)
                        self._published = candidate
                    else:
                        candidate = self._published
                        if invalidated or potential_attach_error is not None:
                            candidate = self._without_potential_evidence(
                                candidate
                            )
                        if a_invalidated or a_attach_error is not None:
                            retained_result = candidate.result
                            candidate = self._without_a_evidence(candidate)
                            if retry_attachment and not a_invalidated:
                                # Keep the prior numerical result for comparison;
                                # source-stale reviewed authority is still retired.
                                candidate = replace(candidate, result=retained_result)
                        self._published = candidate

                    attach_error = potential_attach_error or a_attach_error
                    if attach_error is not None:
                        message = (
                            "Reviewed evidence became stale before attachment."
                        )
                        error = (
                            f"{type(attach_error).__name__}: {attach_error}"
                        )
                    if error is not None and cpa_invalidated:
                        self._published = replace(
                            self._published, cpa_batch=CPABatchContext()
                        )
                    self.status, self.error = message, error
                if a_reference_failed:
                    try:
                        self._verify_a_result_sources(self._published)
                    except (OSError, TypeError, ValueError):
                        self._published = self._without_a_evidence(self._published)
                    self._retire_a_result_review()
                self._sync_reviewed_authorities()
        if changed:
            self.revision += 1
        return changed

    def reset(self) -> None:
        self.cancel()
        self._generation += 1
        self._published = _WorkflowState()
        self._revoke_a_figure_authority()
        self._revoke_potential_figure_authority()
        self._potential_form_blocked = False
        self.status, self.error = "Workflow reset. Configure a source to begin again.", None
        self.revision += 1

    def close(self) -> None:
        self.reset()
        self._closed = True
        self.status = "Workflow closed."
