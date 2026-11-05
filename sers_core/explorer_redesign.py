from __future__ import annotations

from copy import copy
from concurrent.futures import CancelledError
from io import BytesIO
import asyncio
import base64
import hashlib
import queue
import threading
import html
import json
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Literal, Mapping

OperationProgress = Callable[[object], None]
NotebookOperation = Callable[[OperationProgress], object]

try:
    from IPython import get_ipython
except Exception:
    get_ipython = None


def build_comparison_table_html(
    rows: list[Mapping[str, object]],
    *,
    preset: str = "report",
    theme: str = "light",
) -> str:
    del preset, theme
    if not rows:
        return "<table></table>"
    columns = tuple(rows[0])
    header = "".join(f"<th>{html.escape(str(column))}</th>" for column in columns)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(row.get(column, '')))}</td>" for column in columns)
        + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def build_results_context_html(
    items: list[tuple[str, object]],
    *,
    preset: str = "report",
    theme: str = "light",
    export_summary: Mapping[str, object] | None = None,
) -> str:
    del preset, theme
    combined = list(items)
    if export_summary:
        combined.extend(export_summary.items())
    return "<div>" + "".join(
        f"<p><b>{html.escape(str(label))}</b>: {html.escape(str(value))}</p>"
        for label, value in combined
    ) + "</div>"


from .config import (
    AnalysisConfig,
    accept_recommended_decisions,
    acquisition_profile_sha256,
    assert_region_selection_allowed,
    RegionProposal,
    build_analysis_plan_draft,
    candidate_region_bounds,
    built_in_acquisition_profile,
    can_accept_recommended_decisions,
    derive_acquisition_profile,
    replace_migration_baseline,
    resolve_analysis_plan,
    validate_acquisition_profile,
    validate_analysis_plan_draft,
    validate_resolved_analysis_plan,
)
from .candidate_discovery import BaselineMethodEvidence, decode_baseline_execution
from .fit_status import descriptive_assessment_status
from .scenarios import ExplorerWorkspaceState, load_workspace_state
from .rejection_catalog import RejectionCategory, category_label, describe_rejection
from .ui_text import tr
from .workspace_ux import format_number_ko, format_rejection_ko, format_status_ko
from .types import (
    AcquisitionProfile,
    AnalysisPlanDraft,
    AnalysisResult,
    BaselineChallengeSpec,
    BaselineSpec,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    MANDATORY_GALLERY_FIGURE_NAMES,
    OPTIONAL_GALLERY_FIGURE_NAMES,
    PeakCandidate,
    ResolvedAnalysisPlan,
    SelectedRegion,
    WarningEvidence,
    _canonical_json_value,
    freeze_json_mapping,
)

ProfileSourceKind = Literal[
    "built_in",
    "file",
    "workspace",
    "cli_override",
    "ui_override",
]

_PROFILE_SOURCE_KINDS: tuple[ProfileSourceKind, ...] = (
    "built_in",
    "file",
    "workspace",
    "cli_override",
    "ui_override",
)


def _validated_profile_source_kind(value: str) -> ProfileSourceKind:
    if value not in _PROFILE_SOURCE_KINDS:
        allowed = ", ".join(_PROFILE_SOURCE_KINDS)
        raise ValueError(
            f"Invalid acquisition profile source kind {value!r}; expected one of: {allowed}."
        )
    return value  # type: ignore[return-value]


def _baseline_override(value: object) -> BaselineSpec:
    if isinstance(value, BaselineSpec):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("baseline override must be a BaselineSpec or mapping.")
    required = {
        "method",
        "parameters",
        "context_pad_cm1",
        "provider",
        "provider_version",
        "irregular_grid_policy",
    }
    unknown = set(value) - required
    missing = required - set(value)
    if unknown or missing:
        details = []
        if missing:
            details.append(f"missing {sorted(missing)!r}")
        if unknown:
            details.append(f"unknown {sorted(unknown)!r}")
        raise ValueError(f"baseline override is incomplete: {', '.join(details)}.")
    parameters = value["parameters"]
    if not isinstance(parameters, Mapping):
        raise ValueError("baseline override parameters must be a mapping.")
    try:
        return BaselineSpec(
            method=str(value["method"]),  # type: ignore[arg-type]
            parameters=freeze_json_mapping(parameters),
            context_pad_cm1=float(value["context_pad_cm1"]),
            provider=str(value["provider"]),  # type: ignore[arg-type]
            provider_version=str(value["provider_version"]),
            irregular_grid_policy=str(value["irregular_grid_policy"]),  # type: ignore[arg-type]
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"baseline override is invalid: {error}") from error


def _challenger_override(value: object) -> BaselineChallengeSpec:
    if isinstance(value, BaselineChallengeSpec):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(
            "challenger override must be a BaselineChallengeSpec or mapping."
        )
    required = {
        "enabled",
        "methods",
        "center_drift_cm1",
        "width_relative_drift",
        "count_mismatch_is_sensitive",
    }
    unknown = set(value) - required
    missing = required - set(value)
    if unknown or missing:
        details = []
        if missing:
            details.append(f"missing {sorted(missing)!r}")
        if unknown:
            details.append(f"unknown {sorted(unknown)!r}")
        raise ValueError(
            f"challenger override is incomplete: {', '.join(details)}."
        )
    methods = value["methods"]
    if isinstance(methods, (str, bytes)) or not isinstance(methods, (list, tuple)):
        raise ValueError("challenger override methods must be an array.")
    enabled = value["enabled"]
    count_sensitive = value["count_mismatch_is_sensitive"]
    if not isinstance(enabled, bool) or not isinstance(count_sensitive, bool):
        raise ValueError("challenger override boolean fields must be true or false.")
    try:
        return BaselineChallengeSpec(
            enabled=enabled,
            methods=tuple(str(method) for method in methods),  # type: ignore[arg-type]
            center_drift_cm1=float(value["center_drift_cm1"]),
            width_relative_drift=float(value["width_relative_drift"]),
            count_mismatch_is_sensitive=count_sensitive,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"challenger override is invalid: {error}") from error


def _manual_region_in_candidate_domain(
    candidates: CandidateSet,
    bounds: tuple[float, float],
) -> bool:
    domain_low, domain_high = candidates.search_range_cm1
    start, end = bounds
    return domain_low <= start and end <= domain_high


def validate_proposed_regions(
    proposed: tuple[SelectedRegion, ...], candidate_set: CandidateSet,
) -> None:
    """Refuse an empty proposal or manual bounds outside the candidate domain.

    The guarded selection and the read-only region preview share this check,
    so a preview never promises a region the selection would refuse.
    """
    if not proposed:
        raise ValueError("Select at least one candidate or manual region.")
    for region in proposed:
        if region.selection_origin == "manual" and (
            not all(isfinite(value) for value in region.bounds_cm1)
            or region.bounds_cm1[0] >= region.bounds_cm1[1]
            or not _manual_region_in_candidate_domain(candidate_set, region.bounds_cm1)
        ):
            raise ValueError("Manual region bounds must be finite, ordered, and fully inside the discovered candidate domain.")


DiscoveryRunner = Callable[
    [tuple[str, ...], "AcquisitionProfile"],
    "CandidateSet | AnalysisPlanDraft",
]
AssessmentRunner = Callable[
    [tuple[str, ...], "AnalysisPlanDraft"],
    "AnalysisResult | tuple[ComponentRecommendation, ...]",
]


@dataclass(frozen=True, slots=True)
class StagedCandidateCard:
    candidate_id: str
    center_cm1: float
    prominence: float
    width_cm1: float | None
    width_state: Literal["available", "unavailable"]
    support_record_count: int
    total_record_count: int
    support_fraction: float
    baseline_sensitive: bool
    flags: tuple[str, ...]
    region_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StagedAssessmentCard:
    region_id: str
    status: str
    recommendation: "ModelChoice | None"
    assessments: tuple["ModelAssessment", ...]
    rationale: str
    sensitivity_reasons: tuple[str, ...]
    warning_codes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StagedDecisionCard:
    region_id: str
    status: str
    recommendation: "ModelChoice | None"
    choices: tuple["ModelChoice", ...]
    warning_codes: tuple[tuple[str, ...], ...]
    decision: "FinalRegionDecision | None"
    override_reason: str | None
    rationale: str


@dataclass(frozen=True, slots=True)
class StagedExplorerScenario:
    name: str
    analysis_plan: "AnalysisPlanDraft | ResolvedAnalysisPlan"

    def __post_init__(self) -> None:
        normalized_name = self.name.strip()
        if not normalized_name:
            raise ValueError("Staged Explorer scenario name must be non-empty.")
        object.__setattr__(self, "name", normalized_name)
        _validate_staged_explorer_plan(self.analysis_plan)

    def with_plan(
        self,
        replacement: "AnalysisPlanDraft | ResolvedAnalysisPlan",
    ) -> "StagedExplorerScenario":
        return StagedExplorerScenario(self.name, replacement)


@dataclass(frozen=True, slots=True)
class StagedExplorerWorkspaceRestore:
    workspace_state: ExplorerWorkspaceState
    analysis_plan: "AnalysisPlanDraft | ResolvedAnalysisPlan"
    profile_source_kind: Literal["workspace"] = "workspace"


def _validate_staged_explorer_plan(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> None:
    if isinstance(plan, AnalysisPlanDraft):
        validate_analysis_plan_draft(plan)
    elif isinstance(plan, ResolvedAnalysisPlan):
        validate_resolved_analysis_plan(plan)
    else:
        raise TypeError("Expected an AnalysisPlanDraft or ResolvedAnalysisPlan.")


def _staged_profile_provenance(
    profile: AcquisitionProfile,
    source_kind: ProfileSourceKind,
    *,
    stage: str,
    provisional: bool,
    record_ids: tuple[str, ...] = (),
    processing_config: AnalysisConfig | None = None,
) -> dict[str, object]:
    from .preprocess import full_range_preprocessing_provenance

    return {
        "profile_id": profile.profile_id,
        "profile_sha256": acquisition_profile_sha256(profile),
        "profile_source_kind": source_kind,
        "profile_base_id": profile.profile_id.split("@", 1)[0],
        **full_range_preprocessing_provenance(
            processing_config or AnalysisConfig(
                base_dir=".", acquisition_profile=profile,
                acquisition_profile_sha256=acquisition_profile_sha256(profile),
                profile_source_kind=source_kind,
                profile_base_id=profile.profile_id.split("@", 1)[0],
            )
        ),
        "fitting": {
            "assessment_fit_attempts": (processing_config.assessment_fit_attempts if processing_config else 2),
            "assessment_fit_maxfev": (processing_config.assessment_fit_maxfev if processing_config else 1200),
            "assessment_fit_tolerance": (processing_config.assessment_fit_tolerance if processing_config else 1e-8),
            "fit_attempts": (processing_config.fit_attempts if processing_config else 6),
            "fit_maxfev": (processing_config.fit_maxfev if processing_config else 6000),
            "random_seed": (processing_config.random_seed if processing_config else 0),
            "likelihood": "estimated_noise_gaussian",
        },
        "explorer_stage": stage,
        "provisional": provisional,
        "record_ids": record_ids,
    }


def _region_bounds_for_candidates(
    profile: AcquisitionProfile,
    candidate_set: CandidateSet,
    candidates: Mapping[str, PeakCandidate],
    candidate_ids: tuple[str, ...],
) -> tuple[float, float]:
    return candidate_region_bounds(
        profile,
        tuple(candidates[candidate_id] for candidate_id in candidate_ids),
        candidate_set.search_range_cm1,
    )


class StagedExplorerController:
    """Additive Explorer lifecycle over immutable staged plans."""

    def __init__(
        self,
        *,
        mode: str,
        acquisition_profile: "AcquisitionProfile",
        discover_candidates: DiscoveryRunner,
        assess_regions: AssessmentRunner,
        profile_source_kind: ProfileSourceKind,
    ) -> None:
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in {"basic", "advanced"}:
            raise ValueError("Staged Explorer mode must be 'basic' or 'advanced'.")
        validated_source_kind = _validated_profile_source_kind(
            profile_source_kind
        )
        if normalized_mode == "basic":
            profile = built_in_acquisition_profile()
            validated_source_kind = "built_in"
        else:
            profile = validate_acquisition_profile(acquisition_profile)
        self.mode = normalized_mode
        self.profile_source_kind = validated_source_kind
        self._discover_candidates = discover_candidates
        self._assess_regions = assess_regions
        lifecycle = (
            "needs_baseline_review"
            if profile.discovery.baseline.method == "asls"
            else "needs_discovery"
        )
        self.draft = build_analysis_plan_draft(
            lifecycle=lifecycle,
            acquisition_profile=profile,
            preprocessing_provenance=_staged_profile_provenance(
                profile,
                validated_source_kind,
                stage="configuration",
                provisional=False,
            ),
        )
        self.last_valid_draft = self.draft
        self.resolved_plan: "ResolvedAnalysisPlan | None" = None
        self.result: object | None = None

    def _publish(self, draft: "AnalysisPlanDraft") -> "AnalysisPlanDraft":
        validate_analysis_plan_draft(draft)
        self.draft = draft
        self.last_valid_draft = draft
        self.resolved_plan = None
        self.result = None
        return draft

    def invalidate_for_source_change(
        self,
        sources: tuple[str, ...],
    ) -> "AnalysisPlanDraft":
        del sources
        profile = self.draft.acquisition_profile
        lifecycle = (
            "needs_baseline_review"
            if profile.discovery.baseline.method == "asls"
            else "needs_discovery"
        )
        replacement = build_analysis_plan_draft(
            lifecycle=lifecycle,
            acquisition_profile=profile,
            preprocessing_provenance=_staged_profile_provenance(
                profile,
                self.profile_source_kind,
                stage="configuration",
                provisional=False,
                processing_config=_analysis_config(
                    ".", profile, source_kind=self.profile_source_kind,
                    provenance=self.draft.preprocessing_provenance,
                ),
            ),
        )
        return self._publish(replacement)

    def invalidate_for_preprocessing_change(
        self, *, despike_enabled: bool, endpoint_leveling_enabled: bool,
    ) -> "AnalysisPlanDraft":
        profile = self.draft.acquisition_profile
        config = replace(
            _analysis_config(
                ".", profile, source_kind=self.profile_source_kind,
                provenance=self.draft.preprocessing_provenance,
            ),
            despike_enabled=despike_enabled,
            endpoint_leveling_enabled=endpoint_leveling_enabled,
        )
        return self._publish(build_analysis_plan_draft(
            lifecycle=("needs_baseline_review" if profile.discovery.baseline.method == "asls" else "needs_discovery"),
            acquisition_profile=profile,
            preprocessing_provenance=_staged_profile_provenance(
                profile, self.profile_source_kind, stage="configuration", provisional=False,
                processing_config=config,
            ),
        ))

    def preview(self, records: tuple[str, ...]) -> "AnalysisPlanDraft":
        if self.draft.lifecycle == "needs_baseline_review":
            raise ValueError("Review the migration baseline before preview discovery.")
        profile = self.draft.acquisition_profile
        previous = self.last_valid_draft
        try:
            discovered = self._discover_candidates(tuple(records), profile)
            provenance = _staged_profile_provenance(
                profile,
                self.profile_source_kind,
                stage="preview",
                provisional=True,
                record_ids=tuple(records),
                processing_config=_analysis_config(
                    ".", profile, source_kind=self.profile_source_kind,
                    provenance=self.draft.preprocessing_provenance,
                ),
            )
            if isinstance(discovered, AnalysisPlanDraft):
                validate_analysis_plan_draft(discovered)
                if discovered.acquisition_profile != profile:
                    raise ValueError("Explorer discovery draft uses a different acquisition profile.")
                if discovered.candidates is None:
                    raise ValueError("Explorer discovery draft must contain candidate evidence.")
                candidates = discovered.candidates
                executed_provenance = _canonical_json_value(discovered.preprocessing_provenance)
                assert isinstance(executed_provenance, dict)
                provenance.update(executed_provenance)
                provenance.update({
                    "explorer_stage": "preview",
                    "provisional": True,
                    "record_ids": tuple(records),
                })
            elif isinstance(discovered, CandidateSet):
                candidates = discovered
            else:
                raise TypeError("Explorer discovery callback must return CandidateSet or AnalysisPlanDraft.")
            draft = build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=profile,
                candidates=candidates,
                preprocessing_provenance=provenance,
            )
        except CancelledError:
            self.draft = previous
            self.resolved_plan = None
            self.result = None
            raise
        return self._publish(draft)

    def select_regions(
        self,
        *,
        candidate_ids: tuple[str, ...] = (),
        merged_candidate_groups: tuple[tuple[str, ...], ...] = (),
        manual_bounds: tuple[tuple[float, float], ...] = (),
    ) -> "AnalysisPlanDraft":
        if self.draft.lifecycle not in {"discovered", "regions_selected"}:
            raise ValueError("Preview candidates before selecting staged regions.")
        if self.draft.candidates is None:
            raise ValueError("Candidate evidence is required for staged region selection.")
        candidates = {
            candidate.candidate_id: candidate
            for candidate in self.draft.candidates.candidates
        }
        groups = [
            (candidate_id,)
            for candidate_id in candidate_ids
        ] + [tuple(group) for group in merged_candidate_groups]
        flattened = [candidate_id for group in groups for candidate_id in group]
        unknown = set(flattened) - set(candidates)
        if unknown:
            raise ValueError(
                f"Selected regions reference unknown candidates: {sorted(unknown)!r}."
            )
        if any(not group for group in groups):
            raise ValueError("Merged candidate groups must be non-empty.")

        regions: list[SelectedRegion] = []
        for group in groups:
            bounds = _region_bounds_for_candidates(
                self.draft.acquisition_profile,
                self.draft.candidates,
                candidates,
                group,
            )
            regions.append(
                SelectedRegion(
                    region_id=f"region-{len(regions) + 1}",
                    bounds_cm1=bounds,
                    candidate_ids=group,
                    selection_origin="automatic",
                    rationale=(
                        "Analyst selected one candidate."
                        if len(group) == 1
                        else "Analyst merged candidates into one region."
                    ),
                )
            )
        for raw_bounds in manual_bounds:
            try:
                start, end = raw_bounds
                bounds = (float(start), float(end))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Manual region bounds must be two finite numbers."
                ) from error
            if (
                not all(isfinite(value) for value in bounds)
                or bounds[0] >= bounds[1]
                or not _manual_region_in_candidate_domain(
                    self.draft.candidates,
                    bounds,
                )
            ):
                raise ValueError(
                    "Manual region bounds must be finite, ordered, and fully "
                    "inside the discovered candidate domain."
                )
            regions.append(
                SelectedRegion(
                    region_id=f"region-{len(regions) + 1}",
                    bounds_cm1=bounds,
                    candidate_ids=(),
                    selection_origin="manual",
                    rationale="Analyst-defined manual region.",
                )
            )
        return self.select_selected_regions(tuple(regions))

    def select_selected_regions(
        self,
        proposed: tuple[SelectedRegion, ...],
        *,
        retained: tuple[SelectedRegion, ...] = (),
        candidates: CandidateSet | None = None,
        provenance: Mapping[str, object] | None = None,
        proposal: RegionProposal | None = None,
    ) -> "AnalysisPlanDraft":
        """Publish one guarded replacement or additive selection via the public path."""
        if self.draft.lifecycle not in {"discovered", "regions_selected"}:
            raise ValueError("Preview candidates before selecting staged regions.")
        candidate_set = candidates or self.draft.candidates
        if candidate_set is None:
            raise ValueError("Candidate evidence is required for staged region selection.")
        validate_proposed_regions(proposed, candidate_set)
        assert_region_selection_allowed(
            retained, proposed, candidates=candidate_set.candidates, proposal=proposal,
        )
        draft = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=self.draft.acquisition_profile,
            candidates=candidate_set,
            suggested_regions=self.draft.suggested_regions,
            selected_regions=(*retained, *proposed),
            preprocessing_provenance=(provenance if provenance is not None else self.draft.preprocessing_provenance),
        )
        return self._publish(draft)

    def remove_selected_region(self, region_id: str) -> "AnalysisPlanDraft":
        """Publish the current selection without one region, before assessment."""
        if self.draft.lifecycle != "regions_selected":
            raise ValueError("Regions can be removed only before formal assessment.")
        remaining = tuple(region for region in self.draft.selected_regions if region.region_id != region_id)
        if len(remaining) == len(self.draft.selected_regions):
            raise ValueError(f"Unknown selected region: {region_id!r}.")
        draft = build_analysis_plan_draft(
            lifecycle="regions_selected" if remaining else "discovered",
            acquisition_profile=self.draft.acquisition_profile,
            candidates=self.draft.candidates,
            suggested_regions=self.draft.suggested_regions,
            selected_regions=remaining,
            preprocessing_provenance=self.draft.preprocessing_provenance,
        )
        return self._publish(draft)

    def assess(self, records: tuple[str, ...]) -> "AnalysisPlanDraft":
        if self.draft.lifecycle != "regions_selected":
            raise ValueError("Select staged regions before formal assessment.")
        selected = self.draft
        try:
            assessment = self._assess_regions(tuple(records), selected)
            if isinstance(assessment, AnalysisResult) and assessment.draft is None:
                raise ValueError("Assessment must return an unresolved draft.")
            source_draft = assessment.draft if isinstance(assessment, AnalysisResult) else selected
            recommendations = (
                source_draft.recommendations if isinstance(assessment, AnalysisResult) else tuple(assessment)
            )
            provenance = _canonical_json_value(source_draft.preprocessing_provenance)
            assert isinstance(provenance, dict)
            provenance.update(
                {
                    "explorer_stage": "formal_assessment",
                    "provisional": False,
                    "record_ids": tuple(records),
                }
            )
            assessed = build_analysis_plan_draft(
                lifecycle=(
                    source_draft.lifecycle
                    if isinstance(assessment, AnalysisResult)
                    else "assessed"
                ),
                acquisition_profile=selected.acquisition_profile,
                candidates=selected.candidates,
                suggested_regions=selected.suggested_regions,
                selected_regions=selected.selected_regions,
                recommendations=recommendations,
                preprocessing_provenance=provenance,
            )
        except CancelledError:
            self.draft = selected
            self.last_valid_draft = selected
            self.resolved_plan = None
            self.result = None
            raise
        self._publish(assessed)
        if isinstance(assessment, AnalysisResult):
            self.result = replace(assessment, draft=assessed)
        return assessed

    def decide(
        self,
        region_id: str,
        choice: "ModelChoice",
        *,
        override_reason: str | None = None,
    ) -> "AnalysisPlanDraft":
        if self.draft.lifecycle not in {"assessed", "awaiting_decisions"}:
            raise ValueError("Assess staged regions before making decisions.")
        recommendation = next(
            (
                item
                for item in self.draft.recommendations
                if item.region_id == region_id
            ),
            None,
        )
        if recommendation is None:
            raise ValueError(f"Unknown assessed region: {region_id!r}.")
        if not any(
            assessment.choice == choice and (assessment.fit_status == "fit_success" or assessment.eligible)
            for assessment in recommendation.assessments
        ):
            raise ValueError("A staged decision must select a fitted assessment.")
        is_accept = (
            recommendation.status == "recommended"
            and recommendation.recommendation == choice
        )
        reason = (override_reason or "").strip()
        decision = FinalRegionDecision(
            region_id=region_id,
            choice=choice,
            origin="analyst_accept" if is_accept else "analyst_override",
            override_reason=None if is_accept or not reason else reason,
            decided_by="Explorer analyst",
            decided_at=None,
        )
        by_region = {
            item.region_id: item for item in self.draft.partial_decisions
        }
        by_region[region_id] = decision
        decisions = tuple(
            by_region[region.region_id]
            for region in self.draft.selected_regions
            if region.region_id in by_region
        )
        lifecycle = (
            "assessed"
            if len(decisions) == len(self.draft.selected_regions)
            else "awaiting_decisions"
        )
        draft = build_analysis_plan_draft(
            lifecycle=lifecycle,
            acquisition_profile=self.draft.acquisition_profile,
            candidates=self.draft.candidates,
            suggested_regions=self.draft.suggested_regions,
            selected_regions=self.draft.selected_regions,
            recommendations=self.draft.recommendations,
            partial_decisions=decisions,
            preprocessing_provenance=self.draft.preprocessing_provenance,
        )
        independent_result = self.result if self.result is not None and self.result.voltage_independent_results else None
        self._publish(draft)
        if independent_result is not None:
            self.result = replace(independent_result, draft=draft)
        return draft

    def promote(self) -> "ResolvedAnalysisPlan":
        provenance = dict(self.draft.preprocessing_provenance)
        if provenance.get("provisional") is not False:
            raise ValueError("A provisional Explorer draft cannot be promoted.")
        plan = resolve_analysis_plan(self.draft)
        validate_resolved_analysis_plan(plan)
        self.resolved_plan = plan
        self.result = None
        return plan

    def accept_recommendations(self) -> "AnalysisPlanDraft":
        return self._publish(
            accept_recommended_decisions(
                self.draft,
                decided_by="Explorer analyst",
            )
        )

    def review_baseline(
        self,
        *,
        method: Literal["arpls", "endpoint"],
    ) -> "AnalysisPlanDraft":
        if method == "arpls":
            baseline = built_in_acquisition_profile().discovery.baseline
        elif method == "endpoint":
            baseline = BaselineSpec(
                method="endpoint",
                parameters=freeze_json_mapping({}),
                context_pad_cm1=self.draft.acquisition_profile.discovery.baseline.context_pad_cm1,
                provider="project_endpoint",
                provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            )
        else:
            raise ValueError("Reviewed baseline must be arpls or endpoint.")
        replacement = replace_migration_baseline(self.draft, baseline)
        self.profile_source_kind = "ui_override"
        provenance = dict(replacement.preprocessing_provenance)
        provenance.update(
            _staged_profile_provenance(
                replacement.acquisition_profile,
                "ui_override",
                stage="baseline_review",
                provisional=False,
            )
        )
        reviewed = build_analysis_plan_draft(
            lifecycle="needs_discovery",
            acquisition_profile=replacement.acquisition_profile,
            preprocessing_provenance=provenance,
        )
        return self._publish(reviewed)

    def with_advanced_overrides(
        self,
        overrides: Mapping[str, object],
    ) -> "StagedExplorerController":
        profile = self.draft.acquisition_profile
        region_fields = set(profile.region_search.__dataclass_fields__)
        discovery_fields = set(profile.discovery.__dataclass_fields__)
        region_updates = {
            key: value for key, value in overrides.items() if key in region_fields
        }
        discovery_updates = {
            key: value for key, value in overrides.items() if key in discovery_fields
        }
        unknown = set(overrides) - region_fields - discovery_fields
        if unknown:
            raise ValueError(
                f"Unknown staged acquisition-profile overrides: {sorted(unknown)!r}."
            )
        if "baseline" in discovery_updates:
            discovery_updates["baseline"] = _baseline_override(
                discovery_updates["baseline"]
            )
        if "challengers" in discovery_updates:
            challenger_value = discovery_updates["challengers"]
            if isinstance(challenger_value, Mapping) and "baseline" not in overrides:
                raise ValueError(
                    "challenger mapping override requires an explicit baseline "
                    "mapping in the same replacement."
                )
            discovery_updates["challengers"] = _challenger_override(
                challenger_value
            )
        try:
            derived = derive_acquisition_profile(
                profile,
                region_search=replace(profile.region_search, **region_updates),
                discovery=replace(profile.discovery, **discovery_updates),
            )
        except (TypeError, ValueError) as error:
            nested = (
                "baseline/challenger"
                if {"baseline", "challengers"} & set(overrides)
                else "acquisition profile"
            )
            raise ValueError(f"{nested} override is invalid: {error}") from error
        replacement = StagedExplorerController(
            mode="advanced",
            acquisition_profile=derived,
            discover_candidates=self._discover_candidates,
            assess_regions=self._assess_regions,
            profile_source_kind="ui_override",
        )
        replacement._publish(build_analysis_plan_draft(
            lifecycle=replacement.draft.lifecycle,
            acquisition_profile=derived,
            preprocessing_provenance=_staged_profile_provenance(
                derived, "ui_override", stage="configuration", provisional=False,
                processing_config=_analysis_config(
                    ".", profile, source_kind=self.profile_source_kind,
                    provenance=self.draft.preprocessing_provenance,
                ),
            ),
        ))
        return replacement

    def cancel(self) -> "AnalysisPlanDraft":
        self.draft = self.last_valid_draft
        self.resolved_plan = None
        self.result = None
        return self.draft


def build_staged_explorer_controller(
    *,
    mode: str,
    acquisition_profile: "AcquisitionProfile",
    discover_candidates: DiscoveryRunner,
    assess_regions: AssessmentRunner,
    profile_source_kind: ProfileSourceKind | None = None,
) -> StagedExplorerController:
    normalized_mode = str(mode).strip().lower()
    if profile_source_kind is None:
        source_kind: ProfileSourceKind = (
            "built_in"
            if normalized_mode == "basic"
            or acquisition_profile == built_in_acquisition_profile()
            else "file"
        )
    else:
        source_kind = _validated_profile_source_kind(profile_source_kind)
    return StagedExplorerController(
        mode=mode,
        acquisition_profile=acquisition_profile,
        discover_candidates=discover_candidates,
        assess_regions=assess_regions,
        profile_source_kind=source_kind,
    )


def build_staged_baseline_cards(
    draft: AnalysisPlanDraft,
) -> tuple[BaselineMethodEvidence, ...]:
    _ = validate_analysis_plan_draft(draft)
    return decode_baseline_execution(draft.candidates, draft.acquisition_profile).methods


def build_staged_baseline_table_html(draft: AnalysisPlanDraft) -> str:
    _ = validate_analysis_plan_draft(draft)
    evidence = decode_baseline_execution(draft.candidates, draft.acquisition_profile)
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
            card.role, card.method, card.state, card.requested_count,
            card.completed_count, card.usable_count, card.failure_count, card.not_run_count,
        )) + "</tr>"
        for card in evidence.methods
    )
    reasons = tuple(sorted({
        f"{card.role}/{card.method}: {record_id}: {reason}"
        for card in evidence.methods for record_id, reason in card.reasons
    } | set(evidence.issues)))
    details = (
        "<details><summary>Execution reasons</summary><ul>"
        + "".join(f"<li>{html.escape(reason)}</li>" for reason in reasons)
        + "</ul></details>"
        if reasons else ""
    )
    legacy_note = (
        "<p>Failure counts are reported failures only; completed execution is unknown.</p>"
        if any(card.state == "evidence_unavailable" for card in evidence.methods) else ""
    )
    qualification_note = (
        "<p>Independent qualifications: "
        + html.escape(", ".join(evidence.qualifications)) + "</p>"
        if evidence.qualifications else ""
    )
    return (
        '<section aria-label="Baseline execution evidence"><h4>Baseline execution</h4>'
        f"<p>Primary: {html.escape(evidence.primary.method)}; retained spectra: {len(evidence.record_ids)}; "
        f"challengers: {html.escape(evidence.challenger_state)}</p>"
        "<table><thead><tr><th>Role</th><th>Method</th><th>State</th><th>Requested</th>"
        "<th>Completed</th><th>Usable</th><th>Failures</th><th>Not run</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>{legacy_note}{qualification_note}{details}</section>"
    )


def build_staged_candidate_cards(
    draft: "AnalysisPlanDraft",
) -> tuple[StagedCandidateCard, ...]:
    validate_analysis_plan_draft(draft)
    if draft.candidates is None:
        return ()
    memberships: dict[str, list[str]] = {
        candidate.candidate_id: []
        for candidate in draft.candidates.candidates
    }
    for region in draft.selected_regions:
        for candidate_id in region.candidate_ids:
            memberships[candidate_id].append(region.region_id)
    return tuple(
        StagedCandidateCard(
            candidate_id=candidate.candidate_id,
            center_cm1=candidate.center_cm1,
            prominence=candidate.prominence,
            width_cm1=candidate.width_cm1,
            width_state=(
                "unavailable"
                if candidate.width_cm1 is None
                else "available"
            ),
            support_record_count=candidate.support_record_count,
            total_record_count=candidate.total_record_count,
            support_fraction=candidate.support_fraction,
            baseline_sensitive="baseline_sensitive" in candidate.flags,
            flags=tuple(candidate.flags),
            region_ids=tuple(memberships[candidate.candidate_id]),
        )
        for candidate in draft.candidates.candidates
    )


def build_staged_assessment_cards(
    draft: "AnalysisPlanDraft",
) -> tuple[StagedAssessmentCard, ...]:
    validate_analysis_plan_draft(draft)
    if draft.candidates is None:
        return ()
    candidates = {
        candidate.candidate_id: candidate
        for candidate in draft.candidates.candidates
    }
    regions = {region.region_id: region for region in draft.selected_regions}
    cards: list[StagedAssessmentCard] = []
    for recommendation in draft.recommendations:
        region = regions[recommendation.region_id]
        sensitivity_reasons = (
            ("baseline_sensitive",)
            if any(
                "baseline_sensitive" in candidates[candidate_id].flags
                for candidate_id in region.candidate_ids
            )
            else ()
        )
        cards.append(
            StagedAssessmentCard(
                region_id=recommendation.region_id,
                status=recommendation.status,
                recommendation=recommendation.recommendation,
                assessments=recommendation.assessments,
                rationale=recommendation.rationale,
                sensitivity_reasons=sensitivity_reasons,
                warning_codes=recommendation.warning_codes,
            )
        )
    return tuple(cards)


def build_staged_decision_cards(
    draft: "AnalysisPlanDraft",
) -> tuple[StagedDecisionCard, ...]:
    validate_analysis_plan_draft(draft)
    decisions = {
        decision.region_id: decision
        for decision in draft.partial_decisions
    }
    return tuple(
        StagedDecisionCard(
            region_id=recommendation.region_id,
            status=recommendation.status,
            recommendation=recommendation.recommendation,
            choices=tuple(
                assessment.choice for assessment in recommendation.assessments
                if assessment.fit_status == "fit_success" or assessment.eligible
            ),
            warning_codes=tuple(
                assessment.warning_codes for assessment in recommendation.assessments
                if assessment.fit_status == "fit_success" or assessment.eligible
            ),
            decision=decisions.get(recommendation.region_id),
            override_reason=(
                None
                if recommendation.region_id not in decisions
                else decisions[recommendation.region_id].override_reason
            ),
            rationale=recommendation.rationale,
        )
        for recommendation in draft.recommendations
    )


def _model_choice_label(choice: ModelChoice) -> str:
    family = {
        "pseudo_voigt": "pseudo-Voigt",
        "asymmetric_pseudo_voigt": "asymmetric pseudo-Voigt",
    }[choice.family]
    count = choice.component_count
    return tr(
        f"{family} · {count} component{'' if count == 1 else 's'}",
        f"{family} · {count}개 성분",
    )


_EVIDENCE_QUANTITY_LABELS = {
    "height": ("height", "높이"),
    "noise_sigma": ("noise σ", "잡음 σ"),
    "height_to_noise": ("height/noise σ", "높이/잡음 σ"),
    "center_cm1": ("center (cm⁻¹)", "중심 (cm⁻¹)"),
    "fwhm_cm1": ("FWHM (cm⁻¹)", "FWHM (cm⁻¹)"),
    "center_gap_cm1": ("center gap (cm⁻¹)", "중심 간격 (cm⁻¹)"),
    "covariance_condition": ("covariance condition number", "공분산 조건수"),
    "scaled_covariance_condition": ("unit-free covariance condition number", "단위 무관 공분산 조건수"),
    "converged_start_count": ("converged starts", "수렴한 시작점 수"),
    "center_span_cm1": ("center spread across starts (cm⁻¹)", "시작점 간 중심 산포 (cm⁻¹)"),
    "fwhm_relative_span": ("relative FWHM spread across starts", "시작점 간 FWHM 상대 산포"),
    "mean_standardized_residual": ("mean standardized residual", "표준화 잔차 평균"),
    "std_standardized_residual": ("std of standardized residual", "표준화 잔차 표준편차"),
    "lag1_adjusted_residual_std": ("first-difference scale check: std * sqrt(1 - lag1)", "1차 차분 규모 점검: s·√(1−ρ₁)"),
    "lag1_autocorrelation": ("lag-1 autocorrelation", "lag-1 자기상관"),
    "max_abs_standardized_residual": ("max |standardized residual|", "최대 |표준화 잔차|"),
    "parameter_value": ("value", "값"),
}
_EVIDENCE_LIST_LIMIT = 6


def _evidence_number(value: float) -> str:
    return f"{value:.4g}"


def format_warning_evidence(item: WarningEvidence) -> str:
    """One readable line: where, what was observed, and the rule it was judged by."""
    english, korean = _EVIDENCE_QUANTITY_LABELS.get(item.quantity, (item.quantity, item.quantity))
    quantity = tr(english, korean)
    if item.status == "covariance_unavailable":
        observed = tr("covariance unavailable", "공분산 없음")
    elif item.status == "not_computed" or item.observed is None:
        observed = tr("not computed", "미계산")
    else:
        observed = _evidence_number(item.observed)
    if item.lower is not None and item.upper is not None:
        rule = tr("allowed", "허용") + f" {_evidence_number(item.lower)}–{_evidence_number(item.upper)}"
    elif item.lower is not None:
        rule = tr("required", "기준") + f" ≥ {_evidence_number(item.lower)}"
    elif item.upper is not None:
        rule = tr("required", "기준") + f" ≤ {_evidence_number(item.upper)}"
    else:
        rule = tr("no applicable limit", "해당 없음")
    return f"{item.subject}: {quantity} {observed} ({rule})"


def warning_evidence_lines(assessment: ModelAssessment, code: str) -> tuple[str, ...]:
    """The evidence lines of one warning, capped with a count of the remainder."""
    items = [item for item in assessment.warning_evidence if item.code == code]
    lines = [format_warning_evidence(item) for item in items[:_EVIDENCE_LIST_LIMIT]]
    hidden = len(items) - len(lines)
    if hidden > 0:
        lines.append(tr(f"… {hidden} more", f"… 외 {hidden}건"))
    return tuple(lines)


def _assessment_residual_flags(assessment: ModelAssessment) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                flag
                for residual in assessment.residuals
                for flag in residual.flags
                if flag != "white_residuals"
            }
        )
    )


def assessment_warning_codes(assessment: ModelAssessment) -> tuple[str, ...]:
    """Every warning the comparison table lists for one fitted model, in order."""
    return tuple(dict.fromkeys((
        *assessment.warning_codes, *assessment.rejection_reasons,
        *_assessment_residual_flags(assessment),
    )))


def assessment_warning_categories(assessment: ModelAssessment) -> tuple[str, ...]:
    """The warning categories the comparison table counts for one fitted model."""
    return tuple(dict.fromkeys(
        describe_rejection(code).category for code in assessment_warning_codes(assessment)
    ))


def build_staged_assessment_table_html(
    cards: tuple[StagedAssessmentCard, ...],
    decision_cards: tuple[StagedDecisionCard, ...] = (),
    *,
    region_names: Mapping[str, str] | None = None,
    compact: bool = False,
) -> str:
    """The model comparison of each region as readable HTML.

    ``region_names`` maps region IDs to the names the page shows (``R1`` …).
    ``compact`` leaves out the heading and the decision summary, for a surface
    that shows both in its own region card around the table.
    """
    decisions = {card.region_id: card for card in decision_cards}
    names = dict(region_names or {})
    sections: list[str] = []
    for index, card in enumerate(cards):
        def finite_metric(value: float | None) -> float:
            return (
                float(value)
                if value is not None and isfinite(float(value))
                else float("inf")
            )

        fitted = [item for item in card.assessments if item.fit_status == "fit_success" or item.eligible]
        finite_aiccs = [finite_metric(item.aicc) for item in fitted]
        minimum_aicc = min(finite_aiccs, default=float("inf"))

        def warning_text(code: str) -> str:
            warning = format_rejection_ko(code)
            # Unknown machine codes belong in the fold, never the visible warning.
            return warning.detail_ko

        def warning_summary(codes: tuple[str, ...]) -> str:
            counts: dict[RejectionCategory, int] = {}
            for code in codes:
                category = describe_rejection(code).category
                counts[category] = counts.get(category, 0) + 1
            return "".join(
                '<span class="sers-assessment__warning-category" '
                f'data-warning-category="{category}" data-warning-count="{count}">'
                f'{html.escape(category_label(category))} {count}</span>'
                for category, count in counts.items()
            ) or tr("none", "없음")

        def evidence_list(assessment: ModelAssessment | None, code: str) -> str:
            lines = () if assessment is None else warning_evidence_lines(assessment, code)
            if not lines:
                return ""
            return '<ul class="sers-assessment__evidence">' + "".join(
                f'<li data-warning-evidence="{html.escape(code)}">{html.escape(line)}</li>'
                for line in lines
            ) + "</ul>"

        def warning_details(
            codes: tuple[str, ...], assessment: ModelAssessment | None = None,
        ) -> str:
            reasons = "".join(
                f'<li data-warning-code="{html.escape(code)}">'
                f'<strong>{html.escape(format_rejection_ko(code).headline_ko)}</strong>: '
                f'{html.escape(warning_text(code))}{evidence_list(assessment, code)}</li>'
                for code in codes
            )
            summary = tr(
                f"{len(codes)} warning{'' if len(codes) == 1 else 's'} · Details",
                f"경고 {len(codes)}개 · 상세",
            )
            return (
                f'<details><summary>{html.escape(summary)}</summary><ul>{reasons}</ul><pre>'
                + html.escape(json.dumps({
                    "warnings": codes,
                    "rationale": card.rationale,
                    "recommendation_warnings": card.warning_codes,
                }, ensure_ascii=False)) + '</pre></details>'
            )

        def rank_key(assessment: ModelAssessment) -> tuple[object, ...]:
            return (
                assessment.choice != card.recommendation,
                assessment not in fitted,
                finite_metric(assessment.aicc),
                finite_metric(assessment.bic),
                assessment.choice.family,
                assessment.choice.component_count,
            )

        rows: list[str] = []
        for assessment in sorted(card.assessments, key=rank_key):
            recommended = assessment.choice == card.recommendation
            quantification = descriptive_assessment_status(assessment, card.recommendation)
            if quantification.center_quantification == "withheld":
                reason_labels = ", ".join(
                    describe_rejection(code).label for code in quantification.reasons
                )
                center_status = tr(
                    f"Centers: withheld (reasons: {reason_labels})",
                    f"중심 정량: 보류 (사유: {reason_labels})",
                )
            else:
                center_status = tr(
                    "Centers: allowed (descriptive; linearity not assessed)",
                    "중심 사용: 허용 (진단용 · 선형성 미평가)",
                )
            optimization_status = (
                tr("repeat convergence not confirmed", "반복 수렴 미확인")
                if quantification.optimization == "repeat_convergence_not_confirmed"
                else tr("repeat convergence confirmed", "반복 수렴 확인")
            )
            warnings = assessment_warning_codes(assessment)
            delta = (
                finite_metric(assessment.aicc) - minimum_aicc
                if isfinite(minimum_aicc) and isfinite(finite_metric(assessment.aicc))
                else None
            )
            aicc_text = format_number_ko(assessment.aicc, "ic")
            if (
                "aicc_undefined" in warnings
                and assessment.n_points <= assessment.n_parameters + 1
            ):
                aicc_text += tr(
                    f" · ROI {assessment.n_points} points, "
                    f"at least {assessment.n_parameters + 2} needed",
                    f" · ROI {assessment.n_points}점, "
                    f"최소 {assessment.n_parameters + 2}점 필요",
                )
            details = warning_details(warnings, assessment)
            rows.append(
                '<tr data-recommended="' + ("true" if recommended else "false")
                + '"><th scope="row" data-model-family="' + assessment.choice.family
                + '" data-component-count="' + str(assessment.choice.component_count) + '">'
                + '<span class="sers-assessment__model">'
                + html.escape(_model_choice_label(assessment.choice)) + '</span>'
                + '<div class="sers-assessment__quantification" '
                + f'data-center-quantification="{quantification.center_quantification}" '
                + 'data-linearity="not_assessed" '
                + f'data-optimization="{quantification.optimization}">'
                + html.escape(f"{center_status} · {optimization_status}") + '</div>'
                + ('<span class="sers-assessment__badge">'
                   + html.escape(tr("Lowest AICc (not an approval)", "AICc 최저 (승인 아님)"))
                   + '</span>' if recommended else "")
                + "</th><td>" + html.escape(format_number_ko(assessment.reduced_chi2, "chi2"))
                + "</td><td>" + html.escape(aicc_text)
                + "</td><td>" + html.escape(format_number_ko(assessment.bic, "ic"))
                + "</td><td>" + html.escape(format_number_ko(delta, "delta_ic"))
                + '</td><td class="sers-assessment__warnings" data-warning-count="'
                + str(len(warnings)) + '">' + warning_summary(warnings) + details
                + '</td><td class="sers-assessment__status-cell" data-fit-status="'
                + ("fit_success" if assessment in fitted else "fit_failed") + '">'
                + html.escape(format_status_ko(
                    "fit", "fit_success" if assessment in fitted else "fit_failed"))
                + "</td></tr>"
            )

        decision_card = decisions.get(card.region_id)
        if decision_card is not None and decision_card.decision is not None:
            decision = decision_card.decision
            decision_summary = (
                '<strong>' + html.escape(tr("Confirmed model:", "확정된 모델:")) + '</strong> '
                + html.escape(_model_choice_label(decision.choice))
                + '<details><summary>' + html.escape(tr("Details", "상세")) + '</summary><pre>'
                + html.escape(json.dumps({
                    "origin": decision.origin, "override_reason": decision.override_reason,
                }, ensure_ascii=False)) + '</pre></details>'
            )
        else:
            decision_summary = (
                "<strong>"
                + html.escape(tr("Awaiting model confirmation", "모델 확정 대기 중"))
                + "</strong>"
            )
        sensitivity_codes = tuple(dict.fromkeys((*card.sensitivity_reasons, *card.warning_codes)))
        sensitivity = warning_summary(sensitivity_codes)
        section_id = f"sers-assessment-{index}"
        comparison = html.escape(tr("Model comparison", "모델 비교"))
        comparison_caption = html.escape(tr("Comparison by model", "모델별 비교"))
        headers = "".join(
            f'<th scope="col">{html.escape(name)}</th>'
            for name in (
                tr("Model", "모델"), tr("Reduced χ²", "축소 χ²"), "AICc", "BIC",
                "ΔAICc", tr("Warnings", "경고"), tr("Status", "상태"),
            )
        )
        rationale_note = html.escape(tr(
            "See each row's Details for the reasons behind the comparison and the raw warnings.",
            "모델 비교의 이유와 원본 경고는 각 행의 상세에서 확인하세요.",
        ))
        name = names.get(card.region_id, card.region_id)
        heading = (
            "" if compact else
            f'<div class="sers-assessment__heading"><div><p class="sers-assessment__eyebrow">{comparison}</p>'
            f'<h4 id="{section_id}">{html.escape(name)}</h4></div>'
            f'<span class="sers-assessment__status">{html.escape(format_status_ko("recommendation", card.status))}</span></div>'
        )
        label = (
            f'aria-label="{html.escape(name)} · {comparison}"' if compact
            else f'aria-labelledby="{section_id}"'
        )
        sections.append(
            f'<section class="sers-assessment{" sers-assessment--compact" if compact else ""}" {label}>'
            + heading
            + f'<div class="sers-assessment__table"><table aria-label="{comparison}">'
            f'<caption>{comparison_caption}{" · " + sensitivity if sensitivity else ""}</caption>'
            f'<thead><tr>{headers}</tr></thead><tbody>'
            + "".join(rows)
            + "</tbody></table></div>"
            + (warning_details(sensitivity_codes) if sensitivity_codes else "")
            + f'<p class="sers-assessment__rationale">{rationale_note}</p>'
            + ("" if compact else f'<div class="sers-assessment__decision">{decision_summary}</div>')
            + "</section>"
        )
    if not sections:
        return ""
    style = """
<style>
.sers-assessment{border:1px solid var(--sers-border,#C8D0C8);border-radius:8px;padding:14px;margin:10px 0;background:var(--sers-surface,#FBFAF6);color:var(--sers-ink,#173034);font-size:13px;line-height:1.45}
.sers-assessment--compact{border:none;padding:0;margin:0;background:transparent}
.sers-assessment__heading{display:flex;align-items:flex-start;justify-content:space-between;gap:12px}.sers-assessment__eyebrow{margin:0;color:var(--sers-ink,#173034);font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}.sers-assessment h4{margin:2px 0 8px;font-size:16px}.sers-assessment__status{display:inline-block;border-radius:999px;padding:2px 8px;background:var(--sers-accent-soft,#D6EAE6);color:var(--sers-accent-dark,#075F5B);font-size:11px;font-weight:700}.sers-assessment__badge{display:inline-block;margin-left:6px;border-radius:999px;padding:1px 8px;background:var(--sers-signal,#E4A13A);color:var(--sers-ink,#173034);font-size:11px;font-weight:700}.sers-assessment table{width:100%;border-collapse:collapse;background:var(--sers-white,#FFFFFF)}.sers-assessment caption{text-align:left;padding:6px 0;color:var(--sers-ink,#173034)}.sers-assessment th,.sers-assessment td{border-top:1px solid var(--sers-border,#C8D0C8);padding:8px;text-align:left;vertical-align:top}.sers-assessment thead th{color:var(--sers-ink,#173034);font-size:11px;text-transform:uppercase}.sers-assessment tbody tr[data-recommended="true"]{background:var(--sers-canvas,#F2F0E9)}.sers-assessment__eligible{color:var(--sers-accent-dark,#075F5B);font-weight:700}.sers-assessment__excluded{color:var(--sers-danger,#A9473F);font-weight:700}.sers-assessment__rationale,.sers-assessment__decision{margin:9px 0 0}.sers-assessment__decision{border-left:3px solid var(--sers-accent,#087F78);padding-left:9px}@media(max-width:720px){.sers-assessment{overflow-x:auto}.sers-assessment table{min-width:680px}}
.sers-assessment__table{overflow-x:auto}
.sers-assessment__model{display:block;white-space:nowrap}
.sers-assessment__quantification{font-size:12px;font-weight:400;overflow-wrap:anywhere}
.sers-assessment__status-cell,.sers-assessment__warning-category{white-space:nowrap}
.sers-assessment__warning-category{display:block}
.sers-assessment caption .sers-assessment__warning-category{display:inline}
.sers-assessment caption .sers-assessment__warning-category+.sers-assessment__warning-category::before{content:" · "}
.sers-assessment__warnings{overflow-wrap:anywhere}
.sers-assessment details{white-space:normal}
.sers-assessment pre{white-space:pre-wrap;overflow-wrap:anywhere}
</style>
"""
    return style + "".join(sections)


def build_staged_scenario_plan(
    name: str,
    plan: "AnalysisPlanDraft | ResolvedAnalysisPlan",
) -> StagedExplorerScenario:
    return StagedExplorerScenario(name=name, analysis_plan=plan)


def restore_staged_explorer_workspace(
    payload: Mapping[str, object],
) -> StagedExplorerWorkspaceRestore:
    loaded = load_workspace_state(payload)
    return StagedExplorerWorkspaceRestore(
        workspace_state=loaded.workspace_state,
        analysis_plan=loaded.analysis_plan,
    )


def _records_for_sources(sources: tuple[str, ...], *, cancel_check=None):
    from .io import load_spectral_data

    records = []
    for source in sources:
        if cancel_check is not None:
            cancel_check()
        admission = load_spectral_data(
            source,
            cancel_check=cancel_check,
        ).require_complete()
        records.extend(admission.records)
    return records


def _cpa_band_output_dir(output_root: str | Path, *, now: datetime | None = None) -> Path:
    base_dir = Path(output_root)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    parent = base_dir / "cpa_2000_comparison"
    candidate = parent / stamp
    suffix = 2
    while candidate.exists():
        candidate = parent / f"{stamp}-{suffix:02d}"
        suffix += 1
    return candidate


def _runtime_provenance(
    provenance: tuple[tuple[str, object], ...] | Mapping[str, object],
) -> tuple[str, dict[str, object], dict[str, object]]:
    values = dict(provenance)
    despike = values.get("despike", {})
    fitting = values.get("fitting", {})
    return (
        str(values.get("normalization", "none")),
        dict(despike) if isinstance(despike, (Mapping, tuple)) else {},
        dict(fitting) if isinstance(fitting, (Mapping, tuple)) else {},
    )


def _analysis_config(
    source: str,
    profile: AcquisitionProfile,
    *,
    source_kind: ProfileSourceKind,
    provenance: tuple[tuple[str, object], ...] | Mapping[str, object] = (),
) -> AnalysisConfig:
    normalization, despike, fitting = _runtime_provenance(provenance)
    leveling = dict(dict(provenance).get("endpoint_leveling", ()))
    return AnalysisConfig(
        base_dir=source,
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind=source_kind,
        profile_base_id=profile.profile_id.split("@", 1)[0],
        spectrum_normalization=normalization,
        despike_enabled=bool(despike.get("enabled", True)),
        despike_threshold=float(despike.get("threshold", 8.0)),
        despike_max_passes=int(despike.get("max_passes", 3)),
        despike_max_width_cm1=float(despike.get("max_width_cm1", 2.0)),
        endpoint_leveling_enabled=bool(leveling.get("enabled", not bool(provenance))),
        endpoint_leveling_fraction=float(leveling.get("fraction", 0.02)),
        assessment_fit_attempts=int(fitting.get("assessment_fit_attempts", 2)),
        assessment_fit_maxfev=int(fitting.get("assessment_fit_maxfev", 1200)),
        assessment_fit_tolerance=float(fitting.get("assessment_fit_tolerance", 1e-8)),
        fit_attempts=int(fitting.get("fit_attempts", 6)),
        fit_maxfev=int(fitting.get("fit_maxfev", 6000)),
        random_seed=int(fitting.get("random_seed", 0)),
        verbose=False,
    )


def iter_explorer_uvvis_paths(path_text: str) -> list[str]:
    """Return supported UV/Vis files for a file or directory selection."""
    from .uvvis import iter_uvvis_filepaths

    path = Path(path_text)
    if path.is_file():
        return [str(path)] if path.suffix.lower() in {".asc", ".csv", ".tsv", ".txt"} else []
    return [str(item) for item in iter_uvvis_filepaths(path)]


class _NotebookResultGallery:
    _categories = ("quality", "voltage", "evidence", "publication")

    def __init__(
        self,
        widgets,
        schedule: Callable[[Callable[[], None]], bool],
        on_state_change: Callable[[], None] | None = None,
    ):
        self._schedule = schedule
        self._on_state_change = on_state_change
        self._ui_thread_id = threading.get_ident()
        self._registry = None
        self._worker = None
        self._retired_workers = []
        self._generation = 0
        self._updating = False
        self._closed = False
        self._poll_scheduled = False
        self._rendered_keys: set[tuple[str, str]] = set()
        self._state = "idle"

        def selector(description: str):
            return widgets.Dropdown(
                description=description,
                options=(),
                disabled=True,
                style={"description_width": "initial"},
                layout=widgets.Layout(width="auto", min_width="190px", max_width="100%", flex="1 1 190px", margin="0"),
            )

        self.region = selector("Result region")
        self.spot = selector("Spot")
        self.voltage = selector("Voltage")
        self.figure = selector("Figure")
        self.representative = selector("Spectrum")
        self.representative.options = (
            ("Representative", "default"),
            ("Largest residual", "worst_residual"),
        )
        self.refresh = widgets.Button(
            description="Refresh figure",
            tooltip="Check whether the selected figure is ready.",
            layout=widgets.Layout(display="none", width="auto"),
        )
        self.refresh.on_click(lambda _button: self.poll())
        self.statuses = tuple(widgets.HTML(layout=widgets.Layout(margin="0", min_width="0")) for _ in self._categories)
        self.images = tuple(
            widgets.Image(
                format="png",
                layout=widgets.Layout(width="100%", max_width="100%", min_width="0", height="auto", object_fit="contain", margin="0"),
            )
            for _ in self._categories
        )
        descriptions = (
            "Observed spectra, fitted components and residuals. Select a spectrum to inspect its fit and uncertainty status.",
            "Voltage-dependent centers, separation, heights and slopes. Error bars show ±1 standard error when available.",
            "Model eligibility, voltage coverage, baseline and noise evidence. Unavailable uncertainty is reported explicitly.",
            "Publication figures and exact-data captions. Save publication figures to run sensitivity diagnostics and retain their results.",
        )
        self.tabs = widgets.Tab(
            children=tuple(
                widgets.VBox(
                    (widgets.HTML(f"<p>{description}</p>", layout=widgets.Layout(margin="0", min_width="0")), status, image),
                    layout=widgets.Layout(min_height="320px", width="100%", max_width="100%", min_width="0", margin="0"),
                )
                for description, status, image in zip(descriptions, self.statuses, self.images)
            ),
            selected_index=0,
            layout=widgets.Layout(width="100%", max_width="100%", min_width="0", margin="0"),
        )
        for index, title in enumerate(("Fit quality · 피팅 품질", "Voltage trends · 전압 변화", "Model & preprocessing · 근거", "Publication figures · 논문 그림")):
            self.tabs.set_title(index, title)
        controls = widgets.Box(
            (self.region, self.spot, self.voltage, self.representative, self.figure, self.refresh),
            layout=widgets.Layout(display="flex", flex_flow="row wrap", width="100%", max_width="100%", min_width="0", grid_gap="8px", margin="0"),
        )
        self.widget = widgets.VBox(
            (
                controls,
                self.tabs,
                widgets.HTML(
                    "<details><summary>Model and uncertainty assumptions</summary>"
                    "<p>Peak heights and centers are estimated per voltage; widths, mixing and other shape "
                    "parameters are shared within a voltage set. Each figure states its uncertainty method and availability. "
                    "The asymmetric profile is empirical. Peak height is not integrated peak area. "
                    "Difference uncertainties include cross-covariance and are conditional on the fitted model "
                    "and baseline/noise assumptions.</p></details>",
                    layout=widgets.Layout(margin="0", min_width="0"),
                ),
            ),
            layout=widgets.Layout(display="none", width="100%", max_width="100%", min_width="0", margin="0"),
        )
        self.region.observe(self._on_region, names="value")
        self.spot.observe(self._on_spot, names="value")
        self.voltage.observe(self._on_selection, names="value")
        self.representative.observe(self._on_selection, names="value")
        self.figure.observe(self._on_figure, names="value")
        self.tabs.observe(self._on_tab, names="selected_index")

    @property
    def pending(self) -> bool:
        return self._worker is not None and self._worker.state == "pending"

    def clear(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._retired_workers.append(self._worker)
        self._retired_workers = [worker for worker in self._retired_workers if worker.alive]
        self._worker = None
        self._registry = None
        self._rendered_keys.clear()
        self._state = "idle"
        self.refresh.layout.display = "none"
        for image, status in zip(self.images, self.statuses):
            image.value = b""
            status.value = ""
        self.widget.layout.display = "none"

    def set_result(self, result: AnalysisResult, *, publication_context=None) -> None:
        from .gallery_rendering import AnalysisGalleryRegistry, GalleryRenderWorker

        self.clear()
        if self._closed:
            return
        self._registry = (
            AnalysisGalleryRegistry(result)
            if publication_context is None
            else AnalysisGalleryRegistry(result, publication_context=publication_context)
        )
        self._worker = GalleryRenderWorker(self._registry)
        self._updating = True
        try:
            self.tabs.selected_index = 0
            self.region.options = tuple(
                (self._registry.region_labels[region_id], region_id)
                for region_id in self._registry.region_ids
            )
            self.region.value = next(iter(self._registry.region_ids), None)
            self.region.disabled = not bool(self.region.options)
            self.representative.value = "default"
            self._update_spots()
            self._update_figures()
        finally:
            self._updating = False
        self.widget.layout.display = "flex"
        self.request()

    def _update_spots(self) -> None:
        spots = () if self._registry is None or self.region.value is None else self._registry.spots(self.region.value)
        self.spot.options = (("All spots", ""),) + tuple((spot, spot) for spot in spots)
        self.spot.value = ""
        self.spot.disabled = not bool(spots)
        self._update_voltages()

    def _update_voltages(self) -> None:
        voltages = () if self._registry is None or self.region.value is None else self._registry.voltages(self.region.value, self.spot.value or None)
        self.voltage.options = (("All voltages", ""),) + tuple((f"{voltage:g} V", voltage) for voltage in voltages)
        self.voltage.value = ""
        self.voltage.disabled = self.tabs.selected_index != 0 or not bool(voltages)

    def _update_figures(self) -> None:
        category = self._categories[self.tabs.selected_index or 0]
        choices = () if self._registry is None or self.region.value is None else self._registry.choices(category, self.region.value)
        current_figure = self.figure.value
        self.figure.options = tuple((label, name) for name, label in choices)
        names = tuple(name for name, _label in choices)
        self.figure.value = current_figure if current_figure in names else next(iter(names), None)
        self.figure.disabled = len(choices) < 2
        self.representative.disabled = category != "quality" or not bool(choices)
        self.voltage.disabled = category != "quality" or len(self.voltage.options) < 2
        self._update_spot_filter()

    def _update_spot_filter(self) -> None:
        aggregate = self.figure.value == "aggregate-slope-forest"
        whole_region = self._categories[self.tabs.selected_index or 0] in {"evidence", "publication"}
        self.spot.disabled = aggregate or whole_region or len(self.spot.options) < 2
        if whole_region and self.voltage.value:
            self.voltage.value = ""
        if (aggregate or whole_region) and self.spot.value:
            self.spot.value = ""
            self._update_voltages()

    def _on_region(self, _change) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self._update_spots()
            self._update_figures()
        finally:
            self._updating = False
        self.request()

    def _on_spot(self, _change) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self._update_voltages()
        finally:
            self._updating = False
        self.request()

    def _on_tab(self, _change) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self._update_figures()
        finally:
            self._updating = False
        self.request()

    def _on_selection(self, _change) -> None:
        if not self._updating:
            self.request()

    def _on_figure(self, _change) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self._update_spot_filter()
        finally:
            self._updating = False
        self.request()

    def request(self) -> None:
        from .gallery_rendering import GallerySelection

        if self._closed or self._worker is None:
            return
        index = self.tabs.selected_index or 0
        self.refresh.layout.display = "none"
        for image in self.images:
            image.value = b""
        if self.region.value is None or self.figure.value is None:
            self._worker.invalidate()
            self._state = "unavailable"
            self.statuses[index].value = '<p role="status">No figure is available for this selection.</p>'
            if self._on_state_change is not None:
                self._on_state_change()
            return
        selection = GallerySelection(
            region_id=self.region.value,
            category=self._categories[index],
            figure_name=self.figure.value,
            spot_id=self.spot.value or None,
            voltage=None if self.voltage.value == "" else self.voltage.value,
            representative=self.representative.value,
        )
        self._generation = self._worker.request(selection)
        self._state = "pending"
        self.statuses[index].value = '<p role="status" aria-live="polite">Preparing selected figure…</p>'
        self._schedule_poll()
        if self._on_state_change is not None:
            self._on_state_change()

    def _schedule_poll(self) -> None:
        if not self._poll_scheduled and not self._closed:
            self._poll_scheduled = self._schedule(self.poll)
            if not self._poll_scheduled:
                self._state = "refresh_required"
                self.refresh.layout.display = ""
                self.statuses[self.tabs.selected_index or 0].value = (
                    '<p role="status" aria-live="polite">Automatic refresh is unavailable. '
                    'Select Refresh figure to check for the result.</p>'
                )

    def poll(self) -> None:
        if threading.get_ident() != self._ui_thread_id:
            raise RuntimeError("Notebook images must be published on the notebook UI thread.")
        self._poll_scheduled = False
        if self._closed or self._worker is None:
            return
        published = False
        for rendered in self._worker.poll():
            if rendered.generation != self._generation:
                continue
            published = True
            index = self._categories.index(rendered.selection.category)
            self._state = rendered.state
            self.refresh.layout.display = "none"
            if rendered.state == "ready":
                self.images[index].value = rendered.png_bytes
                key = (rendered.selection.region_id, rendered.selection.figure_name)
                self._rendered_keys.add(key)
                self.statuses[index].value = (
                    '<p role="status" aria-live="polite">'
                    + html.escape(rendered.caption or "Selected figure ready.") + '</p>')
            else:
                self.images[index].value = b""
                self.statuses[index].value = (
                    '<p role="alert">Figure unavailable: '
                    + html.escape(str(rendered.error))
                    + "</p>"
                )
        if self.pending:
            self._schedule_poll()
        elif published and self._on_state_change is not None:
            self._on_state_change()

    def snapshot(self) -> dict[str, object]:
        return {
            "render_state": self._state,
            "selected_category": self._categories[self.tabs.selected_index or 0],
            "selected_region": self.region.value,
            "selected_spot": self.spot.value or None,
            "selected_voltage": None if self.voltage.value == "" else self.voltage.value,
            "selected_figure": self.figure.value,
            "representative": self.representative.value,
            "rendered_keys": tuple(sorted(self._rendered_keys)),
        }

    def owned_resources(self) -> dict[str, int]:
        self._retired_workers = [worker for worker in self._retired_workers if worker.alive]
        workers = self._retired_workers + ([] if self._worker is None else [self._worker])
        return {
            "worker_threads": sum(int(worker.alive) for worker in workers),
            "open_figures": sum(worker.active_figures for worker in workers),
        }

    def close(self) -> None:
        self._closed = True
        self.clear()


def build_explorer_gui(base_root: str, *, publication_protocol_path=None, publication_input_manifest_path=None):
    """Build the public staged Explorer with provisional and formal lifecycle actions."""
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError as exc:  # pragma: no cover - notebook environment dependency
        raise ImportError("ipywidgets is required for Explorer mode.") from exc

    from .pipeline import run_analysis_on_records
    from .cpa_band import run_cpa_band_analysis
    from .uvvis import iter_uvvis_filepaths, load_uvvis_record, plot_uvvis_summary
    from sers_local_gui.analysis_rendering import (
        GlobalPresentationPayload,
        build_global_presentation_payload,
    )

    profile = built_in_acquisition_profile()
    source = widgets.Text(value=str(base_root), description="Source", layout=widgets.Layout(width="75%"))
    modality = widgets.Dropdown(options=(("NIR", "nir"), ("UV/Vis", "uvvis")), value="nir", description="Type")
    ui_mode = widgets.Dropdown(options=(("Basic", "basic"), ("Advanced", "advanced")), value="basic", description="Mode")
    profile_label = widgets.HTML(
        value=f"<b>Profile:</b> {html.escape(profile.profile_id)} (built-in)"
    )
    advanced_overrides = widgets.Textarea(
        value="{}",
        description="Advanced overrides",
        layout=widgets.Layout(width="75%", height="80px"),
        disabled=True,
    )
    apply_advanced_button = widgets.Button(
        description="Apply Advanced Overrides",
        disabled=True,
    )
    baseline_panel = widgets.HTML()
    candidate_select = widgets.SelectMultiple(options=(), description="Candidates", rows=8, layout=widgets.Layout(width="75%"))
    despike_check = widgets.Checkbox(value=True, description="Remove sharp spikes", indent=False)
    endpoint_leveling_check = widgets.Checkbox(value=True, description="Level full-range endpoints", indent=False)
    updating_preprocessing = False
    manual_bounds = widgets.Text(value="", description="Manual bounds")
    region_select = widgets.Dropdown(options=(), description="Region")
    choice_box = widgets.VBox(layout=widgets.Layout(width="75%"))
    choice_checkboxes: list[widgets.Checkbox] = []
    choice_by_checkbox: dict[widgets.Checkbox, ModelChoice] = {}
    rendered_model_region_id: str | None = None
    preview_button = widgets.Button(description="1  Discover spectra", button_style="info")
    select_button = widgets.Button(description="2  Confirm regions")
    assess_button = widgets.Button(
        description="3  Build matrices & assess globally", button_style="warning"
    )
    decision_reason = widgets.Textarea(
        value="",
        description="Decision reason",
        placeholder="Reason for choosing a different fitted model.",
        layout=widgets.Layout(width="75%", height="70px"),
    )
    decide_button = widgets.Button(description="4  Save decision")
    run_button = widgets.Button(
        description="5  Run final analysis", button_style="success", disabled=True
    )
    cpa_output = widgets.Text(
        value=str(Path.cwd()),
        description="CPA output",
        layout=widgets.Layout(width="75%"),
    )
    cpa_button = widgets.Button(description="CPA 2000 cm⁻¹ 비교")
    merge_button = widgets.Button(
        description="Merge as multi-peak group",
        tooltip=(
            "Group selected peaks into one fitting region; "
            "compare one through the selected number of components in both model families."
        ),
    )
    cancel_button = widgets.Button(description="Cancel operation")
    scenario_name = widgets.Text(value="", description="Scenario name")
    save_scenario_button = widgets.Button(description="Save scenario")
    scenario_select = widgets.Dropdown(options=(), description="Scenario")
    workspace_payload = widgets.Textarea(
        value="",
        description="Workspace payload",
        layout=widgets.Layout(width="75%", height="80px"),
    )
    restore_workspace_button = widgets.Button(description="Restore workspace")
    report_output = widgets.Text(value="", description="Report output")
    write_report_button = widgets.Button(description="Write report")
    export_output = widgets.Text(value="", description="Export output")
    export_button = widgets.Button(description="Save resolved result…")
    publication_export_button = widgets.Button(description="Save publication figures…", disabled=True)
    legacy_controls = {
        "preview": widgets.Button(description="Discover candidates"),
        "select": widgets.Button(description="Select regions"),
        "assess": widgets.Button(description="Assess models"),
        "decide": widgets.Button(description="Save decision"),
        "run": widgets.Button(description="Run final analysis"),
        "cancel": widgets.Button(description="Cancel staged changes"),
    }
    legacy_control_box = widgets.VBox(
        tuple(legacy_controls.values()), layout=widgets.Layout(display="none")
    )
    assessment_panel = widgets.HTML(value="")
    presentation_panel = widgets.HTML(value="")
    independent_region = widgets.Dropdown(description="Independent region", style={"description_width": "initial"})
    independent_record = widgets.Dropdown(description="Independent spectrum", style={"description_width": "initial"})
    independent_model = widgets.Dropdown(description="Independent model", style={"description_width": "initial"})
    independent_metric = widgets.Dropdown(description="Independent view", options=("Fit", "Center", "Area", "FWHM"), style={"description_width": "initial"})
    independent_banner = widgets.HTML()
    independent_image = widgets.Image(format="png")
    independent_panel = widgets.VBox((
        independent_banner,
        widgets.HBox((independent_region, independent_record)),
        widgets.HBox((independent_model, independent_metric)),
        independent_image,
    ))
    independent_panel.layout.display = "none"
    manual_qa_panel = widgets.HTML(
        value="",
        description="Manual QA fixture status",
        layout=widgets.Layout(display="none", border="2px solid #b45309", padding="10px"),
    )
    manual_qa_gallery = widgets.VBox(
        layout=widgets.Layout(display="none", width="100%")
    )
    output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd", padding="8px"))

    latest_result: AnalysisResult | None = None
    latest_presentation: GlobalPresentationPayload | None = None
    merged_candidate_groups: list[tuple[str, ...]] = []
    scenarios: dict[str, StagedExplorerScenario] = {}
    cancel_event = threading.Event()
    operation_events: queue.SimpleQueue[
        tuple[
            str,
            int,
            object,
            Callable[[object], None] | None,
        ]
    ] = queue.SimpleQueue()
    operation_event_lock = threading.Lock()
    operation_thread: threading.Thread | None = None
    operation_generation = 0
    operation_preserves_results = False
    operation_complete = threading.Event()
    latest_config: AnalysisConfig | None = None
    latest_export: object | None = None
    manual_qa: dict[str, object] | None = None
    manual_qa_pngs: dict[str, bytes] = {}
    app_closed = False
    notebook_thread_id = threading.get_ident()
    notebook_io_loop: object | None = None
    if get_ipython is not None:
        try:
            notebook_shell = get_ipython()
        except BaseException:
            notebook_shell = None
        notebook_kernel = getattr(notebook_shell, "kernel", None)
        notebook_io_loop = getattr(notebook_kernel, "io_loop", None)
    try:
        notebook_async_loop = asyncio.get_running_loop()
    except RuntimeError:
        notebook_async_loop = None

    def schedule_ui_callback(callback: Callable[[], None]) -> bool:
        if app_closed:
            return False
        if notebook_io_loop is not None:
            call_later = getattr(notebook_io_loop, "call_later", None)
            if callable(call_later):
                call_later(0.02, callback)
                return True
            add_timeout = getattr(notebook_io_loop, "add_timeout", None)
            if callable(add_timeout):
                from datetime import timedelta

                add_timeout(timedelta(seconds=0.02), callback)
                return True
        if notebook_async_loop is not None and notebook_async_loop.is_running():
            notebook_async_loop.call_later(0.02, callback)
            return True
        return False

    def on_gallery_state_change() -> None:
        cancel_button.disabled = not (active_operation() or result_gallery.pending)
        legacy_controls["cancel"].disabled = cancel_button.disabled

    result_gallery = _NotebookResultGallery(
        widgets, schedule_ui_callback, on_state_change=on_gallery_state_change
    )

    def check_cancelled() -> None:
        if cancel_event.is_set():
            raise CancelledError()


    def discover_for(
        owner: StagedExplorerController,
        paths: tuple[str, ...],
        active_profile: AcquisitionProfile,
    ) -> AnalysisPlanDraft:
        records = load_records(paths)
        result = run_analysis_on_records(
            records,
            _analysis_config(
                paths[0],
                active_profile,
                source_kind=owner.profile_source_kind,
                provenance=owner.draft.preprocessing_provenance,
            ),
            owner.draft,
            cancel_check=check_cancelled,
        )
        if result.draft is None or result.draft.candidates is None:
            raise ValueError("Pipeline discovery did not produce candidate evidence.")
        return result.draft

    def discover_callback(
        paths: tuple[str, ...],
        active_profile: AcquisitionProfile,
    ) -> AnalysisPlanDraft:
        return discover_for(controller, paths, active_profile)

    def assess_for(
        owner: StagedExplorerController,
        paths: tuple[str, ...],
        draft: AnalysisPlanDraft,
    ) -> AnalysisResult:
        records = load_records(paths)
        result = run_analysis_on_records(
            records,
            _analysis_config(
                paths[0],
                draft.acquisition_profile,
                source_kind=owner.profile_source_kind,
                provenance=draft.preprocessing_provenance,
            ),
            draft,
            assessment_only=True,
            cancel_check=check_cancelled,
        )
        return result

    def assess_callback(
        paths: tuple[str, ...],
        draft: AnalysisPlanDraft,
    ) -> AnalysisResult:
        return assess_for(controller, paths, draft)

    controller = build_staged_explorer_controller(
        mode="basic",
        acquisition_profile=profile,
        discover_candidates=discover_callback,
        assess_regions=assess_callback,
    )

    def load_records(paths: tuple[str, ...]):
        return _records_for_sources(paths, cancel_check=check_cancelled)

    def isolated_operation_controller() -> StagedExplorerController:
        isolated = copy(controller)
        isolated._discover_candidates = (
            lambda paths, active_profile: discover_for(
                isolated,
                paths,
                active_profile,
            )
        )
        isolated._assess_regions = (
            lambda paths, draft: assess_for(isolated, paths, draft)
        )
        return isolated

    def clear_results() -> None:
        nonlocal latest_result, latest_presentation, latest_config, latest_export
        latest_result = None
        latest_presentation = None
        latest_config = None
        latest_export = None
        controller.result = None
        presentation_panel.value = ""
        independent_panel.layout.display = "none"
        independent_image.value = b""
        result_gallery.clear()

    def active_operation() -> bool:
        return operation_thread is not None and operation_thread.is_alive()

    def schedule_poll_operations() -> None:
        schedule_ui_callback(poll_operations)

    def poll_operations() -> None:
        nonlocal operation_preserves_results, operation_thread
        if app_closed:
            return
        if threading.get_ident() != notebook_thread_id:
            raise RuntimeError("Notebook results must be published on the notebook UI thread.")
        while True:
            try:
                kind, generation, value, on_complete = (
                    operation_events.get_nowait()
                )
            except queue.Empty:
                if active_operation():
                    schedule_poll_operations()
                    return
                if operation_events.empty():
                    return
                # The worker queued its last event and exited after the
                # get_nowait() above; process it instead of dropping it.
                continue
            if generation != operation_generation:
                if not active_operation():
                    operation_thread = None
                    operation_preserves_results = False
                    render_draft()
                continue
            if kind == "progress":
                with output:
                    print(str(value))
                if active_operation():
                    schedule_poll_operations()
                continue
            operation_thread = None
            preserve_results = operation_preserves_results
            operation_preserves_results = False
            if kind == "success":
                assert on_complete is not None
                on_complete(value)
            elif isinstance(value, CancelledError):
                if not preserve_results:
                    clear_results()
                with output:
                    print(
                        "Cancelled operation."
                        if preserve_results
                        else "Cancelled staged operation."
                    )
            else:
                show_error(value)
            render_draft()
            return

    def start_operation(
        operation: NotebookOperation,
        on_complete: Callable[[object], None],
        *,
        preserve_results_on_cancel: bool = False,
    ) -> None:
        nonlocal operation_preserves_results, operation_thread, operation_generation
        if active_operation():
            return
        operation_generation += 1
        generation = operation_generation
        operation_preserves_results = preserve_results_on_cancel
        cancel_event.clear()
        operation_complete.clear()

        def queue_event(kind, value, complete) -> None:
            with operation_event_lock:
                if not app_closed:
                    operation_events.put((kind, generation, value, complete))

        def publish_progress(value: object) -> None:
            queue_event("progress", value, None)

        def worker() -> None:
            try:
                value = operation(publish_progress)
                check_cancelled()
                queue_event("success", value, on_complete)
            except BaseException as error:
                queue_event("error", error, None)
            finally:
                operation_complete.set()

        operation_thread = threading.Thread(target=worker, daemon=True)
        operation_thread.start()
        operation_complete.wait(0.01)
        poll_operations()

    def sources() -> tuple[str, ...]:
        value = source.value.strip()
        if not value:
            raise ValueError("Choose a source before analysis.")
        return (value,)

    def invalidate_operation(*, preserve_results: bool = False) -> None:
        nonlocal operation_generation
        operation_generation += 1
        cancel_event.set()
        if not preserve_results:
            clear_results()

    def final_analysis_ready() -> bool:
        return controller.resolved_plan is not None or bool(
            latest_result is not None
            and any(item.records for item in latest_result.voltage_independent_results)
        )

    def final_analysis_plan() -> ResolvedAnalysisPlan | None:
        return controller.resolved_plan

    updating_independent = False

    def render_independent(_change=None) -> None:
        nonlocal updating_independent
        if updating_independent:
            return
        if latest_result is None or not latest_result.voltage_independent_results:
            independent_panel.layout.display = "none"
            return
        from io import BytesIO
        from matplotlib.figure import Figure
        from sers_local_gui.analysis_rendering import render_voltage_independent

        updating_independent = True
        try:
            regions = {item.region.region_id: item for item in latest_result.voltage_independent_results}
            previous = independent_region.value
            independent_region.options = tuple(regions)
            independent_region.value = previous if previous in regions else next(iter(regions))
            region = regions[independent_region.value]
            previous = independent_record.value
            independent_record.options = tuple(
                (f"{index + 1}: {item.spot} / {item.voltage_label or f'{item.voltage:g} V'}", index)
                for index, item in enumerate(region.records)
            )
            indices = tuple(range(len(region.records)))
            independent_record.value = previous if previous in indices else (0 if indices else None)
            index = independent_record.value or 0
            models = tuple(item.key for item in region.records[index].fits) if region.records else ()
            previous = independent_model.value
            independent_model.options = models
            independent_model.value = previous if previous in models else (models[0] if models else None)
            figure = Figure(figsize=(8, 4), dpi=100)
            try:
                view = render_voltage_independent(figure, replace(latest_result, draft=controller.draft), independent_region.value,
                                                  index, independent_model.value, independent_metric.value)
                image = BytesIO()
                figure.savefig(image, format="png")
                independent_image.value = image.getvalue()
                independent_banner.value = (
                    f"<strong>{html.escape(view.title)}</strong><pre style='white-space:pre-wrap'>"
                    f"{html.escape(view.summary)}</pre>"
                )
            finally:
                figure.clear()
            independent_panel.layout.display = ""
        finally:
            updating_independent = False

    for selector in (independent_region, independent_record, independent_model, independent_metric):
        selector.observe(render_independent, names="value")

    def render_presentation(payload: GlobalPresentationPayload) -> str:
        sections = []
        for section in payload.sections:
            items = "".join(
                "<li><strong>"
                + html.escape(item.label)
                + "</strong> — "
                + html.escape(item.summary)
                + "</li>"
                for item in section.items
            )
            sections.append(
                "<section><h4>"
                + html.escape(section.label)
                + "</h4><ul>"
                + items
                + "</ul></section>"
            )
        return (
            '<div class="sers-global-presentation" aria-live="polite">'
            f"<p><strong>{html.escape(payload.status_label)}</strong> — "
            f"{html.escape(payload.status_summary)}</p>"
            + "".join(sections)
            + "</div>"
        )

    def render_draft() -> None:
        nonlocal updating_preprocessing
        preprocessing = dict(controller.draft.preprocessing_provenance)
        updating_preprocessing = True
        try:
            despike_check.value = bool(dict(preprocessing.get("despike", ())).get("enabled", True))
            endpoint_leveling_check.value = bool(dict(preprocessing.get("endpoint_leveling", ())).get("enabled", False))
            despike_check.disabled = modality.value == "uvvis"
            endpoint_leveling_check.disabled = modality.value == "uvvis"
        finally:
            updating_preprocessing = False
        cards = build_staged_candidate_cards(controller.draft)
        baseline_panel.value = build_staged_baseline_table_html(controller.draft)
        pending_group_ids = {
            candidate_id
            for group in merged_candidate_groups
            for candidate_id in group
        }
        candidate_select.options = tuple(
            (
                f"{item.candidate_id}: {item.center_cm1:.2f} cm⁻¹; width={item.width_state}; flags={','.join(item.flags) or 'none'}",
                item.candidate_id,
            )
            for item in cards
            if item.candidate_id not in pending_group_ids
        )
        current_region = region_select.value
        region_options = tuple(
            (item.region_id, item.region_id) for item in controller.draft.selected_regions
        )
        region_select.options = region_options
        region_values = tuple(value for _label, value in region_options)
        if region_values and current_region not in region_values:
            region_select.value = region_values[0]
        render_model_choices()
        active = active_operation()
        preview_button.disabled = active
        assess_button.disabled = active
        run_button.disabled = active or not final_analysis_ready()
        cpa_output.disabled = active
        cpa_button.disabled = active or modality.value == "uvvis"
        export_button.disabled = active or latest_result is None or not (
            latest_result.plan is not None or latest_result.voltage_independent_results
        )
        write_report_button.disabled = export_button.disabled
        publication_export_button.disabled = active or latest_result is None or latest_result.plan is None or latest_config is None
        export_button.description = (
            "Save independent report…" if latest_result is not None and latest_result.voltage_independent_results
            else "Save resolved result…"
        )
        cancel_button.disabled = not (active or result_gallery.pending)
        for legacy, current in (
            (legacy_controls["preview"], preview_button),
            (legacy_controls["select"], select_button),
            (legacy_controls["assess"], assess_button),
            (legacy_controls["decide"], decide_button),
            (legacy_controls["run"], run_button),
            (legacy_controls["cancel"], cancel_button),
        ):
            legacy.disabled = current.disabled
        profile_label.value = (
            f"<b>Profile:</b> {html.escape(controller.draft.acquisition_profile.profile_id)} "
            f"({html.escape(controller.profile_source_kind)}) — "
            f"<b>Lifecycle:</b> {html.escape(controller.draft.lifecycle)}"
        )
        if latest_result is not None and latest_result.voltage_independent_finalized:
            profile_label.value += (
                " — <b>Final:</b> voltage-independent diagnostics; global plan unresolved"
            )
        assessment_cards = build_staged_assessment_cards(controller.draft)
        assessment_panel.value = build_staged_assessment_table_html(
            assessment_cards,
            build_staged_decision_cards(controller.draft),
        )

    def model_choice_label(choice: ModelChoice) -> str:
        family = choice.family.replace("_", " ")
        peak = (
            "single peak"
            if choice.component_count == 1
            else f"{choice.component_count}-peak model"
        )
        return f"{family} / {peak}"

    def recommendation_for_region(region_id: str) -> ComponentRecommendation | None:
        return next(
            (
                item
                for item in controller.draft.recommendations
                if item.region_id == region_id
            ),
            None,
        )

    def checked_model_choice() -> ModelChoice | None:
        for checkbox in choice_checkboxes:
            if checkbox.value:
                return choice_by_checkbox[checkbox]
        return None

    def on_model_choice_changed(change: dict[str, object]) -> None:
        owner = change.get("owner")
        if owner not in choice_by_checkbox:
            return
        if not bool(change.get("new")):
            if not any(checkbox.value for checkbox in choice_checkboxes):
                owner.value = True
            return
        for checkbox in choice_checkboxes:
            if checkbox is not owner:
                checkbox.value = False

    def render_model_choices() -> None:
        nonlocal rendered_model_region_id
        region_id = str(region_select.value or "")
        recommendation = recommendation_for_region(region_id)
        choices = (
            ()
            if recommendation is None
            else tuple(
                assessment.choice
                for assessment in recommendation.assessments
                if assessment.fit_status == "fit_success" or assessment.eligible
            )
        )
        region_changed = region_id != rendered_model_region_id
        selected = None if region_changed else checked_model_choice()
        saved_decision = next(
            (
                decision
                for decision in controller.draft.partial_decisions
                if decision.region_id == region_id
            ),
            None,
        )
        saved_choice = None if saved_decision is None else saved_decision.choice
        preferred = None if recommendation is None else recommendation.recommendation
        if region_changed:
            decision_reason.value = (
                "" if saved_decision is None else (saved_decision.override_reason or "")
            )
        if region_changed or selected not in choices:
            selected = (
                saved_choice
                if saved_choice in choices
                else preferred if preferred in choices else (choices[0] if choices else None)
            )
        choice_checkboxes.clear()
        choice_by_checkbox.clear()
        children: list[widgets.Widget] = []
        if not choices:
            help_text = (
                "This saved grouping needs a new assessment. Discover candidates again, "
                "select the peaks to fit together, and reassess."
                if recommendation is not None
                and recommendation.assessment_operation == "unsupported_selection"
                else tr(
                    "No finite fit solution was found. Select the region again.",
                    "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.",
                )
            )
            children.append(widgets.HTML(f"<em>{html.escape(help_text)}</em>"))
        for choice in choices:
            checkbox = widgets.Checkbox(
                value=choice == selected,
                description=model_choice_label(choice),
                indent=False,
            )
            checkbox.observe(on_model_choice_changed, names="value")
            choice_checkboxes.append(checkbox)
            choice_by_checkbox[checkbox] = choice
            children.append(checkbox)
        choice_box.children = tuple(children)
        decide_button.disabled = not choices
        rendered_model_region_id = region_id

    def show_error(exc: BaseException) -> None:
        with output:
            print(f"ERROR: {exc}")

    canonical_figure_names = (
        MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES
    )

    def refresh_manual_qa_projection() -> None:
        if manual_qa is None:
            manual_qa_panel.value = ""
            manual_qa_panel.layout.display = "none"
            return
        state = manual_qa
        markers = [
            "Fixture / non-scientific manual QA",
            f"Workflow: {state.get('draft_lifecycle', 'regions_selected')}",
            f"Candidate selection: {state.get('selected_peak_count', 0)} peak(s)",
        ]
        recommendation = state.get("recommendation_status")
        if recommendation == "eligible":
            markers.append("Eligible recommendation")
        elif recommendation == "ambiguous":
            markers.append("Ambiguous recommendation")
        elif recommendation == "no_eligible_model":
            markers.append("No eligible model")
        if state.get("global_fit_status") == "insufficient_voltage":
            markers.append(
                f"Insufficient voltage for global fit: {state.get('global_voltage_count', 0)} voltage set(s)"
            )
        if state.get("slope_status") == "insufficient_voltage":
            markers.append(
                f"Insufficient voltage for slope: {state.get('slope_voltage_count', 0)} voltage set(s)"
            )
        if state.get("matrix_qc_status") == "replicate_and_missing_voltage":
            markers.append("Replicate and missing voltage status")
        elif state.get("matrix_qc_status") == "failed":
            markers.append("Matrix build failed")
        operation = state.get("operation_status")
        if operation == "stale_discarded":
            markers.append("Stale assessment discarded")
        elif operation == "cancelled":
            markers.append("Operation cancelled")
        elif operation == "failed" and "Matrix build failed" not in markers:
            markers.append("Operation failed")
        if state.get("decision_provenance") == "analyst_override":
            markers.append("Decision: analyst override with persisted reason")
        if state.get("final_status") == "complete":
            markers.append("Final analysis complete")
        elif state.get("final_status") == "blocked_stale_assessment":
            markers.append("Final analysis blocked by stale assessment")
        if state.get("export_status") == "collision_rejected":
            markers.append("Export collision rejected; existing output preserved")
        items = "".join(
            f"<li data-semantic-marker='{html.escape(marker.lower().replace(' ', '-'))}'>{html.escape(marker)}</li>"
            for marker in markers
        )
        manual_qa_panel.value = (
            "<section aria-label='Fixture / non-scientific manual QA status'>"
            "<strong>Fixture / non-scientific manual QA</strong>"
            f"<ul>{items}</ul></section>"
        )
        manual_qa_panel.layout.display = "block"

    def manual_set_figure_keys(names: tuple[str, ...]) -> None:
        if manual_qa is None:
            return
        owned_output = Path(str(manual_qa["owned_output"])).resolve(strict=True)
        scenario_id = str(manual_qa["scenario_id"])
        if Path(scenario_id).name != scenario_id or scenario_id in {"", ".", ".."}:
            raise ValueError("Manual QA scenario id must be a plain name.")
        for name in names:
            if Path(name).name != name or name in {"", ".", ".."}:
                raise ValueError("Manual QA figure key must be a plain name.")
        artifact_paths: dict[str, str] = {}
        rendered_pngs: dict[str, bytes] = {}
        gallery_children: list[widgets.Widget] = []
        for name in names:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            from .plotting import (
                _draw_manual_qa_fixture_family,
                _draw_no_eligible_status_panel,
            )

            figure = Figure(figsize=(6.4, 3.2), dpi=100)
            image = BytesIO()
            try:
                FigureCanvasAgg(figure)
                axis = figure.subplots()
                status_panel = manual_qa.get("recommendation_status") == "no_eligible_model"
                if status_panel:
                    _draw_no_eligible_status_panel(axis)
                else:
                    _draw_manual_qa_fixture_family(axis, name)
                    axis.set_title(
                        "Voltage Matrix QC" if name == "voltage-matrix-qc" else name.replace("-", " ").title(),
                        fontsize=7,
                        pad=2,
                    )
                figure.subplots_adjust(left=0.16, right=0.96, top=0.84, bottom=0.26)
                figure.text(
                    0.5,
                    0.045,
                    "Fixture / non-scientific manual QA",
                    ha="center",
                    va="bottom",
                )
                figure.savefig(image, format="png")
                png = image.getvalue()
                rendered_pngs[name] = png
                gallery_children.extend(
                    (
                        widgets.HTML(
                            value=(
                                f"<strong>Status panel: {html.escape(name)}</strong>"
                                if status_panel
                                else f"<strong>Gallery figure: {html.escape(name)}</strong>"
                            )
                        ),
                        widgets.Image(
                            value=png,
                            format="png",
                            width=640,
                            height=320,
                        ),
                    )
                )
            finally:
                image.close()
                figure.clear()

        owned_artifacts = dict(manual_qa.get("_owned_artifact_hashes", {}))
        desired_paths = {
            name: (owned_output / f"{scenario_id}-{name}.png").resolve(strict=False)
            for name in names
        }
        desired_records: dict[str, tuple[str, str]] = {}
        for name, artifact in desired_paths.items():
            if artifact.parent != owned_output:
                raise ValueError("Manual QA figure artifact must remain inside owned output.")
            relative_path = artifact.relative_to(owned_output).as_posix()
            artifact_paths[name] = relative_path
            desired_records[name] = (
                relative_path,
                hashlib.sha256(rendered_pngs[name]).hexdigest(),
            )

        for name, artifact in desired_paths.items():
            if not artifact.exists():
                continue
            if (
                owned_artifacts.get(name) != desired_records[name]
                or not artifact.is_file()
                or artifact.read_bytes() != rendered_pngs[name]
            ):
                raise FileExistsError(
                    "Manual QA fixture artifact is not this instance's matching output: "
                    f"{artifact}"
                )

        stale_artifacts = {
            name: record
            for name, record in owned_artifacts.items()
            if name not in desired_paths
        }
        stale_paths: dict[str, tuple[Path, str]] = {}
        for name, record in stale_artifacts.items():
            if not isinstance(record, tuple) or len(record) != 2:
                raise FileExistsError("Manual QA stale fixture ownership is invalid.")
            relative_path, recorded_hash = record
            artifact = (owned_output / relative_path).resolve(strict=False)
            if (
                artifact.parent != owned_output
                or not artifact.is_file()
                or hashlib.sha256(artifact.read_bytes()).hexdigest() != recorded_hash
            ):
                raise FileExistsError(
                    f"Manual QA stale fixture artifact changed; preserving it: {artifact}"
                )
            stale_paths[name] = (artifact, recorded_hash)

        for name, artifact in desired_paths.items():
            if not artifact.exists():
                with artifact.open("xb") as stream:
                    stream.write(rendered_pngs[name])
        for name, (artifact, recorded_hash) in stale_paths.items():
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != recorded_hash:
                raise FileExistsError(
                    f"Manual QA stale fixture artifact changed; preserving it: {artifact}"
                )
            artifact.unlink()
        manual_qa["figure_keys"] = names
        manual_qa["artifact_paths"] = artifact_paths
        manual_qa["_owned_artifact_hashes"] = desired_records
        manual_qa_pngs.clear()
        manual_qa_pngs.update(rendered_pngs)
        manual_qa_gallery.children = tuple(gallery_children)
        manual_qa_gallery.layout.display = "flex" if names else "none"

    def update_manual_controls() -> None:
        if manual_qa is None:
            return
        state = manual_qa
        preview_button.disabled = False
        select_button.disabled = False
        assess_button.disabled = False
        decide_button.disabled = (
            not bool(state.get("assessment_generation_valid", False))
            or state.get("recommendation_status") not in {"eligible", "ambiguous", "recommended", "review_required_no_finite_aicc"}
        )
        run_button.disabled = not bool(state.get("final_ready", False))
        cpa_output.disabled = False
        cpa_button.disabled = False
        export_button.disabled = not (
            state.get("final_status") == "complete"
            or state.get("export_status") == "collision_rejected"
        )
        cancel_button.disabled = not bool(state.get("operation_pending", False))
        for legacy, current in (
            (legacy_controls["preview"], preview_button),
            (legacy_controls["select"], select_button),
            (legacy_controls["assess"], assess_button),
            (legacy_controls["decide"], decide_button),
            (legacy_controls["run"], run_button),
            (legacy_controls["cancel"], cancel_button),
        ):
            legacy.disabled = current.disabled

    def handle_manual_action(action: str) -> bool:
        if manual_qa is None:
            return False
        scenario_id = str(manual_qa["scenario_id"])
        fixture = str(manual_qa.get("fixture", ""))
        input_generation = int(manual_qa.get("_input_generation", 0))
        if action == "decide" and (
            manual_qa.get("assessment_generation_valid") is not True
            or manual_qa.get("recommendation_status") not in {"eligible", "ambiguous", "recommended", "review_required_no_finite_aicc"}
            or manual_qa.get("_assessment_generation") != input_generation
        ):
            update_manual_controls()
            refresh_manual_qa_projection()
            return True
        if action == "export" and not (
            manual_qa.get("final_status") == "complete"
            and all(
                manual_qa.get(key) == input_generation
                for key in (
                    "_assessment_generation",
                    "_decision_generation",
                    "_final_generation",
                )
            )
        ):
            update_manual_controls()
            refresh_manual_qa_projection()
            return True
        if action == "assess":
            if scenario_id == "manual_candidate_matrix_failure":
                manual_qa.update(
                    matrix_qc_status="failed",
                    fit_dispatch_count=0,
                    operation_status="failed",
                    draft_lifecycle="regions_selected",
                    final_ready=False,
                    assessment_generation_valid=False,
                )
                manual_set_figure_keys(canonical_figure_names[:2])
            elif scenario_id == "manual_cancel_during_assessment":
                manual_qa.update(operation_status="running", operation_pending=True)
            elif scenario_id == "manual_no_eligible_status_panels":
                manual_qa.update(
                    recommendation_status="no_eligible_model",
                    mandatory_status_panels=4,
                    draft_lifecycle="assessed",
                    final_ready=False,
                    assessment_generation_valid=True,
                )
                manual_set_figure_keys(canonical_figure_names[:4])
            elif scenario_id == "manual_less_than_two_global_voltages":
                manual_qa.update(
                    global_fit_status="insufficient_voltage",
                    global_voltage_count=1,
                    draft_lifecycle="assessed",
                    final_ready=False,
                    assessment_generation_valid=True,
                )
                manual_set_figure_keys(canonical_figure_names[:2])
            else:
                manual_qa.update(
                    recommendation_status=(
                        "ambiguous" if fixture == "ambiguous" else "eligible"
                    ),
                    operation_status="ready",
                    draft_lifecycle="assessed",
                    final_ready=False,
                    assessment_generation_valid=True,
                )
                manual_set_figure_keys(canonical_figure_names[:2])
        elif action == "decide":
            if manual_qa.get("recommendation_status") == "ambiguous":
                if not decision_reason.value.strip():
                    manual_qa["final_ready"] = False
                    update_manual_controls()
                    refresh_manual_qa_projection()
                    return True
                manual_qa["decision_provenance"] = "analyst_override"
            manual_qa.update(draft_lifecycle="resolved", final_ready=True)
        elif action == "run":
            if scenario_id == "manual_stale_assessment_rejected_after_input_hash_change":
                manual_qa.update(
                    final_status="blocked_stale_assessment",
                    final_fit_dispatch_count=0,
                    operation_status="stale_discarded",
                    draft_lifecycle="regions_selected",
                    final_ready=False,
                    assessment_generation_valid=False,
                )
                manual_set_figure_keys(())
            elif scenario_id == "manual_cancel_during_gallery_export":
                manual_qa.update(operation_status="running", operation_pending=True)
            else:
                manual_qa.update(
                    final_status="complete",
                    operation_status="ready",
                    draft_lifecycle="resolved",
                    final_ready=True,
                    assessment_generation_valid=True,
                )
                if scenario_id == "manual_less_than_three_slope_voltages":
                    manual_qa.update(
                        slope_status="insufficient_voltage", slope_voltage_count=2
                    )
                if scenario_id == "manual_replicate_and_missing_voltage_status":
                    manual_qa.update(
                        matrix_qc_status="replicate_and_missing_voltage",
                        excluded_cells=1,
                    )
                manual_set_figure_keys(canonical_figure_names)
        elif action == "select" and scenario_id == "manual_stale_assessment_rejected_after_input_hash_change":
            manual_qa.update(
                operation_status="stale_discarded",
                draft_lifecycle="regions_selected",
                final_ready=False,
                assessment_generation_valid=False,
            )
            manual_set_figure_keys(())
        elif action == "cancel":
            manual_qa.update(operation_status="cancelled", operation_pending=False)
            if scenario_id == "manual_cancel_during_assessment":
                manual_qa.update(
                    draft_lifecycle="regions_selected",
                    final_ready=False,
                    assessment_generation_valid=False,
                )
                manual_set_figure_keys(())
            elif scenario_id == "manual_cancel_during_gallery_export":
                manual_qa.update(
                    draft_lifecycle="resolved",
                    final_ready=True,
                    assessment_generation_valid=True,
                )
                manual_set_figure_keys(canonical_figure_names[:2])
        elif action == "export":
            manual_qa["export_status"] = "collision_rejected"
        if action == "assess":
            manual_qa["_assessment_generation"] = (
                input_generation
                if manual_qa.get("assessment_generation_valid") is True
                else None
            )
        elif action == "select":
            manual_qa["_input_generation"] = input_generation + 1
            manual_qa["_assessment_generation"] = None
            manual_qa["_decision_generation"] = None
            manual_qa["_final_generation"] = None
        elif action == "decide":
            manual_qa["_decision_generation"] = input_generation
        elif action == "run" and manual_qa.get("final_status") == "complete":
            manual_qa["_final_generation"] = input_generation
        action_history = manual_qa.setdefault("_action_history", [])
        assert isinstance(action_history, list)
        action_history.append(action)
        update_manual_controls()
        refresh_manual_qa_projection()
        return True

    def on_preview(_button) -> None:
        if handle_manual_action("preview"):
            return
        output.clear_output()
        try:
            current_sources = sources()
            clear_results()
            if modality.value == "uvvis":
                def preview_uvvis(_progress: OperationProgress) -> bytes:
                    from matplotlib import pyplot as plt
                    from matplotlib.backends.backend_agg import FigureCanvasAgg

                    from .gallery_rendering import MATPLOTLIB_LOCK
                    from .plotting import headless_figures

                    paths = tuple(iter_uvvis_filepaths(Path(current_sources[0])))
                    records = [load_uvvis_record(path) for path in paths]
                    with MATPLOTLIB_LOCK, headless_figures():
                        check_cancelled()
                        figure = plot_uvvis_summary(records)
                        try:
                            check_cancelled()
                            image_stream = BytesIO()
                            FigureCanvasAgg(figure).print_png(image_stream)
                            return image_stream.getvalue()
                        finally:
                            plt.close(figure)
                            figure.clear()

                def publish_uvvis(png: object) -> None:
                    from IPython.display import Image

                    assert isinstance(png, bytes)
                    display(Image(data=png, format="png"))

                start_operation(preview_uvvis, publish_uvvis)
                render_draft()
                return

            worker_controller = isolated_operation_controller()

            def preview_nir(_progress: OperationProgress) -> object:
                return worker_controller.preview(current_sources)

            def publish_preview(draft: object) -> None:
                assert isinstance(draft, AnalysisPlanDraft)
                controller._publish(draft)
                render_draft()
                with output:
                    print(
                        "Provisional discovery complete; formal assessment is still required."
                    )

            start_operation(preview_nir, publish_preview)
            render_draft()
        except BaseException as exc:
            show_error(exc)

    def on_select(_button) -> None:
        if handle_manual_action("select"):
            return
        output.clear_output()
        try:
            manual = ()
            if manual_bounds.value.strip():
                low, high = (
                    float(item.strip())
                    for item in manual_bounds.value.split(",", 1)
                )
                manual = ((low, high),)
            controller.select_regions(
                candidate_ids=tuple(candidate_select.value),
                merged_candidate_groups=tuple(merged_candidate_groups),
                manual_bounds=manual,
            )
            merged_candidate_groups.clear()
            render_draft()
        except BaseException as exc:
            show_error(exc)

    def on_assess(_button) -> None:
        nonlocal latest_presentation
        if handle_manual_action("assess"):
            return
        output.clear_output()
        try:
            current_sources = sources()
            worker_controller = isolated_operation_controller()

            def assess_nir(_progress: OperationProgress) -> object:
                return worker_controller.assess(current_sources)

            def publish_assessment(draft: object) -> None:
                nonlocal latest_result, latest_presentation
                assert isinstance(draft, AnalysisPlanDraft)
                controller._publish(draft)
                presentation_result = worker_controller.result
                if presentation_result is None:
                    presentation_result = AnalysisResult(
                        records=(), raw_records=(), draft=draft, plan=None,
                        region_results=(), diagnostics={},
                    )
                latest_result = presentation_result
                controller.result = presentation_result
                latest_presentation = build_global_presentation_payload(
                    presentation_result,
                    generation=operation_generation,
                )
                presentation_panel.value = render_presentation(latest_presentation)
                render_independent()
                render_draft()

            start_operation(assess_nir, publish_assessment)
            render_draft()
        except BaseException as exc:
            show_error(exc)

    def on_decide(_button) -> None:
        if handle_manual_action("decide"):
            return
        output.clear_output()
        try:
            choice = checked_model_choice()
            if choice is None:
                raise ValueError("Choose a fitted model before saving a decision.")
            controller.decide(
                region_select.value,
                choice,
                override_reason=decision_reason.value,
            )
            if (
                controller.draft.lifecycle == "assessed"
                and len(controller.draft.partial_decisions)
                == len(controller.draft.selected_regions)
            ):
                controller.promote()
            render_draft()
        except BaseException as exc:
            show_error(exc)
            render_draft()

    def on_run(_button) -> None:
        nonlocal latest_result, latest_presentation, latest_config
        if handle_manual_action("run"):
            return
        output.clear_output()
        try:
            if latest_result is not None and any(
                item.records for item in latest_result.voltage_independent_results
            ):
                from .pipeline import finalize_voltage_independent_analysis

                independent_result = replace(latest_result, draft=controller.draft)

                def finalize_independent(_progress: OperationProgress) -> object:
                    check_cancelled()
                    return finalize_voltage_independent_analysis(independent_result)

                def publish_independent_final(value: object) -> None:
                    nonlocal latest_result, latest_export
                    assert isinstance(value, AnalysisResult)
                    latest_result = value
                    latest_export = None
                    controller.result = value
                    render_independent()
                    workflow_panel.selected_index = None
                    with output:
                        print(
                            "Final voltage-independent analysis complete. Review flags retained; "
                            "other global regions remain unresolved / not finalized."
                        )

                start_operation(
                    finalize_independent,
                    publish_independent_final,
                    preserve_results_on_cancel=True,
                )
                render_draft()
                return
            plan = final_analysis_plan()
            if plan is None:
                raise ValueError(
                    "Save decisions for every selected region before final analysis."
                )
            current_sources = sources()
            clear_results()

            def run_final(_progress: OperationProgress) -> object:
                config = _analysis_config(
                    current_sources[0],
                    plan.acquisition_profile,
                    source_kind=controller.profile_source_kind,
                    provenance=plan.preprocessing_provenance,
                )
                result = run_analysis_on_records(
                    load_records(current_sources),
                    config,
                    plan,
                    cancel_check=check_cancelled,
                )
                check_cancelled()
                presentation = build_global_presentation_payload(
                    result,
                    generation=operation_generation,
                )
                return result, config, presentation

            def publish_final(value: object) -> None:
                nonlocal latest_result, latest_presentation, latest_config
                latest_result, latest_config, latest_presentation = value  # type: ignore[misc]
                controller.result = latest_result
                if latest_result.plan is not None:
                    controller.resolved_plan = latest_result.plan
                presentation_panel.value = render_presentation(latest_presentation)
                result_gallery.set_result(latest_result)
                workflow_panel.selected_index = None

            start_operation(
                run_final,
                publish_final,
            )
            render_draft()
        except BaseException as exc:
            show_error(exc)
            render_draft()

    def on_cpa_band(_button) -> None:
        output.clear_output()
        try:
            if modality.value == "uvvis":
                raise ValueError(
                    "Choose NIR spectra before running the CPA 2000 cm⁻¹ comparison."
                )
            current_sources = sources()
            output_root = cpa_output.value.strip()
            if not output_root:
                raise ValueError("Provide a CPA output directory.")

            def run_cpa(progress: OperationProgress) -> object:
                report_path = run_cpa_band_analysis(
                    load_records(current_sources),
                    _cpa_band_output_dir(output_root),
                    progress_callback=progress,
                    cancel_check=check_cancelled,
                )
                check_cancelled()
                return Path(report_path)

            def publish_cpa(report_path: object) -> None:
                assert isinstance(report_path, Path)
                with output:
                    print(
                        "CPA 2000 cm⁻¹ comparison report written to "
                        f"{report_path}"
                    )

            start_operation(
                run_cpa,
                publish_cpa,
                preserve_results_on_cancel=True,
            )
            render_draft()
        except BaseException as exc:
            show_error(exc)
            render_draft()

    def replace_controller_plan(
        plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
        *,
        source_kind: ProfileSourceKind,
    ) -> None:
        replacement = build_staged_explorer_controller(
            mode="advanced" if source_kind == "workspace" else ui_mode.value,
            acquisition_profile=plan.acquisition_profile,
            discover_candidates=discover_callback,
            assess_regions=assess_callback,
            profile_source_kind=source_kind,
        )
        controller.__dict__.update(replacement.__dict__)
        clear_results()
        if isinstance(plan, ResolvedAnalysisPlan):
            draft = build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates,
                selected_regions=plan.selected_regions,
                recommendations=plan.recommendations,
                partial_decisions=plan.final_decisions,
                preprocessing_provenance=plan.preprocessing_provenance,
            )
            controller.draft = draft
            controller.last_valid_draft = draft
            controller.resolved_plan = plan
        else:
            controller.draft = plan
            controller.last_valid_draft = plan

    def on_merge(_button) -> None:
        if handle_manual_action("merge"):
            return
        output.clear_output()
        try:
            group = tuple(candidate_select.value)
            if len(group) < 2:
                raise ValueError("Select at least two candidates before merging.")
            already_grouped = {
                candidate_id
                for pending_group in merged_candidate_groups
                for candidate_id in pending_group
            }
            overlap = already_grouped.intersection(group)
            if overlap:
                raise ValueError(
                    "Candidate(s) already belong to a multi-peak group: "
                    f"{', '.join(sorted(overlap))}."
                )
            merged_candidate_groups.append(group)
            candidate_select.value = ()
            with output:
                print(f"Multi-peak group ({len(group)} peaks): {', '.join(group)}")
            render_draft()
        except BaseException as exc:
            show_error(exc)

    def on_cancel(_button) -> None:
        if handle_manual_action("cancel"):
            return
        output.clear_output()
        preserve_results = operation_preserves_results
        if not preserve_results:
            merged_candidate_groups.clear()
        was_active = active_operation()
        invalidate_operation(preserve_results=preserve_results)
        if not preserve_results:
            controller.cancel()
        render_draft()
        with output:
            print(
                "Cancellation requested."
                if was_active
                else "Restored the last valid staged draft."
            )

    def on_save_scenario(_button) -> None:
        output.clear_output()
        try:
            name = scenario_name.value.strip()
            if not name:
                raise ValueError("Provide a scenario name before saving.")
            scenarios[name] = build_staged_scenario_plan(
                name,
                controller.resolved_plan or controller.draft,
            )
            scenario_select.options = tuple((item, item) for item in scenarios)
            scenario_select.value = name
            with output:
                print(f"Saved scenario: {name}")
        except BaseException as exc:
            show_error(exc)

    def on_scenario(change) -> None:
        if change.get("name") != "value" or not change["new"]:
            return
        invalidate_operation()
        scenario = scenarios[change["new"]]
        replace_controller_plan(
            scenario.analysis_plan,
            source_kind=controller.profile_source_kind,
        )
        render_draft()

    def on_restore_workspace(_button) -> None:
        output.clear_output()
        try:
            payload = json.loads(workspace_payload.value)
            restored = restore_staged_explorer_workspace(payload)
            invalidate_operation()
            replace_controller_plan(
                restored.analysis_plan,
                source_kind=restored.profile_source_kind,
            )
            source_paths = (
                restored.workspace_state.selected_files
                or restored.workspace_state.uvvis_source_paths
            )
            if source_paths:
                source.unobserve(on_source_change, names="value")
                source.value = source_paths[0]
                source.observe(on_source_change, names="value")
            render_draft()
            with output:
                print(f"Restored workspace: {restored.workspace_state.name}")
        except BaseException as exc:
            show_error(exc)

    def on_write_report(_button) -> None:
        output.clear_output()
        try:
            if latest_result is None:
                raise ValueError("Run final analysis before writing a report.")
            destination = report_output.value.strip()
            if not destination:
                raise ValueError("Provide a report output directory.")
            if latest_result.voltage_independent_results:
                from .voltage_independent_reporting import write_voltage_independent_report

                report_path = write_voltage_independent_report(
                    replace(latest_result, draft=controller.draft), destination, cancel_check=check_cancelled,
                )
            else:
                from .reporting import write_report_manifest

                write_report_manifest(latest_result, destination)
                report_path = Path(destination) / "summary_manifest.json"
            with output:
                print(f"Report written to {report_path}")
                if latest_result.voltage_independent_results:
                    from IPython.display import HTML, display

                    display(HTML(f'<a href="{html.escape(Path(report_path).resolve().as_uri(), quote=True)}" target="_blank">Open voltage-independent report</a>'))
        except BaseException as exc:
            show_error(exc)

    def on_export(_button) -> None:
        nonlocal latest_export
        if handle_manual_action("export"):
            return
        output.clear_output()
        try:
            if latest_result is None:
                raise ValueError("Run final analysis before exporting.")
            destination = export_output.value.strip()
            if not destination:
                raise ValueError("Provide an export output directory.")
            if latest_result.voltage_independent_results:
                from .voltage_independent_reporting import write_voltage_independent_report

                independent_result = replace(latest_result, draft=controller.draft)

                def publish_independent_export(value: object) -> None:
                    nonlocal latest_export
                    latest_export = value
                    with output:
                        print(f"Voltage-independent report written to {value}")
                        from IPython.display import HTML, display

                        display(HTML(f'<a href="{html.escape(Path(value).resolve().as_uri(), quote=True)}" target="_blank">Open voltage-independent report</a>'))

                start_operation(
                    lambda _progress: write_voltage_independent_report(
                        independent_result, destination, cancel_check=check_cancelled,
                    ),
                    publish_independent_export,
                    preserve_results_on_cancel=True,
                )
                render_draft()
                return
            from .recording import NIRExportRequest, export_and_record_nir

            export_request = NIRExportRequest(
                base_dir=sources()[0],
                completed_result=latest_result,
                output_dir=destination,
                cancel_check=cancel_event.is_set,
            )

            def publish_export(value: object) -> None:
                nonlocal latest_export
                latest_export = value
                with output:
                    print(f"Export written to {destination}")

            start_operation(
                lambda _progress: export_and_record_nir(export_request), publish_export
            )
            render_draft()
        except BaseException as exc:
            show_error(exc)

    def on_publication_export(_button) -> None:
        output.clear_output()
        try:
            if latest_result is None or latest_result.plan is None or latest_config is None:
                raise ValueError("Run final analysis before exporting publication figures.")
            destination = export_output.value.strip()
            if not destination:
                raise ValueError("Provide a new export output directory.")
            result, config = latest_result, latest_config
            from .stark_publication_run import export_stark_publication_result

            def publish_package(package: object) -> None:
                nonlocal latest_result, latest_export
                latest_result, latest_export = package.result, package
                controller.result = latest_result
                result_gallery.set_result(latest_result, publication_context=package.context)
                with output:
                    print(f"Publication figures and exact data saved to {package.output_dir}")

            start_operation(
                lambda progress: export_stark_publication_result(
                    result, config, destination,
                    protocol_path=publication_protocol_path,
                    input_manifest_path=publication_input_manifest_path,
                    cancel_check=cancel_event.is_set,
                    progress_callback=lambda stage, completed, total: progress(
                        f"{stage}: {completed}/{total}")),
                publish_package, preserve_results_on_cancel=True,
            )
            render_draft()
        except BaseException as exc:
            show_error(exc)

    def on_advanced_overrides(_button) -> None:
        output.clear_output()
        try:
            if ui_mode.value != "advanced":
                raise ValueError("Switch to Advanced mode before applying overrides.")
            overrides = json.loads(advanced_overrides.value)
            if not isinstance(overrides, Mapping):
                raise ValueError("Advanced overrides must be a JSON object.")
            invalidate_operation()
            replacement = controller.with_advanced_overrides(overrides)
            controller.__dict__.update(replacement.__dict__)
            merged_candidate_groups.clear()
            render_draft()
        except BaseException as exc:
            show_error(exc)

    def on_source_change(change) -> None:
        if change.get("name") != "value":
            return
        invalidate_operation()
        controller.invalidate_for_source_change((str(change["new"]),))
        merged_candidate_groups.clear()
        render_draft()

    def on_preprocessing_change(change) -> None:
        if updating_preprocessing or change.get("name") != "value":
            return
        invalidate_operation()
        controller.invalidate_for_preprocessing_change(
            despike_enabled=despike_check.value,
            endpoint_leveling_enabled=endpoint_leveling_check.value,
        )
        merged_candidate_groups.clear()
        manual_bounds.value = ""
        render_draft()

    def on_mode(change) -> None:
        if change.get("name") != "value":
            return
        invalidate_operation()
        replacement = build_staged_explorer_controller(
            mode=change["new"],
            acquisition_profile=controller.draft.acquisition_profile,
            discover_candidates=discover_callback,
            assess_regions=assess_callback,
        )
        controller.__dict__.update(replacement.__dict__)
        merged_candidate_groups.clear()
        advanced = change["new"] == "advanced"
        advanced_overrides.disabled = not advanced
        apply_advanced_button.disabled = not advanced
        render_draft()
    preview_button.on_click(on_preview)
    legacy_controls["preview"].on_click(on_preview)
    select_button.on_click(on_select)
    legacy_controls["select"].on_click(on_select)
    merge_button.on_click(on_merge)
    assess_button.on_click(on_assess)
    legacy_controls["assess"].on_click(on_assess)
    decide_button.on_click(on_decide)
    legacy_controls["decide"].on_click(on_decide)
    run_button.on_click(on_run)
    legacy_controls["run"].on_click(on_run)
    cpa_button.on_click(on_cpa_band)
    cancel_button.on_click(on_cancel)
    legacy_controls["cancel"].on_click(on_cancel)
    save_scenario_button.on_click(on_save_scenario)
    scenario_select.observe(on_scenario, names="value")
    restore_workspace_button.on_click(on_restore_workspace)
    write_report_button.on_click(on_write_report)
    export_button.on_click(on_export)
    publication_export_button.on_click(on_publication_export)
    apply_advanced_button.on_click(on_advanced_overrides)
    region_select.observe(lambda _change: render_draft(), names="value")
    source.observe(on_source_change, names="value")
    despike_check.observe(on_preprocessing_change, names="value")
    endpoint_leveling_check.observe(on_preprocessing_change, names="value")
    ui_mode.observe(on_mode, names="value")
    workflow_panel = widgets.Accordion(
        children=(widgets.VBox([
            widgets.Box([modality, ui_mode], layout=widgets.Layout(flex_flow="row wrap")),
            source,
            profile_label,
            widgets.HTML("<b>Before peak search and fitting</b>"),
            despike_check,
            endpoint_leveling_check,
            widgets.HTML("<small>Applied to the full recorded range. Raw view stays original.</small>"),
            advanced_overrides,
            apply_advanced_button,
            widgets.HTML("<h4>Peak selection</h4>"),
            candidate_select,
            baseline_panel,
            manual_bounds,
            preview_button,
            merge_button,
            select_button,
            widgets.HTML("<h4>Global matrix and model assessment</h4>"),
            assess_button,
            region_select,
            widgets.HTML("<h4>Decision gate</h4>"),
            choice_box,
            decision_reason,
            assessment_panel,
            decide_button,
        ], layout=widgets.Layout(width="100%", max_width="100%", min_width="0", margin="0")),),
        selected_index=0,
        layout=widgets.Layout(width="100%", max_width="100%", min_width="0", margin="0"),
    )
    workflow_panel.set_title(0, "Analysis setup and staged decisions")
    saved_work_panel = widgets.Accordion(
        children=(widgets.VBox([
            widgets.Box([scenario_name, save_scenario_button, scenario_select], layout=widgets.Layout(flex_flow="row wrap")),
            workspace_payload,
            restore_workspace_button,
            widgets.Box([report_output, write_report_button], layout=widgets.Layout(flex_flow="row wrap")),
            export_output,
            export_button,
            publication_export_button,
        ], layout=widgets.Layout(min_width="0", margin="0")),),
        selected_index=None,
        layout=widgets.Layout(width="100%", max_width="100%", min_width="0", margin="0"),
    )
    saved_work_panel.set_title(0, "Save, restore and export")
    app = widgets.VBox(
        [
            widgets.HTML("<h3>Staged SERS Explorer</h3>"),
            workflow_panel,
            run_button,
            cpa_output,
            cpa_button,
            result_gallery.widget,
            independent_panel,
            widgets.Accordion(children=(presentation_panel,), titles=("Analysis status and provenance",), selected_index=None),
            manual_qa_panel,
            manual_qa_gallery,
            saved_work_panel,
            cancel_button,
            legacy_control_box,
            output,
        ],
        layout=widgets.Layout(width="100%", max_width="100%", min_width="0", margin="0"),
    )

    def load_manual_qa_scenario(
        scenario_id: str,
        state: Mapping[str, object],
        owned_output: str | Path,
    ) -> None:
        nonlocal manual_qa
        output_path = Path(owned_output).resolve(strict=True)
        if Path(scenario_id).name != scenario_id or scenario_id in {"", ".", ".."}:
            raise ValueError("Manual QA scenario id must be a plain name.")
        manual_qa = {
            "scenario_id": scenario_id,
            "fixture": state.get("fixture", ""),
            "collision_filename": state.get("collision_filename", "result.json"),
            "selected_peak_count": int(state.get("selected_peak_count", 1)),
            "draft_lifecycle": "regions_selected",
            "final_ready": False,
            "assessment_generation_valid": False,
            "operation_status": "ready",
            "operation_pending": False,
            "figure_keys": (),
            "artifact_paths": {},
            "_owned_artifact_hashes": {},
            "owned_output": str(output_path),
            "_action_history": [],
            "_input_generation": 0,
            "_assessment_generation": None,
            "_decision_generation": None,
            "_final_generation": None,
        }
        decision_reason.value = str(state.get("override_reason", ""))
        if scenario_id == "manual_cancel_during_gallery_export":
            manual_qa.update(
                recommendation_status="eligible",
                draft_lifecycle="resolved",
                final_ready=True,
                assessment_generation_valid=True,
            )
            manual_set_figure_keys(canonical_figure_names[:2])
        update_manual_controls()
        refresh_manual_qa_projection()

    def manual_qa_set_export_destination(destination: str | Path) -> None:
        if manual_qa is None:
            raise RuntimeError("Load a manual QA scenario before setting export output.")
        target = Path(destination).resolve(strict=True)
        if not target.is_dir():
            raise ValueError("Manual QA export output must be an existing directory.")
        owned_output = Path(str(manual_qa["owned_output"])).resolve(strict=True)
        if target != owned_output and owned_output not in target.parents:
            raise ValueError("Manual QA export output must remain inside owned output.")
        manual_qa["export_destination"] = str(target)
        export_output.value = str(target)

    def manual_qa_collision_target() -> str:
        if manual_qa is None or "export_destination" not in manual_qa:
            raise RuntimeError("Manual QA export output has not been set.")
        filename = Path(str(manual_qa["collision_filename"]))
        if filename.name != str(filename) or filename.name in {"", ".", ".."}:
            raise ValueError("Manual QA collision filename must be a plain filename.")
        return str(Path(str(manual_qa["export_destination"])) / filename)

    def manual_qa_export_html(destination: str | Path, title: str) -> str:
        if manual_qa is None:
            raise RuntimeError("Load a manual QA scenario before exporting HTML.")
        requested_target = Path(destination)
        resolved_parent = requested_target.parent.resolve(strict=True)
        target = resolved_parent / requested_target.name
        owned_output = Path(str(manual_qa["owned_output"])).resolve(strict=True)
        if resolved_parent != owned_output and owned_output not in resolved_parent.parents:
            raise ValueError("Manual QA HTML must remain inside owned output.")
        if target.suffix.lower() != ".html":
            raise ValueError("Manual QA browser artifact must use an .html extension.")
        expected_actions = {
            "manual_happy_one_peak_global_fit": ("assess", "decide", "run"),
            "manual_happy_two_peak_global_fit": ("merge", "assess", "decide", "run"),
            "manual_ambiguous_recommendation": ("assess", "decide"),
            "manual_no_eligible_status_panels": ("assess",),
            "manual_less_than_two_global_voltages": ("assess",),
            "manual_less_than_three_slope_voltages": ("assess", "decide", "run"),
            "manual_replicate_and_missing_voltage_status": ("assess", "decide", "run"),
            "manual_candidate_matrix_failure": ("assess",),
            "manual_stale_assessment_rejected_after_input_hash_change": (
                "assess",
                "select",
                "run",
            ),
            "manual_cancel_during_assessment": ("assess", "cancel"),
            "manual_cancel_during_gallery_export": ("run", "cancel"),
            "manual_export_collision_no_overwrite": (
                "assess",
                "decide",
                "run",
                "export",
            ),
        }
        scenario_id = str(manual_qa["scenario_id"])
        if tuple(manual_qa.get("_action_history", ())) != expected_actions.get(
            scenario_id
        ):
            raise RuntimeError("Manual QA scenario actions are incomplete or out of order.")
        input_generation = int(manual_qa.get("_input_generation", 0))
        if manual_qa.get("final_status") == "complete":
            if not all(
                manual_qa.get(key) == input_generation
                for key in (
                    "_assessment_generation",
                    "_decision_generation",
                    "_final_generation",
                )
            ):
                raise RuntimeError("Manual QA final provenance is not current.")
        elif manual_qa.get("draft_lifecycle") == "resolved" and scenario_id not in {
            "manual_cancel_during_gallery_export",
        }:
            if manual_qa.get("_decision_generation") != input_generation:
                raise RuntimeError("Manual QA decision provenance is not current.")

        controls = (
            preview_button,
            select_button,
            assess_button,
            decide_button,
            run_button,
            export_button,
            cancel_button,
        )
        button_html = "".join(
            "<button type='button' aria-label='{}'{}>{}</button>".format(
                html.escape(control.description, quote=True),
                " disabled" if control.disabled else "",
                html.escape(control.description),
            )
            for control in controls
        )
        status_panel = manual_qa.get("recommendation_status") == "no_eligible_model"
        gallery_html = "".join(
            "<figure><img src='data:image/png;base64,{}' width='640' height='320' "
            "alt='{}: {}'><figcaption>{}: {}</figcaption></figure>".format(
                base64.b64encode(manual_qa_pngs[name]).decode("ascii"),
                "Status panel" if status_panel else "Gallery figure",
                html.escape(name, quote=True),
                "Status panel" if status_panel else "Gallery figure",
                html.escape(name),
            )
            for name in manual_qa.get("figure_keys", ())
            if name in manual_qa_pngs
        )
        document = """<!doctype html>
<html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>{title}</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#f8fafc;color:#172033;font:16px/1.45 system-ui,sans-serif}}
main{{width:min(1100px,100%);margin:auto;padding:20px}} h1{{font-size:1.6rem}}
.banner,.status{{border:2px solid #b45309;border-radius:8px;background:#fff7ed;padding:12px;margin:12px 0}}
.status ul{{margin:6px 0 0;padding-left:22px;columns:2}} .status li{{break-inside:avoid}}
.workflow{{display:grid;gap:12px}} .stage{{background:white;border:1px solid #cbd5e1;border-radius:8px;padding:14px}}
.controls{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:8px}}
button{{min-height:44px;white-space:normal;text-align:left;padding:8px 12px}} button:disabled{{opacity:.55}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:14px}}
figure{{margin:0;background:white;border:1px solid #cbd5e1;padding:10px}} img{{display:block;max-width:100%;height:auto}}
figcaption{{padding-top:6px;font-weight:600}} @media(max-width:600px){{main{{padding:12px}}}}
</style></head><body><main>
<h1>Staged SERS Explorer</h1><div class='banner'><strong>Fixture / non-scientific manual QA</strong></div>
<div class='status'>{status}</div>
<div class='workflow'>
<section class='stage' aria-labelledby='peak-stage'><h2 id='peak-stage'>Peak selection</h2></section>
<section class='stage' aria-labelledby='global-stage'><h2 id='global-stage'>Global matrix and model assessment</h2></section>
<section class='stage' aria-labelledby='decision-stage'><h2 id='decision-stage'>Decision gate</h2></section>
<section class='stage' aria-labelledby='gallery-stage'><h2 id='gallery-stage'>Final gallery</h2></section>
</div><section aria-label='Workflow controls'><h2>Workflow controls</h2><div class='controls'>{buttons}</div></section>
<section aria-label='Analysis gallery'><h2>Analysis gallery</h2>
<div class='gallery'>{gallery}</div></section></main></body></html>""".format(
            title=html.escape(str(title)),
            buttons=button_html,
            status=manual_qa_panel.value,
            gallery=gallery_html,
        )
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(document)
        return str(target)

    def manual_qa_wait_idle() -> None:
        if manual_qa is not None:
            return
        deadline = monotonic() + 5.0
        while not app_closed:
            operation_complete.wait(0.02)
            poll_operations()
            result_gallery.poll()
            if not active_operation() and not result_gallery.pending:
                break
            if monotonic() >= deadline:
                break
            threading.Event().wait(0.01)

    def manual_qa_snapshot() -> dict[str, object]:
        if manual_qa is None:
            gallery_snapshot = result_gallery.snapshot()
            figure_keys = tuple(dict.fromkeys(name for _region, name in gallery_snapshot["rendered_keys"]))
            return {
                "operation_status": (
                    "ready" if latest_presentation is None else latest_presentation.operation_status
                ),
                "draft_lifecycle": controller.draft.lifecycle,
                "final_ready": final_analysis_ready(),
                "figure_keys": figure_keys,
                "artifact_paths": {},
                **gallery_snapshot,
            }
        return {
            key: value
            for key, value in manual_qa.items()
            if key
            not in {
                "scenario_id",
                "fixture",
                "owned_output",
                "operation_pending",
                "_action_history",
                "_input_generation",
                "_assessment_generation",
            "_decision_generation",
            "_final_generation",
                "_owned_artifact_hashes",
            }
        }

    def manual_qa_owned_resources() -> dict[str, int]:
        gallery_resources = result_gallery.owned_resources()
        return {
            "worker_threads": int(active_operation()) + gallery_resources["worker_threads"],
            "open_figures": gallery_resources["open_figures"],
        }

    def public_global_presentation_payload() -> object:
        if latest_presentation is not None:
            rendered_keys = result_gallery.snapshot()["rendered_keys"]
            return replace(
                latest_presentation,
                figure_names=tuple(dict.fromkeys(name for _region, name in rendered_keys)),
                regions=tuple(
                    replace(region, figure_keys=tuple(
                        key for key in rendered_keys if key[0] == region.region_id
                    ))
                    for region in latest_presentation.regions
                ),
            )
        snapshot = manual_qa_snapshot()
        return {
            "operation_status": snapshot["operation_status"],
            "status_summary": snapshot.get("recommendation_status", ""),
            "figure_keys": snapshot["figure_keys"],
        }

    app.load_manual_qa_scenario = load_manual_qa_scenario
    app.manual_qa_wait_idle = manual_qa_wait_idle
    app.manual_qa_snapshot = manual_qa_snapshot
    app.manual_qa_owned_resources = manual_qa_owned_resources
    app.manual_qa_set_export_destination = manual_qa_set_export_destination
    app.manual_qa_collision_target = manual_qa_collision_target
    app.manual_qa_export_html = manual_qa_export_html
    app.global_presentation_payload = public_global_presentation_payload
    app.result_gallery_snapshot = result_gallery.snapshot
    app.completed_analysis_result = lambda: latest_result
    app.latest_publication_export = lambda: latest_export if hasattr(latest_export, "context") else None
    app.poll_operations = poll_operations
    original_close = app.close

    def close_app() -> None:
        nonlocal app_closed, operation_generation
        if app_closed:
            return
        with operation_event_lock:
            app_closed = True
            operation_generation += 1
            cancel_event.set()
            while not operation_events.empty():
                operation_events.get_nowait()
        result_gallery.close()
        original_close()

    app.close = close_app
    render_draft()
    return app
