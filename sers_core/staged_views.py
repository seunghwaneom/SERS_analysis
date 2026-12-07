"""Front-end-neutral staged workflow controller, card builders, and HTML views.

This module intentionally avoids importing notebook widgets (``ipywidgets``,
``IPython``) or desktop/browser toolkits so that ``sers_core.session_workflow``
and ``sers_panel`` can consume staged presentation helpers without UI coupling.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from datetime import datetime
from dataclasses import dataclass, replace
import html
import json
from math import isfinite
from pathlib import Path
from typing import Callable, Literal, Mapping

from .candidate_discovery import BaselineMethodEvidence, decode_baseline_execution
from .config import (
    AnalysisConfig,
    RegionProposal,
    accept_recommended_decisions,
    acquisition_profile_sha256,
    assert_region_selection_allowed,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    can_accept_recommended_decisions,
    candidate_region_bounds,
    derive_acquisition_profile,
    replace_migration_baseline,
    resolve_analysis_plan,
    validate_acquisition_profile,
    validate_analysis_plan_draft,
    validate_resolved_analysis_plan,
)
from .fit_status import descriptive_assessment_status
from .rejection_catalog import RejectionCategory, category_label, describe_rejection
from .scenarios import ExplorerWorkspaceState, load_workspace_state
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
    PeakCandidate,
    ResolvedAnalysisPlan,
    SelectedRegion,
    WarningEvidence,
    _canonical_json_value,
    freeze_json_mapping,
)
from .ui_text import tr
from .workspace_ux import format_number_ko, format_rejection_ko, format_status_ko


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
        default_profile_factory: Callable[[], AcquisitionProfile] = built_in_acquisition_profile,
    ) -> None:
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in {"basic", "advanced"}:
            raise ValueError("Staged Explorer mode must be 'basic' or 'advanced'.")
        validated_source_kind = _validated_profile_source_kind(
            profile_source_kind
        )
        self._default_profile_factory = default_profile_factory
        if normalized_mode == "basic":
            profile = self._default_profile_factory()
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
            baseline = self._default_profile_factory().discovery.baseline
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
            default_profile_factory=self._default_profile_factory,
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
    default_profile_factory: Callable[[], AcquisitionProfile] = built_in_acquisition_profile,
) -> StagedExplorerController:
    normalized_mode = str(mode).strip().lower()
    if profile_source_kind is None:
        source_kind: ProfileSourceKind = (
            "built_in"
            if normalized_mode == "basic"
            or acquisition_profile == default_profile_factory()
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
        default_profile_factory=default_profile_factory,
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
        "generalized_gaussian": "Generalized Gaussian (super-Gaussian)",
        "uniform_lorentzian": "Uniform distribution–Lorentzian convolution",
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

_BLOCKER_WARNING_CODES = frozenset({
    "ill_conditioned_covariance",
    "optimization_budget_exhausted",
    "fit_failed",
    "nonfinite_information_criterion",
    "chi_square_undefined",
    "aicc_undefined",
})
_CAUTION_WARNING_CODES = frozenset({
    "below_minimum_prominence",
    "width_out_of_bounds",
    "center_at_or_outside_bound",
    "insufficient_component_separation",
    "multi_start_no_common_basin",
    "multi_start_excess_center_spread",
    "multi_start_excess_fwhm_spread",
    "active_parameter_bound",
    "component_identity_ambiguous",
    "possible_saturation",
    "nonpositive_height",
    "recommended_with_blocker_warnings",
})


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


def _warning_tier(code: str) -> Literal["blocker", "caution", "info"]:
    if code in _BLOCKER_WARNING_CODES:
        return "blocker"
    if code in _CAUTION_WARNING_CODES:
        return "caution"
    return "info"


def assessment_warning_tiers(assessment: ModelAssessment) -> dict[str, tuple[str, ...]]:
    """Group model warnings into blocker, caution, and info tiers."""
    grouped: dict[str, list[str]] = {"blocker": [], "caution": [], "info": []}
    for code in assessment_warning_codes(assessment):
        grouped[_warning_tier(code)].append(code)
    return {tier: tuple(codes) for tier, codes in grouped.items()}


def _tier_label(tier: str) -> str:
    return {
        "blocker": tr("Blocker", "차단"),
        "caution": tr("Caution", "주의"),
        "info": tr("Info", "참고"),
    }[tier]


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
            if not codes:
                return tr("none", "없음")
            tier_counts: dict[str, int] = {}
            counts: dict[RejectionCategory, int] = {}
            for code in codes:
                tier = _warning_tier(code)
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
                category = describe_rejection(code).category
                counts[category] = counts.get(category, 0) + 1
            tiers_html = "".join(
                f'<span class="sers-assessment__warning-tier sers-assessment__warning-tier--{tier}" '
                f'data-warning-tier="{tier}" data-warning-count="{tier_counts[tier]}">'
                f'{html.escape(_tier_label(tier))} {tier_counts[tier]}</span>'
                for tier in ("blocker", "caution", "info")
                if tier in tier_counts
            )
            categories_html = "".join(
                '<span class="sers-assessment__warning-category" '
                f'data-warning-category="{category}" data-warning-count="{count}">'
                f'{html.escape(category_label(category))} {count}</span>'
                for category, count in counts.items()
            )
            return tiers_html + categories_html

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
        sensitivity = warning_summary(sensitivity_codes) if sensitivity_codes else ""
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
.sers-assessment__status-cell,.sers-assessment__warning-category,.sers-assessment__warning-tier{white-space:nowrap}
.sers-assessment__warning-category{display:block}
.sers-assessment__warning-tier{display:inline-block;margin:0 4px 4px 0;border-radius:999px;padding:1px 7px;font-size:11px;font-weight:700}
.sers-assessment__warning-tier--blocker{background:var(--sers-danger-soft,#F4DEDA);color:var(--sers-danger,#A9473F)}
.sers-assessment__warning-tier--caution{background:var(--sers-surface-alt,#E9EEE9);color:var(--sers-ink,#173034)}
.sers-assessment__warning-tier--info{background:var(--sers-accent-soft,#D6EAE6);color:var(--sers-accent-dark,#075F5B)}
.sers-assessment caption .sers-assessment__warning-category,.sers-assessment caption .sers-assessment__warning-tier{display:inline}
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
