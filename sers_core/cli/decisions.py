"""Apply reviewed regions and analyst model decisions."""
from __future__ import annotations

import argparse
from typing import Sequence, cast

import numpy as np

from sers_core.types import AnalysisPlanDraft, ModelFamily, ResolvedAnalysisPlan

from .contracts import CLIUsageError
from .source_scope import normalize_analysis_type


def _staged_selected_regions(draft, requested_regions: Sequence[Sequence[float]]):
    from sers_core.config import build_analysis_plan_draft
    from sers_core.types import SelectedRegion, canonical_sha256

    if draft.candidates is None:
        raise CLIUsageError(
            "Region selection requires discovered candidate evidence."
        )
    if requested_regions:
        selected = []
        for index, values in enumerate(requested_regions, start=1):
            low, high = float(values[0]), float(values[1])
            if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                raise CLIUsageError(
                    f"--region #{index} must be a finite increasing pair."
                )
            candidate_ids = tuple(
                candidate.candidate_id
                for candidate in draft.candidates.candidates
                if low <= candidate.center_cm1 <= high
            )
            region_id = "region-" + canonical_sha256(
                {
                    "bounds_cm1": (low, high),
                    "candidate_ids": candidate_ids,
                    "selection_origin": "cli_plan",
                }
            )[:12]
            selected.append(
                SelectedRegion(
                    region_id=region_id,
                    bounds_cm1=(low, high),
                    candidate_ids=candidate_ids,
                    selection_origin="cli_plan",
                    rationale=f"Explicit CLI region #{index}.",
                )
            )
        selected_regions = tuple(selected)
        suggested_regions = draft.suggested_regions
    else:
        selected_regions = tuple(draft.suggested_regions)
        suggested_regions = ()
    if not selected_regions:
        return None
    return build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        suggested_regions=suggested_regions,
        selected_regions=selected_regions,
        preprocessing_provenance=draft.preprocessing_provenance,
    )


def _preflight_decision_mode(args: argparse.Namespace) -> None:
    supplied = any(
        getattr(args, name, None) is not None
        for name in ("decide", "decision_reason", "decided_by")
    )
    if supplied and (
        getattr(args, "gui", False)
        or normalize_analysis_type(getattr(args, "analysis_type", "nir")) == "uvvis"
        or getattr(args, "publication_phase", None) is not None
    ):
        raise CLIUsageError("Decision options require the staged NIR/SERS CLI.")


def _apply_staged_decisions(
    args: argparse.Namespace, plan: ResolvedAnalysisPlan | AnalysisPlanDraft | None,
) -> ResolvedAnalysisPlan | AnalysisPlanDraft | None:
    from sers_core.config import (
        build_analysis_plan_draft,
        build_decision_reason,
        validate_analysis_plan_draft,
    )
    from sers_core.types import FinalRegionDecision, ModelChoice

    _preflight_decision_mode(args)
    requests: list[list[str]] | None = getattr(args, "decide", None)
    reason: str | None = getattr(args, "decision_reason", None)
    decided_by: str | None = getattr(args, "decided_by", None)
    if requests is None:
        if reason is not None or decided_by is not None:
            raise CLIUsageError("--decision-reason and --decided-by require --decide.")
        return plan
    for name, value in (("--decision-reason", reason), ("--decided-by", decided_by)):
        if value is not None and not value.strip():
            raise CLIUsageError(f"{name} must be nonblank when supplied.")
    geometry = (
        "region", "search_range", "fallback_region", "region_width", "roi_step",
        "minimum_relative_prominence", "minimum_separation_cm1",
        "minimum_width_cm1", "maximum_width_cm1",
        "aggregation_tolerance_cm1", "minimum_support_fraction",
        "minimum_support_records", "smoothing_window_cm1",
    )
    if getattr(args, "discover_only", False) or any(
        getattr(args, name, None) not in (None, []) for name in geometry
    ):
        raise CLIUsageError("--decide cannot change discovery or region geometry.")
    if not isinstance(plan, AnalysisPlanDraft) or plan.lifecycle not in {
        "assessed", "awaiting_decisions",
    }:
        raise CLIUsageError("--decide requires an authenticated assessed or awaiting-decisions draft.")
    validate_analysis_plan_draft(plan)
    recommendations = {item.region_id: item for item in plan.recommendations}
    decisions = {item.region_id: item for item in plan.partial_decisions}
    seen: set[str] = set()
    reason_consumed = False
    changed = False
    for request in requests:
        if len(request) != 3:
            raise CLIUsageError("--decide requires REGION_ID FAMILY COMPONENT_COUNT.")
        region_id, family, count_text = request
        if region_id in seen:
            raise CLIUsageError(f"Duplicate decision region: {region_id}")
        seen.add(region_id)
        recommendation = recommendations.get(region_id)
        if recommendation is None:
            raise CLIUsageError(f"Unknown assessed region: {region_id}")
        try:
            choice = ModelChoice(cast(ModelFamily, family), int(count_text))
        except (TypeError, ValueError) as exc:
            raise CLIUsageError(f"Invalid model choice for {region_id}: {exc}") from exc
        assessment = next(
            (item for item in recommendation.assessments if item.choice == choice), None,
        )
        if (
            recommendation.assessment_operation != "ready"
            or recommendation.assessment_input_sha256 is None
            or assessment is None
            or assessment.fit_status != "fit_success"
        ):
            raise CLIUsageError(
                f"No finite fit solution was found; reselect region(s): "
                f"{region_id} {family} {count_text}"
            )
        existing = decisions.get(region_id)
        if existing is not None:
            if existing.choice != choice:
                raise CLIUsageError(f"A different partial decision already exists for {region_id}.")
            if decided_by is not None and existing.decided_by != decided_by:
                raise CLIUsageError(f"Conflicting --decided-by for {region_id}.")
            if reason is not None:
                if existing.origin != "analyst_override" or existing.override_reason != reason:
                    raise CLIUsageError(f"Conflicting --decision-reason for {region_id}.")
                reason_consumed = True
            continue
        accept = (
            recommendation.status == "recommended"
            and recommendation.recommendation == choice
        )
        if accept:
            origin = "analyst_accept"
            decision_reason = build_decision_reason(
                recommendation, f"{family}_{choice.component_count}", origin,
            )
        else:
            if reason is None:
                raise CLIUsageError(f"Override for {region_id} requires --decision-reason.")
            origin = "analyst_override"
            decision_reason = reason
            reason_consumed = True
        decisions[region_id] = FinalRegionDecision(
            region_id=region_id, choice=choice, origin=origin,
            override_reason=decision_reason, decided_by=decided_by, decided_at=None,
        )
        changed = True
    if reason is not None and not reason_consumed:
        raise CLIUsageError("--decision-reason was not consumed by an analyst override.")
    if not changed:
        return plan
    ordered = tuple(decisions[item.region_id] for item in plan.selected_regions if item.region_id in decisions)
    return build_analysis_plan_draft(
        lifecycle="assessed" if len(ordered) == len(plan.selected_regions) else "awaiting_decisions",
        acquisition_profile=plan.acquisition_profile, candidates=plan.candidates,
        suggested_regions=plan.suggested_regions, selected_regions=plan.selected_regions,
        recommendations=plan.recommendations, partial_decisions=ordered,
        preprocessing_provenance=plan.preprocessing_provenance,
    )
