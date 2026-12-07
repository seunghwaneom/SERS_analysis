"""Expansion-only alignment of independently selected fitting regions.

Callers group cohorts by literal molecule before matching. Region IDs and peak
names are local labels, not evidence that two spectral intervals correspond.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from math import isfinite
from typing import Mapping, Sequence

from .config import assert_region_selection_allowed, build_analysis_plan_draft
from .types import AnalysisPlanDraft, SelectedRegion, canonical_json_bytes


@dataclass(frozen=True, slots=True)
class RegionSpan:
    cohort_id: str
    region_id: str
    bounds_cm1: tuple[float, float]


@dataclass(frozen=True, slots=True)
class RegionExpansion:
    source: RegionSpan
    bounds_cm1: tuple[float, float]
    matched_regions: tuple[RegionSpan, ...]


def plan_region_alignment(
    cohorts: Mapping[str, Sequence[SelectedRegion]],
) -> tuple[RegionExpansion, ...]:
    """Union unambiguous overlapping intervals of the same literal molecule.

    A component must contain at most one interval per cohort, and all members
    must share a positive-width intersection. Disjoint or endpoint-only pairs
    do not match. Bridging two neighboring regions is refused, never merged.
    """
    spans = [RegionSpan(key, region.region_id, region.bounds_cm1)
             for key, regions in cohorts.items() for region in regions]
    remaining = set(range(len(spans)))
    changes = []
    while remaining:
        component = {min(remaining)}
        pending = list(component)
        remaining -= component
        while pending:
            current = spans[pending.pop()]
            linked = {index for index in remaining if (
                current.cohort_id != spans[index].cohort_id
                and max(current.bounds_cm1[0], spans[index].bounds_cm1[0])
                < min(current.bounds_cm1[1], spans[index].bounds_cm1[1])
            )}
            remaining -= linked
            component |= linked
            pending.extend(sorted(linked))
        if len(component) < 2:
            continue
        members = tuple(spans[index] for index in sorted(component))
        if (len({item.cohort_id for item in members}) != len(members)
                or max(item.bounds_cm1[0] for item in members)
                >= min(item.bounds_cm1[1] for item in members)):
            labels = ", ".join(f"{item.cohort_id}/{item.region_id}" for item in members)
            raise ValueError(f"Ambiguous overlapping regions; review their bounds: {labels}.")
        bounds = (min(item.bounds_cm1[0] for item in members),
                  max(item.bounds_cm1[1] for item in members))
        changes.extend(RegionExpansion(item, bounds, members)
                       for item in members if item.bounds_cm1 != bounds)
    return tuple(changes)


def expanded_region_draft(
    draft: AnalysisPlanDraft,
    changes: Sequence[RegionExpansion],
    *,
    native_domain: tuple[float, float] | None = None,
) -> AnalysisPlanDraft:
    """Validate all expansions before retiring old assessments and decisions."""
    if not changes:
        return draft
    if (draft.lifecycle not in {"regions_selected", "assessed", "awaiting_decisions"}
            or draft.candidates is None):
        raise ValueError("Select fitting regions before aligning their bounds.")
    updates = {item.source.region_id: item for item in changes}
    regions = {item.region_id: item for item in draft.selected_regions}
    if len(updates) != len(changes) or set(updates) - regions.keys():
        raise ValueError("Region alignment must reference distinct selected regions.")
    proposed = []
    for region in draft.selected_regions:
        change = updates.get(region.region_id)
        if change is None:
            proposed.append(region)
            continue
        low, high = change.bounds_cm1
        if region.bounds_cm1 != change.source.bounds_cm1:
            raise ValueError("Region alignment is stale; review the current bounds again.")
        if (not all(isfinite(value) for value in (low, high)) or low >= high
                or low > region.bounds_cm1[0] or high < region.bounds_cm1[1]):
            raise ValueError("Aligned bounds must be finite and may only expand a region.")
        for domain in (draft.candidates.search_range_cm1, native_domain):
            if domain is not None and (low < domain[0] or high > domain[1]):
                raise ValueError(
                    f"{region.region_id}: aligned bounds {low:g}–{high:g} cm⁻¹ exceed "
                    f"available coverage {domain[0]:g}–{domain[1]:g} cm⁻¹."
                )
        # Candidate identities always come from this cohort, including candidates
        # newly enclosed by the expansion. Observations are never transferred.
        candidate_ids = tuple(item.candidate_id for item in draft.candidates.candidates
                              if low <= item.center_cm1 <= high)
        proposed.append(replace(
            region, bounds_cm1=(low, high), candidate_ids=candidate_ids,
            selection_origin="manual",
            rationale="Aligned to the union of overlapping same-molecule fitting regions.",
        ))
    assert_region_selection_allowed((), proposed, candidates=draft.candidates.candidates)
    provenance = json.loads(canonical_json_bytes(draft.preprocessing_provenance))
    history = list(provenance.get("region_alignment_history", ()))
    history.append({"prior_plan_sha256": draft.content_sha256,
                    "changes": [asdict(item) for item in changes]})
    provenance["region_alignment_history"] = history
    return build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates, suggested_regions=draft.suggested_regions,
        selected_regions=tuple(proposed), preprocessing_provenance=provenance,
        schema_version=draft.schema_version,
    )
