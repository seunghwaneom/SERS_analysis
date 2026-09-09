"""Auditable fit-window proposals from observed peak widths and analyst padding."""
from __future__ import annotations

from collections.abc import Collection
import math
from typing import TypedDict

from .types import CandidateSet, SelectedRegion


class FitWindowAudit(TypedDict):
    policy: str
    selected_candidate_ids: list[str]
    padding_cm1: float
    requested_bounds_cm1: list[float]
    actual_bounds_cm1: list[float]
    clipped: bool
    additional_candidate_ids: list[str]
    width_unavailable_candidate_ids: list[str]
    caveat: str


def padded_peak_region(
    candidates: CandidateSet, ids: Collection[str], *, padding_cm1: float = 200.0,
) -> tuple[SelectedRegion, FitWindowAudit]:
    """Enclose observed FWHM intervals, retain neighbors, and clip to native data.

    A peak has no finite mathematical start or end. Missing width evidence uses
    the observed center alone and is reported rather than inventing a width.
    Padding is an analyst choice, not an estimate of an optimal fitting domain.
    """
    if isinstance(padding_cm1, bool) or not math.isfinite(padding_cm1) or padding_cm1 < 0:
        raise ValueError("Padding must be finite and nonnegative in cm-1.")
    catalogue = {peak.candidate_id: peak for peak in candidates.candidates}
    selected = tuple(sorted(ids))
    if not selected or len(selected) != len(set(selected)) or set(selected) - catalogue.keys():
        raise ValueError("Select known, unique candidate IDs before padding a region.")
    supports = []
    missing_widths = set()
    for key in selected:
        peak = catalogue[key]
        for observation in peak.observations or (peak,):
            width = observation.width_cm1
            if width is None:
                width = peak.width_cm1
            if width is None:
                width = 0.0
                missing_widths.add(key)
            supports.append((observation.center_cm1 - width / 2,
                             observation.center_cm1 + width / 2))
    requested = (min(low for low, _ in supports) - padding_cm1,
                 max(high for _, high in supports) + padding_cm1)
    native_low, native_high = candidates.search_range_cm1
    bounds = (max(native_low, requested[0]), min(native_high, requested[1]))
    if bounds[0] >= bounds[1]:
        raise ValueError("Padded region has no positive native coverage.")
    included = tuple(peak.candidate_id for peak in candidates.candidates
                     if bounds[0] <= peak.center_cm1 <= bounds[1])
    audit: FitWindowAudit = {
        "policy": "observed_FWHM_envelope_plus_padding_clipped_to_native_domain",
        "selected_candidate_ids": list(selected),
        "padding_cm1": float(padding_cm1),
        "requested_bounds_cm1": list(requested),
        "actual_bounds_cm1": list(bounds),
        "clipped": bounds != requested,
        "additional_candidate_ids": sorted(set(included) - set(selected)),
        "width_unavailable_candidate_ids": sorted(missing_widths),
        "caveat": "Compare padding and baseline sensitivity. Missing widths use centers only. "
                  "Do not rank AICc across different spectral observation domains.",
    }
    region = SelectedRegion(
        "region-1", bounds, included, "manual",
        "Analyst-selected padded global-fit region; discovered neighbors retained.",
    )
    return region, audit
