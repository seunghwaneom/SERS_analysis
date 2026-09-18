from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, assert_never

import numpy as np
import pytest

from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import build_analysis_plan_draft
from sers_core.spot_combination import spot_record_id
from sers_core.types import AnalysisPlanDraft, SelectedRegion, SpectralRecord
from sers_local_gui.cc_comparison import cc_candidate_choices, select_cc_raw_records
from tests.test_candidate_discovery import _endpoint_profile, _gaussian, _record
from tests.test_spot_gui_controls import make_app


def _scope_fixture() -> tuple[AnalysisPlanDraft, tuple[SpectralRecord, ...]]:
    """Root has four peaks; spot A has three, without a local 1991 peak."""
    x = np.linspace(1950.0, 2300.0, 1401)
    records = []
    for spot in ("SPOT A", "SPOT B"):
        centers = (2205.0, 2245.0, 2270.0)
        if spot.endswith("B"):
            centers = (1991.0, *centers)
        y = sum((_gaussian(x, center, 2.0, 10.0) for center in centers), np.zeros_like(x))
        for index, voltage in enumerate((-0.4, 0.0, 0.4)):
            records.append(replace(
                _record(f"{spot}/{index}", x, y), voltage=voltage, suffix=index,
                spot_folder=spot, spot_letter=spot[-1],
                metadata={"voltage_kind": "applied", "is_voltage_applied": True},
            ))
    profile = _endpoint_profile()
    profile = replace(profile, region_search=replace(
        profile.region_search, search_range_cm1=(1950.0, 2300.0),
    ))
    candidates = discover_peak_candidates(records, profile)
    regions = tuple(SelectedRegion(
        region_id=f"region-{index}",
        bounds_cm1=(candidate.center_cm1 - 8.0, candidate.center_cm1 + 8.0),
        candidate_ids=(candidate.candidate_id,), selection_origin="manual",
        rationale="Confirmed in the synthetic root discovery scope.",
    ) for index, candidate in enumerate(candidates.candidates))
    draft = build_analysis_plan_draft(
        lifecycle="selected", acquisition_profile=profile, candidates=candidates,
        selected_regions=regions, preprocessing_provenance={},
    )
    return draft, tuple(records)


def test_root_candidate_scope_pin() -> None:
    draft, records = _scope_fixture()
    assert draft.candidates is not None
    local = discover_peak_candidates(list(records[:3]), draft.acquisition_profile)
    assert len(draft.candidates.candidates) == 4
    assert len(local.candidates) == 3
    imported = draft.candidates.candidates[0]
    assert imported.center_cm1 == pytest.approx(1991.0)
    assert (imported.support_record_count, imported.total_record_count) == (3, 6)
    assert all(item.record_id not in local.record_ids for item in imported.observations)
    assert imported.candidate_id in dict(cc_candidate_choices(draft))
    raw = select_cc_raw_records(records, (spot_record_id(records[0]),))
    assert len(raw.source_paths) == 3
    assert draft.selected_regions[0].bounds_cm1 == (1983.0, 1999.0)


def test_support_details_distinguishes_imported_scope(tmp_path: Path) -> None:
    draft, records = _scope_fixture()
    app = make_app(tmp_path)
    app.state.workflow.draft = draft
    app._cc_raw_selection = select_cc_raw_records(records, (spot_record_id(records[0]),))
    messages: list[str] = []
    app.output = SimpleNamespace(append_output_now=messages.append)
    app.show_candidate_support()
    details = messages[-1]
    assert "Selected CC scope:" in details
    assert app._cc_raw_selection.spot_id in details
    assert "3/3 selected record paths occur in the discovery snapshot" in details
    assert "Discovery scope fingerprint (SHA-256):" in details
    assert "Local support: unavailable / pending spot review" in details
    assert "1983" in details and "1999" in details
    assert "manual" in details and draft.selected_regions[0].rationale in details
    assert draft.candidates is not None
    assert draft.candidates.candidates[0].candidate_id in details
    assert "3/6 spectra (50%)" in details
    assert all(record_id in details for record_id in draft.candidates.record_ids)
    assert app.state.workflow.draft is draft


@pytest.mark.parametrize("scenario", ("matching", "disjoint", "missing_digest", "no_selection", "no_candidates"))
def test_support_scope_never_promotes_unverified_local_support(
    tmp_path: Path,
    scenario: Literal["matching", "disjoint", "missing_digest", "no_selection", "no_candidates"],
) -> None:
    draft, records = _scope_fixture()
    app = make_app(tmp_path)
    assert draft.candidates is not None
    candidates = draft.candidates
    raw = select_cc_raw_records(records, (spot_record_id(records[0]),))
    match scenario:
        case "matching":
            candidates = discover_peak_candidates(list(records[:3]), draft.acquisition_profile)
            expected = (
                "3/3 selected record paths occur in the discovery snapshot",
                "Current content has not been rechecked",
            )
        case "disjoint":
            raw = replace(raw, source_paths=tuple(Path("/different") / p.name for p in raw.source_paths))
            expected = ("0/3 selected record paths occur in the discovery snapshot",)
        case "missing_digest":
            candidates = replace(candidates, record_digests=())
            expected = ("Content digests: 0/6 discovery records",)
        case "no_selection":
            raw = None
            expected = ("Selected CC scope: unavailable",)
        case "no_candidates":
            candidates = None
            expected = ("no discovery snapshot",)
        case unreachable:
            assert_never(unreachable)
    app.state.workflow.draft = replace(draft, candidates=candidates)
    app._cc_raw_selection = raw
    messages: list[str] = []
    app.output = SimpleNamespace(append_output_now=messages.append)
    app.show_candidate_support()
    details = messages[-1]
    assert "Local support: unavailable" in details
    assert "Local support: 0" not in details
    assert all(fragment in details for fragment in expected)
