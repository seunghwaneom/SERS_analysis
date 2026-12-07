from dataclasses import replace
import json

import pytest

from sers_core.config import RegionSelectionConflict
from sers_core.region_alignment import (
    RegionExpansion, RegionSpan, expanded_region_draft, plan_region_alignment,
)
from sers_core.types import SelectedRegion, canonical_json_bytes
from tests.test_explorer_staged import _recommendation
from tests.test_session_workflow import _selection_workflow


def region(key, low, high):
    return SelectedRegion(key, (low, high), (), "manual", "Test interval.")


def test_alignment_uses_union_and_intervals_not_local_region_ids():
    changes = plan_region_alignment({
        "Ag": (region("region-1", 1532.0, 1644.0), region("region-2", 2200.0, 2280.0)),
        "Au": (region("region-2", 1545.0, 1620.0), region("region-1", 2210.0, 2285.0)),
    })
    assert [(item.source.cohort_id, item.source.region_id, item.bounds_cm1) for item in changes] == [
        ("Au", "region-2", (1532.0, 1644.0)),
        ("Ag", "region-2", (2200.0, 2285.0)),
        ("Au", "region-1", (2200.0, 2285.0)),
    ]
    assert {item.cohort_id for item in changes[0].matched_regions} == {"Ag", "Au"}


def test_disjoint_endpoint_contact_and_identical_intervals_need_no_changes():
    assert plan_region_alignment({
        "Ag": (region("r1", 1500, 1600), region("r2", 2200, 2280)),
        "Au": (region("r1", 1600, 1650), region("r2", 2200, 2280)),
    }) == ()


@pytest.mark.parametrize("cohorts", [
    {"Ag": (region("r1", 1500, 1560), region("r2", 1580, 1640)),
     "Au": (region("r1", 1520, 1620),)},
    {"Ag": (region("r1", 1500, 1560),), "Au": (region("r1", 1550, 1610),),
     "Cu": (region("r1", 1600, 1650),)},
])
def test_ambiguous_neighbors_and_transitive_only_matches_are_refused(cohorts):
    with pytest.raises(ValueError, match="Ambiguous"):
        plan_region_alignment(cohorts)


def test_expansion_retires_assessment_and_keeps_native_evidence(tmp_path):
    workflow = _selection_workflow(tmp_path, narrow=True)
    try:
        workflow.select_candidates(("candidate-a",))
        workflow.controller._assess_regions = lambda _paths, draft: tuple(
            _recommendation(item.region_id) for item in draft.selected_regions
        )
        workflow.assess()
        workflow.accept_recommendations()
        prior = workflow.draft
        workflow._state.result = object()
        workflow._state.publication_package = object()
        changes = plan_region_alignment({
            "Ag": (region("other-id", 2210.0, 2235.0),),
            "Au": prior.selected_regions,
        })
        assert len(changes) == 1
        preview = workflow.preview_region_alignment(changes)
        assert workflow.draft is prior
        assert workflow.result is not None
        aligned = workflow.align_regions(changes, expected_plan_sha256=prior.content_sha256)
        assert aligned == preview
        assert aligned.lifecycle == "regions_selected"
        assert aligned.recommendations == aligned.partial_decisions == ()
        assert workflow.result is workflow.controller.result is workflow.controller.resolved_plan is None
        assert workflow.publication_package is None
        selected, = aligned.selected_regions
        assert selected.region_id == prior.selected_regions[0].region_id
        assert selected.bounds_cm1 == (2210.0, 2235.0)
        assert selected.candidate_ids == ("candidate-a", "candidate-b")
        assert aligned.candidates is prior.candidates
        provenance = json.loads(canonical_json_bytes(aligned.preprocessing_provenance))
        history = provenance["region_alignment_history"]
        assert history[-1]["prior_plan_sha256"] == prior.content_sha256
        assert {key: value for key, value in provenance.items() if key != "region_alignment_history"} == (
            json.loads(canonical_json_bytes(prior.preprocessing_provenance))
        )
        assert aligned.content_sha256 != prior.content_sha256
        assert plan_region_alignment({"Ag": (region("other-id", 2210, 2235),),
                                      "Au": aligned.selected_regions}) == ()
        assert workflow.align_regions((), expected_plan_sha256=aligned.content_sha256) is aligned
        with pytest.raises(ValueError, match="stale"):
            workflow.align_regions(changes, expected_plan_sha256=prior.content_sha256)
        assert workflow.draft is aligned
        later = plan_region_alignment({"Ag": (region("other-id", 2205, 2235),),
                                       "Au": aligned.selected_regions})
        second = workflow.align_regions(later, expected_plan_sha256=aligned.content_sha256)
        second_history = json.loads(canonical_json_bytes(second.preprocessing_provenance))["region_alignment_history"]
        assert second_history[0] == history[0]
        assert len(second_history) == 2
    finally:
        workflow.close()


@pytest.mark.parametrize("bounds", [(2190, 2230), (2210, 2290), (2218, 2222), (float('nan'), 2230)])
def test_invalid_expansions_preserve_the_plan(tmp_path, bounds):
    workflow = _selection_workflow(tmp_path, narrow=True)
    try:
        workflow.select_candidates(("candidate-a",))
        prior = workflow.draft
        span = RegionSpan("Au", "region-1", prior.selected_regions[0].bounds_cm1)
        with pytest.raises(ValueError):
            workflow.align_regions((RegionExpansion(span, bounds, (span,)),),
                                   expected_plan_sha256=prior.content_sha256)
        assert workflow.draft is prior
    finally:
        workflow.close()


def test_native_coverage_and_neighbor_collision_are_checked_before_publish(tmp_path):
    workflow = _selection_workflow(tmp_path, narrow=True)
    try:
        workflow.select_candidates(("candidate-a", "candidate-c"))
        prior = workflow.draft
        span = RegionSpan("Au", "region-1", prior.selected_regions[0].bounds_cm1)
        change = RegionExpansion(span, (2210, 2235), (span,))
        with pytest.raises(ValueError, match="coverage"):
            expanded_region_draft(prior, (change,), native_domain=(2215, 2250))
        with pytest.raises(RegionSelectionConflict):
            workflow.align_regions((replace(change, bounds_cm1=(2210, 2245)),),
                                   expected_plan_sha256=prior.content_sha256)
        assert workflow.draft is prior
    finally:
        workflow.close()
