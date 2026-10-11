"""The read-only region preview predicts exactly what a selection would do."""

from __future__ import annotations

import pytest

from sers_core.config import RegionProposal, RegionSelectionConflict
from sers_core.session_workflow import SessionWorkflow
from tests.test_explorer_staged import _candidate_set

IDS = ("candidate-a", "candidate-b", "candidate-c")


@pytest.fixture
def workflow(tmp_path):
    flow = SessionWorkflow()
    flow.configure(str(tmp_path), 2200, 2280)
    flow.controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    flow.controller.preview((str(tmp_path),))
    yield flow
    flow.close()


def test_an_accepted_preview_matches_the_published_selection(workflow):
    proposal = RegionProposal("candidates", IDS, merge=True)
    before = workflow.draft

    preview = workflow.preview_region_proposal(proposal)

    assert workflow.draft is before
    assert preview.allowed
    assert preview.retained == ()
    assert len(preview.proposed) == 1
    assert preview.proposed[0].bounds_cm1 == (2200.0, 2260.0)
    workflow.add_candidate_regions(IDS, merge=True)
    assert workflow.draft.selected_regions == preview.proposed


def test_a_predicted_overlap_is_the_conflict_the_selection_raises(workflow):
    proposal = RegionProposal("candidates", IDS)

    preview = workflow.preview_region_proposal(proposal)

    assert not preview.allowed
    assert preview.conflict.reason_code == "overlap"
    assert preview.conflict.overlap_scope == "proposed"
    with pytest.raises(RegionSelectionConflict) as raised:
        workflow.add_candidate_regions(IDS)
    assert raised.value.overlap_scope == preview.conflict.overlap_scope


def test_replacing_ignores_regions_an_addition_would_keep(workflow):
    workflow.select_manual_region(2235.0, 2245.0)
    retained = workflow.draft.selected_regions
    proposal = RegionProposal("candidates", ("candidate-b",))

    added = workflow.preview_region_proposal(proposal)
    replaced = workflow.preview_region_proposal(proposal, replace_existing=True)

    assert added.retained == retained
    assert added.conflict.overlap_scope == "retained"
    assert replaced.retained == ()
    assert replaced.allowed
    workflow.select_candidates(("candidate-b",))

    def identity(region):
        return (region.region_id, region.bounds_cm1, region.candidate_ids,
                region.selection_origin)

    # The replacement path writes its own rationale text; the region is the same.
    assert [identity(region) for region in workflow.draft.selected_regions] == [
        identity(region) for region in replaced.proposed
    ]


def test_a_wide_region_preview_matches_the_published_region(workflow):
    proposal = RegionProposal("padded", ("candidate-b",), padding_cm1=5.0)

    preview = workflow.preview_region_proposal(proposal)

    assert preview.allowed
    workflow.select_padded_candidates(("candidate-b",), 5.0)
    assert workflow.draft.selected_regions == preview.proposed


def test_manual_bounds_outside_the_domain_are_refused_in_advance(workflow):
    preview = workflow.preview_region_proposal(
        RegionProposal("manual", bounds_cm1=(2100.0, 2150.0))
    )

    assert not preview.allowed
    assert preview.conflict is None
    assert "inside the discovered candidate domain" in preview.error
    with pytest.raises(ValueError, match="inside the discovered candidate domain"):
        workflow.select_manual_region(2100.0, 2150.0)


def test_no_preview_while_busy_or_before_candidates(tmp_path):
    flow = SessionWorkflow()
    try:
        assert flow.preview_region_proposal(RegionProposal("candidates", IDS)) is None
        flow.configure(str(tmp_path), 2200, 2280)
        flow.controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
        flow.controller.preview((str(tmp_path),))
        flow.busy = True
        assert flow.preview_region_proposal(RegionProposal("candidates", IDS)) is None
    finally:
        flow.busy = False
        flow.close()
