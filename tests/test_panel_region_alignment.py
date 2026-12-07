from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_explorer_staged import _recommendation
from sers_core.config import build_analysis_plan_draft
from tests.test_panel_comparison_intake import (
    intake, _confirmed_reviews, _discover_all, _manual_region, _publish,
)


def aligned_reviews(intake, tmp_path):
    reviews = _confirmed_reviews(intake, tmp_path, ("20260804", "20260805"))
    _discover_all(intake, reviews)
    _manual_region(reviews[0], 2200.0, 2280.0)
    _manual_region(reviews[1], 2220.0, 2260.0)
    for review in reviews:
        workflow = review.state.workflow
        draft = workflow.draft
        selected, = draft.selected_regions
        ids = tuple(item.candidate_id for item in draft.candidates.candidates
                    if selected.bounds_cm1[0] <= item.center_cm1 <= selected.bounds_cm1[1])
        assert ids
        workflow.controller._publish(build_analysis_plan_draft(
            lifecycle="regions_selected", acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates, suggested_regions=draft.suggested_regions,
            selected_regions=(replace(selected, candidate_ids=ids),),
            preprocessing_provenance=draft.preprocessing_provenance,
        ))
        review.state.refresh(force=True)
    return reviews


def test_explicit_alignment_updates_actual_plan_and_is_idempotent(intake, tmp_path):
    wide, narrow = aligned_reviews(intake, tmp_path)
    before = wide.state.workflow.draft
    assert not intake.align_regions_button.disabled
    intake.align_regions_button.clicks += 1
    assert wide.state.workflow.draft is before
    assert narrow.state.workflow.draft.selected_regions[0].bounds_cm1 == (2200, 2280)
    assert intake.outcomes["align"][narrow.item.item_id][0] == "applied"
    assert intake.align_regions_button.disabled
    prior = narrow.state.workflow.draft
    assert intake._align_regions()
    assert narrow.state.workflow.draft is prior


@pytest.mark.parametrize("enabled", [True, False])
def test_batch_assessment_submits_alignment_option_and_uses_new_bounds(intake, tmp_path, enabled):
    reviews = aligned_reviews(intake, tmp_path)
    seen = {}
    for review in reviews:
        def assess(_paths, draft, key=review.item.item_id):
            seen[key] = draft.selected_regions[0].bounds_cm1
            return tuple(_recommendation(region.region_id) for region in draft.selected_regions)
        review.state.workflow.controller._assess_regions = assess
    intake.align_before_assessment.value = enabled
    intake.assess_all_button.clicks += 1
    for review in reviews:
        _publish(review.state)
        assert review.state.workflow.error is None
        assert review.state.workflow.draft.lifecycle in {"assessed", "awaiting_decisions"}
    assert seen[reviews[1].item.item_id] == ((2200, 2280) if enabled else (2220, 2260))
    assert intake.assessment_form.value["align_regions"] is enabled


def test_alignment_keeps_different_literal_molecules_separate(intake, tmp_path):
    wide, narrow = aligned_reviews(intake, tmp_path)
    key = narrow.item.item_id
    item = intake.items[key]
    intake.items[key] = replace(item, entry=replace(item.entry, molecule="different"))
    before = narrow.state.workflow.draft
    assert intake._align_regions()
    assert narrow.state.workflow.draft is before
    assert intake.outcomes["align"] == {}


def test_alignment_preflights_every_cohort_before_mutating_any(intake, tmp_path, monkeypatch):
    wide, narrow = aligned_reviews(intake, tmp_path)
    before = narrow.state.workflow.draft
    monkeypatch.setattr(wide, "settings_pending", lambda: True)
    assert not intake._align_regions()
    assert narrow.state.workflow.draft is before
    monkeypatch.setattr(wide, "settings_pending", lambda: False)
    monkeypatch.setattr(narrow.state.workflow, "preview_region_alignment",
                        lambda _changes: (_ for _ in ()).throw(ValueError("outside coverage")))
    assert not intake._align_regions()
    assert narrow.state.workflow.draft is before


def test_unsaved_result_requires_same_expansion_confirmation(intake, tmp_path):
    wide, narrow = aligned_reviews(intake, tmp_path)
    workflow = narrow.state.workflow
    before = workflow.draft
    workflow._state.result = SimpleNamespace(plan=object(), draft=None)
    assert not intake._align_regions()
    assert workflow.draft is before
    assert workflow.result is not None
    assert intake._align_regions()
    assert workflow.result is None
    assert workflow.draft.selected_regions[0].bounds_cm1 == (2200, 2280)
