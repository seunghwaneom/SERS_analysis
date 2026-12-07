"""Unchanged review polling stays cheap without bypassing current-state gates."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sers_core.config import build_analysis_plan_draft
from sers_panel.sections import comparison_intake as module
from test_multicohort_summary import comparison_fixture


def _review():
    result, entry = comparison_fixture()
    plan = result.plan
    draft = build_analysis_plan_draft(
        schema_version=plan.schema_version, lifecycle="assessed",
        acquisition_profile=plan.acquisition_profile, candidates=plan.candidates,
        selected_regions=plan.selected_regions, recommendations=plan.recommendations,
        partial_decisions=plan.final_decisions,
        preprocessing_provenance=plan.preprocessing_provenance,
    )
    review = module.CohortReview.__new__(module.CohortReview)
    review.item = module.IntakeItem(entry, "test-folder")
    review._resolved_plan_cache = None
    review.state = SimpleNamespace(busy=False, notice="", workflow=SimpleNamespace(
        error=None, draft=draft, records=result.source_records,
    ))
    review.settings_pending = lambda: False
    return review


def _intake(review):
    intake = module.ComparisonIntake.__new__(module.ComparisonIntake)
    key = review.item.item_id
    intake.confirmed = (key,)
    intake.items = {key: review.item}
    intake.reviews = {key: review}
    intake._plan_digest_cache = {}
    return intake


def test_unchanged_draft_resolves_once_and_replacement_is_validated(monkeypatch):
    review = _review()
    calls = []
    original = module.resolve_analysis_plan

    def resolve(draft):
        calls.append(draft)
        return original(draft)

    monkeypatch.setattr(module, "resolve_analysis_plan", resolve)
    first = review.resolved_plan()
    assert review.resolved_plan() is first
    assert len(calls) == 1

    # Even the same declared hash on a different object cannot skip validation.
    review.state.workflow.draft = replace(review.state.workflow.draft)
    replacement = review.resolved_plan()
    assert replacement is not first
    assert replacement == first
    assert len(calls) == 2
    review.state.workflow.draft = replace(review.state.workflow.draft, content_sha256="0" * 64)
    with pytest.raises(ValueError):
        review.resolved_plan()
    assert len(calls) == 3
    with pytest.raises(ValueError):
        review.resolved_plan()
    assert len(calls) == 3


def test_undecided_draft_refusal_is_cached_until_decisions_change(monkeypatch):
    review = _review()
    decided = review.state.workflow.draft
    review.state.workflow.draft = build_analysis_plan_draft(
        schema_version=decided.schema_version, lifecycle="assessed",
        acquisition_profile=decided.acquisition_profile, candidates=decided.candidates,
        selected_regions=decided.selected_regions, recommendations=decided.recommendations,
        partial_decisions=(), preprocessing_provenance=decided.preprocessing_provenance,
    )
    calls = []
    original = module.resolve_analysis_plan

    def resolve(draft):
        calls.append(draft)
        return original(draft)

    monkeypatch.setattr(module, "resolve_analysis_plan", resolve)
    for _ in range(2):
        with pytest.raises(ValueError, match="exactly one final decision"):
            review.resolved_plan()
    assert len(calls) == 1
    review.state.workflow.draft = decided
    assert review.resolved_plan().final_decisions == decided.partial_decisions
    assert len(calls) == 2


@pytest.mark.parametrize("gate", ["busy", "notice", "error", "membership", "settings", "no_draft"])
def test_cached_resolution_never_bypasses_current_review_gates(gate):
    review = _review()
    review.resolved_plan()
    if gate == "busy":
        review.state.busy = True
    elif gate == "notice":
        review.state.notice = "New refusal"
    elif gate == "error":
        review.state.workflow.error = "New worker error"
    elif gate == "membership":
        review.state.workflow.records = ()
    elif gate == "settings":
        review.settings_pending = lambda: True
    else:
        review.state.workflow.draft = None
    with pytest.raises(ValueError):
        review.resolved_plan()


def test_digest_reuses_only_current_eligible_plan_and_evicts_removed_cohorts(monkeypatch):
    review = _review()
    intake = _intake(review)
    original = module.analysis_plan_to_dict
    serialized = []

    def serialize(plan):
        serialized.append(plan)
        return original(plan)

    monkeypatch.setattr(module, "analysis_plan_to_dict", serialize)
    first = intake.plan_digests()
    assert intake.plan_digests() == first
    assert len(serialized) == 1
    review.state.workflow.draft = replace(review.state.workflow.draft)
    assert intake.plan_digests() == first
    assert len(serialized) == 2

    review.settings_pending = lambda: True
    assert intake.plan_digests() == {review.item.item_id: None}
    assert intake._plan_digest_cache == {}
    review.settings_pending = lambda: False
    assert intake.plan_digests() == first
    assert len(serialized) == 3
    intake.confirmed = ()
    assert intake.plan_digests() == {}
    assert intake._plan_digest_cache == {}


def test_resolution_cache_is_private_to_each_review(monkeypatch):
    left, right = _review(), _review()
    right.state.workflow.draft = left.state.workflow.draft
    calls = []
    original = module.resolve_analysis_plan

    def resolve(draft):
        calls.append(draft)
        return original(draft)

    monkeypatch.setattr(module, "resolve_analysis_plan", resolve)
    left_plan, right_plan = left.resolved_plan(), right.resolved_plan()
    assert left_plan == right_plan
    assert left_plan is not right_plan
    assert len(calls) == 2
