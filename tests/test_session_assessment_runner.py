"""Injected assessment computation keeps the existing snapshot/poll boundary."""
from threading import Event

import pytest

from sers_core.config import build_analysis_plan_draft
from sers_core.types import AnalysisResult
from tests.test_explorer_staged import _recommendation
from tests.test_session_workflow import _selection_workflow


@pytest.mark.parametrize("outcome", ["success", "cancel", "failure", "reset", "close"])
def test_assessment_runner_preserves_publication_and_cancellation(tmp_path, outcome):
    workflow = _selection_workflow(tmp_path)
    workflow.select_candidates(("candidate-a",))
    before = workflow.draft
    entered, release = Event(), Event()
    submitted = []

    def runner(records, config, draft, **options):
        submitted.append((config, draft, options))
        entered.set()
        assert release.wait(10)
        if outcome == "failure":
            raise ValueError("Assessment worker failed.")
        assessed = build_analysis_plan_draft(
            lifecycle="assessed", acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates, selected_regions=draft.selected_regions,
            recommendations=tuple(_recommendation(r.region_id) for r in draft.selected_regions),
            preprocessing_provenance=draft.preprocessing_provenance,
        )
        return AnalysisResult(records=(), raw_records=(), region_results=(),
                              draft=assessed, plan=None, diagnostics={})

    def assess():
        try:
            workflow.assess(runner=runner)
        finally:
            assert workflow._local.assessment_runner is None

    try:
        workflow.start(assess, "Assessment")
        assert entered.wait(10)
        assert workflow.draft is before
        if outcome == "cancel":
            workflow.cancel()
        elif outcome == "reset":
            workflow.reset()
        elif outcome == "close":
            workflow.close()
        release.set()
        workflow._worker.join(10)
        assert not workflow._worker.is_alive()
        assert workflow.draft is (None if outcome in {"reset", "close"} else before)
        workflow.poll()
        config, draft, options = submitted[0]
        assert draft is before
        assert config.assessment_fit_attempts == 2
        assert options["assessment_only"] is True
        assert callable(options["cancel_check"])
        assert callable(options["progress_callback"])
        if outcome == "success":
            assert workflow.draft.lifecycle == "assessed"
            assert workflow.result is not None
        elif outcome in {"cancel", "failure"}:
            assert workflow.draft is before
            assert workflow.result is None
            assert bool(workflow.error) == (outcome == "failure")
        else:
            assert workflow.draft is None
    finally:
        release.set()
        workflow.close()
