"""Exploratory results use the established worker/publication boundary."""
import json
from threading import Event

import numpy as np
import pytest

from sers_core.adaptive_peak_search import AdaptivePeakSearchConfig, AdaptivePeakSearchResult
from sers_core.session_workflow import SessionWorkflow
from tests.test_session_workflow import _selection_workflow


@pytest.mark.parametrize("outcome", ["success", "cancel", "failure", "reset", "close", "stale_source"])
def test_search_publishes_only_current_worker_snapshot(tmp_path, monkeypatch, outcome):
    workflow = _selection_workflow(tmp_path)
    workflow.select_candidates(("candidate-a",))
    draft = workflow.draft
    region_id = draft.selected_regions[0].region_id
    entered, release = Event(), Event()
    stale = False
    settings = AdaptivePeakSearchConfig()
    payload = {"region_id": region_id, "models": [{"family": "pseudo_voigt"}]}

    def verify(_state):
        if stale:
            raise ValueError("Source changed before publication")

    def run(records, config, selected_draft, selected_id, submitted, **options):
        assert selected_draft is draft
        assert selected_id == region_id and submitted is settings
        assert callable(options["cancel_check"])
        assert callable(options["progress_callback"])
        entered.set()
        assert release.wait(10)
        if outcome == "failure":
            raise ValueError("Numerical search failed")
        return AdaptivePeakSearchResult(json.dumps(payload))

    monkeypatch.setattr(workflow, "_verify_adaptive_peak_sources", verify)
    monkeypatch.setattr("sers_core.adaptive_peak_workflow.search_staged_region", run)
    try:
        workflow.start(lambda: workflow.run_adaptive_peak_search(region_id, settings), "Search")
        assert entered.wait(10)
        assert workflow.adaptive_peak_search_results == {}
        if outcome == "cancel":
            workflow.cancel()
        elif outcome == "reset":
            workflow.reset()
        elif outcome == "close":
            workflow.close()
        release.set()
        workflow._worker.join(10)
        assert not workflow._worker.is_alive()
        assert workflow.adaptive_peak_search_results == {}
        stale = outcome == "stale_source"
        workflow.poll()
        if outcome == "success":
            assert workflow.adaptive_peak_search_results == {region_id: payload}
            detached = workflow.adaptive_peak_search_results
            detached[region_id]["models"].clear()
            assert workflow.adaptive_peak_search_results[region_id]["models"]
            assert workflow.draft is draft and workflow.result is None
            workflow.select_candidates(("candidate-b",))
            assert workflow.adaptive_peak_search_results == {}
        else:
            assert workflow.adaptive_peak_search_results == {}
            assert bool(workflow.error) == (outcome in {"failure", "stale_source"})
    finally:
        release.set()
        workflow.close()


def test_peak_search_requires_worker_submission(tmp_path):
    workflow = _selection_workflow(tmp_path)
    workflow.select_candidates(("candidate-a",))
    try:
        with pytest.raises(ValueError, match="SessionWorkflow.start"):
            workflow.run_adaptive_peak_search(workflow.draft.selected_regions[0].region_id,
                                              AdaptivePeakSearchConfig())
    finally:
        workflow.close()


def test_native_discovery_to_exploratory_search_and_source_binding(tmp_path):
    x = np.linspace(2160, 2320, 321)
    rng = np.random.default_rng(417)
    y = 20 + 90 * np.exp(-0.5 * ((x - 2240) / 6)**2) + rng.normal(0, 0.12, x.size)
    source = tmp_path / "sample_0V.asc"
    np.savetxt(source, np.column_stack((x, y)))
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(source), 2200, 2280, "endpoint")
        workflow.discover()
        workflow.select_all_candidates()
        region_id = workflow.draft.selected_regions[0].region_id
        workflow.start(lambda: workflow.run_adaptive_peak_search(
            region_id, AdaptivePeakSearchConfig(max_components=1, fit_attempts=1, max_nfev=150),
        ), "Search")
        workflow._worker.join(20)
        assert not workflow._worker.is_alive()
        workflow.poll()
        assert workflow.error is None
        payload = workflow.adaptive_peak_search_results[region_id]
        assert payload["best_choice_id"] is not None
        assert payload["detected_candidate_ids"] == list(workflow.draft.selected_regions[0].candidate_ids)
        assert payload["workflow_input"]["plan_sha256"] == workflow.draft.content_sha256
        assert payload["workflow_input"]["baseline_provenance"]["method"] == "endpoint"
        assert payload["workflow_input"]["admitted_records"][0]["raw_bytes_sha256"]
        AdaptivePeakSearchResult.from_dict(payload)
        assert workflow.result is None and workflow.draft.partial_decisions == ()
        source.write_text(source.read_text() + "\n")
        with pytest.raises(ValueError, match="Raw source changed"):
            workflow._verify_adaptive_peak_sources(workflow._state)
    finally:
        workflow.close()
