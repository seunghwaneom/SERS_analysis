"""Live work counts, owner publication and numerical invariance of progress."""

from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core import multicohort as batch
from sers_core import multicohort_workflow as lifecycle
from sers_core.config import AnalysisConfig, acquisition_profile_sha256
from sers_core.discovery_background import prepare_discovery_background
from sers_core.candidate_discovery import discover_peak_candidates_from_background
from sers_core.io import load_spectral_data
from sers_core.multicohort_types import ItemStatus
from sers_panel.display import comparison_progress_lines, format_status_text
from test_candidate_discovery import _arpls_profile, _record, _SyntheticProvider
from test_multicohort import _automatic_entry, _config, _request
from test_multicohort_workflow import _run
from sers_core.types import BaselineChallengeSpec


@pytest.mark.parametrize("status, expected", [
    ("final_fit: 84/200", "Final fitting: 42% (84/200)"),
    ("assess: 999/1000", "Model assessment: 99% (999/1000)"),
    ("background: 4/4", "Background correction: 100% (4/4)"),
    ("load: 0/0", "Loading spectra: Preparing…"),
    ("future_stage: 1/4", "future_stage: 25% (1/4)"),
    ("final_fit: 3/2", "final_fit: 3/2"),
    ("final_fit: -1/2", "final_fit: -1/2"),
])
def test_percent_uses_bounded_completed_units(status, expected):
    assert format_status_text(status) == expected


def test_korean_percent_and_legacy_engine(korean_interface):
    assert format_status_text("final_fit: 84/200") == "최종 피팅: 42% (84/200)"


def test_comparison_without_progress_is_explained_without_inventing_a_percentage():
    legacy = comparison_progress_lines(SimpleNamespace(busy=True), None)
    preparing = comparison_progress_lines(lifecycle.MultiCohortSnapshot(busy=True), None)
    assert len(legacy) == len(preparing) == 1
    assert legacy != preparing
    assert all("%" not in line for line in legacy + preparing)
    assert comparison_progress_lines(SimpleNamespace(busy=False), None) == []
    assert comparison_progress_lines(
        SimpleNamespace(busy=True, cancel_requested=True), None,
    ) == ["Cancelling…"]


def test_comparison_shows_parallel_items_and_current_global_phase():
    request = _request(_automatic_entry())
    item_id = request.cohorts[0].cohort_id
    rows = (batch.ComparisonProgress(item_id, "final_fit", 2, 4),)
    snapshot = lifecycle.MultiCohortSnapshot(busy=True, progress=rows)
    assert "Final fitting: 50% (2/4)" in comparison_progress_lines(snapshot, request)[0]
    saved = replace(snapshot, progress=rows + (batch.ComparisonProgress("", "comparison_save", 1, 2),))
    assert comparison_progress_lines(saved, request) == ["Saving comparison: 50% (1/2)"]
    assert comparison_progress_lines(replace(saved, busy=False), request) == []
    assert comparison_progress_lines(replace(saved, cancel_requested=True), request) == ["Cancelling…"]


@pytest.mark.parametrize("finish", ["complete", "error", "cancel"])
def test_live_progress_only_publishes_on_poll_and_clears(tmp_path, monkeypatch, finish):
    entered, release = Event(), Event()
    request = _request(_automatic_entry())
    item_id = request.cohorts[0].cohort_id
    update = batch.ComparisonProgress(item_id, "final_fit", 1, 4)

    def runner(*args, progress_callback, **kwargs):
        progress_callback(update)
        entered.set()
        assert release.wait(10)
        progress_callback(replace(update, completed=2))
        if finish == "error":
            raise ValueError("progress-test-error")
        status = ItemStatus(item_id, "cohort", "cancelled" if finish == "cancel" else "resolved",
                            ("cancelled",) if finish == "cancel" else ())
        return _run(request, status)

    monkeypatch.setattr(lifecycle, "run_comparison", runner)
    workflow = lifecycle.MultiCohortWorkflow()
    try:
        workflow.start(request, tmp_path / "run")
        assert entered.wait(10)
        assert workflow.snapshot.progress == ()
        assert workflow.poll()
        assert workflow.snapshot.progress == (update,)
        assert workflow.busy
        if finish == "cancel":
            workflow.cancel()
            assert workflow.snapshot.progress == ()
            assert workflow.snapshot.cancel_requested
        release.set()
        assert workflow.completion.wait(10)
        workflow.poll()
        assert not workflow.busy
        assert workflow.snapshot.progress == ()
        assert bool(workflow.snapshot.error) == (finish == "error")
    finally:
        release.set()
        workflow.close()


def test_stale_progress_does_not_reappear_in_new_generation(tmp_path, monkeypatch):
    callbacks = []
    entered, release = Event(), Event()
    request = _request(_automatic_entry())
    item_id = request.cohorts[0].cohort_id

    def runner(*args, progress_callback, **kwargs):
        callbacks.append(progress_callback)
        entered.set()
        assert release.wait(10)
        return _run(request, ItemStatus(item_id, "cohort", "resolved"))

    monkeypatch.setattr(lifecycle, "run_comparison", runner)
    workflow = lifecycle.MultiCohortWorkflow()
    try:
        workflow.start(request, tmp_path / "old")
        old_completion = workflow.completion
        assert entered.wait(10)
        old_callback = callbacks[0]
        entered.clear()
        workflow.start(request, tmp_path / "new")
        assert entered.wait(10)
        old_callback(batch.ComparisonProgress(item_id, "final_fit", 3, 4))
        assert not workflow.poll()
        assert workflow.snapshot.progress == ()
        assert not workflow.snapshot.cancel_requested
        release.set()
        assert old_completion.wait(10) and workflow.completion.wait(10)
        workflow.poll()
        assert not workflow.busy
    finally:
        release.set()
        workflow.close()


@pytest.mark.parametrize("workers", [1, 2])
def test_intake_counts_processed_files_including_exclusions(tmp_path, workers):
    x = np.linspace(2200, 2280, 101)
    np.savetxt(tmp_path / "sample_0V.asc", np.c_[x, 10 + np.exp(-((x - 2240) / 3) ** 2)])
    (tmp_path / "broken.asc").write_text("not a spectrum", encoding="utf-8")
    expected = load_spectral_data(str(tmp_path), max_workers=workers)
    updates = []
    actual = load_spectral_data(str(tmp_path), max_workers=workers,
                                progress_callback=lambda *args: updates.append(args))
    assert updates == [("load", 0, 2), ("load", 1, 2), ("load", 2, 2)]
    assert actual.discovered == expected.discovered
    assert [(r.filepath, r.reason) for r in actual.skipped] == [(r.filepath, r.reason) for r in expected.skipped]
    for left, right in zip(actual.records, expected.records, strict=True):
        np.testing.assert_array_equal(left.intensities, right.intensities)
        assert left.admission_binding == right.admission_binding


def test_background_and_challenger_counts_preserve_numerical_evidence():
    x = np.linspace(2200, 2280, 401)
    records = [_record(str(i), x, 5 + np.exp(-((x - 2240 - i / 10) / 2) ** 2)) for i in range(3)]
    profile = _arpls_profile(challengers=BaselineChallengeSpec(
        enabled=True, methods=("iarpls",), center_drift_cm1=1.0,
        width_relative_drift=0.25, count_mismatch_is_sensitive=True,
    ))
    config = AnalysisConfig(".", profile, acquisition_profile_sha256(profile), "built_in", profile.profile_id,
                            spectrum_normalization="none", verbose=False)
    expected = prepare_discovery_background(records, config, provider=_SyntheticProvider())
    updates = []
    actual = prepare_discovery_background(records, config, provider=_SyntheticProvider(),
                                         progress_callback=lambda *args: updates.append(args))
    assert [u for u in updates if u[0] == "background"] == [("background", i, 3) for i in range(4)]
    assert actual.record_digests == expected.record_digests
    for left, right in zip(actual.traces, expected.traces, strict=True):
        np.testing.assert_array_equal(left.corrected_context, right.corrected_context)
    updates.clear()
    candidates = discover_peak_candidates_from_background(actual, profile,
                                                          progress_callback=lambda *args: updates.append(args))
    assert candidates == discover_peak_candidates_from_background(expected, profile)
    assert [u for u in updates if u[0] == "discover"] == [("discover", i, 3) for i in range(4)]
    assert [u for u in updates if u[0] == "discover_challengers"] == [("discover_challengers", i, 3) for i in range(4)]


def _gated_process_item(entry, request, config, cancelled, progress_queue):
    """A real spawned process cannot finish until its live progress is received."""
    from unittest.mock import patch

    def run(*args):
        args[-1]("final_fit", 1, 4)
        assert cancelled.wait(15), "Progress was not relayed while the worker was running"
        return batch.ItemOutcome(ItemStatus(entry.cohort_id, "cohort", "cancelled", ("cancelled",)))

    with patch.object(batch, "run_item", run):
        return batch._process_item(entry, request, config, cancelled, progress_queue)


def test_spawned_workers_relay_progress_before_completion(tmp_path, monkeypatch):
    token = batch.CancellationToken()
    updates = []
    entries = (_automatic_entry(cohort_id="first", member_paths=("first/sample_0V.asc",)),
               _automatic_entry(cohort_id="second", member_paths=("second/sample_0V.asc",)))

    def receive(update):
        updates.append(update)
        if update.stage == "final_fit":
            token.set()

    monkeypatch.setattr(batch, "_process_item", _gated_process_item)
    result = batch.run_comparison(_request(*entries, workers=2), tmp_path / "parallel", config=_config(),
                                  cancel=token, progress_callback=receive)
    assert {u.item_id for u in updates if u.stage == "final_fit"} == {"first", "second"}
    assert all(s.state == "cancelled" for s in result.stored.statuses)
    assert updates[-1] == batch.ComparisonProgress("", "comparison_validate", 1, 1)
