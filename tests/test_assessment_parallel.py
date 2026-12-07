"""Actual spawned-worker bounds, cancellation and independent failures."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import fields
import multiprocessing
import os
from threading import Event

import pytest

from sers_core import assessment_parallel as parallel
from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.types import AnalysisResult


def _probe(records, config, plan, options, cancellation, progress):
    def check():
        if cancellation.is_set():
            raise CancelledError("Probe cancelled.")
    check()
    if options.get("fail"):
        raise ValueError("One cohort failed.")
    controls = options["controls"]
    with controls["lock"]:
        counts = controls["counts"]
        counts["active"] += 1
        counts["peak"] = max(counts["peak"], counts["active"])
    try:
        controls["entered"].put(os.getpid())
        progress.put(("assessment", 1, 2))
        assert controls["release"].wait(30), "Probe release missing"
        check()
        result = AnalysisResult(
            records=(), raw_records=(), region_results=(), plan=None,
            draft=build_analysis_plan_draft(
                lifecycle="needs_discovery", acquisition_profile=built_in_acquisition_profile(),
            ), diagnostics={"pid": os.getpid()},
        )
        payload = {field.name: getattr(result, field.name) for field in fields(result)}
        payload["diagnostics"] = dict(result.diagnostics)
        return payload
    finally:
        with controls["lock"]:
            controls["counts"]["active"] -= 1


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setattr(parallel, "_assess_in_process", _probe)
    with multiprocessing.get_context("spawn").Manager() as manager:
        controls = {"lock": manager.RLock(), "counts": manager.dict(active=0, peak=0),
                    "entered": manager.Queue(), "release": manager.Event()}
        try:
            yield controls
        finally:
            controls["release"].set()


def test_process_limit_progress_and_result_contract(probe):
    pool = parallel.AssessmentPool(2)
    updates = []
    try:
        with ThreadPoolExecutor(max_workers=3) as callers:
            jobs = [callers.submit(pool, (), None, controls=probe,
                                   progress_callback=lambda *args: updates.append(args))
                    for _ in range(3)]
            first = probe["entered"].get(timeout=30)
            second = probe["entered"].get(timeout=30)
            assert first != second and os.getpid() not in (first, second)
            probe["release"].set()
            results = [job.result(timeout=30) for job in jobs]
        assert probe["counts"]["peak"] == 2
        assert len(updates) == 3
        assert all(update == ("assessment", 1, 2) for update in updates)
        assert {result.diagnostics["pid"] for result in results} == {first, second}
        with pytest.raises(TypeError):
            results[0].diagnostics["pid"] = 0
    finally:
        probe["release"].set()
        pool.close(wait=True)


def test_queued_and_running_cancellation_do_not_stop_other_cohorts(probe, monkeypatch):
    pool = parallel.AssessmentPool(1)
    cancel_running, cancel_queued, submitted = Event(), Event(), Event()
    def check(event):
        if event.is_set():
            raise CancelledError("User cancelled.")
    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            running = callers.submit(pool, (), None, controls=probe,
                                     cancel_check=lambda: check(cancel_running))
            probe["entered"].get(timeout=30)
            submit = pool._executor.submit
            def tracked_submit(*args):
                future = submit(*args)
                submitted.set()
                return future
            monkeypatch.setattr(pool._executor, "submit", tracked_submit)
            queued = callers.submit(pool, (), None, controls=probe,
                                    cancel_check=lambda: check(cancel_queued))
            assert submitted.wait(10)
            cancel_queued.set()
            with pytest.raises(CancelledError):
                queued.result(timeout=10)
            assert not running.done()
            cancel_running.set()
            with pytest.raises(CancelledError):
                running.result(timeout=10)
            probe["release"].set()
            result = pool((), None, controls=probe)
            assert result.draft.lifecycle == "needs_discovery"
        assert probe["counts"]["peak"] == 1
    finally:
        probe["release"].set()
        pool.close(wait=True)


def test_failure_isolated_and_closed_pool_rejects_new_work(probe):
    pool = parallel.AssessmentPool(2)
    try:
        with pytest.raises(ValueError, match="One cohort failed"):
            pool((), None, controls=probe, fail=True)
        probe["release"].set()
        assert pool((), None, controls=probe).draft is not None
    finally:
        pool.close(wait=True)
    pool.close(wait=True)
    with pytest.raises(CancelledError, match="closed"):
        pool((), None, controls=probe)


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_limits_are_rejected(workers):
    with pytest.raises(ValueError, match="positive integer"):
        parallel.AssessmentPool(workers)
