"""Bounded process workers for independent cohort model assessments.

The caller still owns its workflow snapshot and publishes it through ``poll``.
Only native records, submitted options and the assessment result cross processes.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, ProcessPoolExecutor
from dataclasses import fields
import multiprocessing
from queue import Empty
from threading import Event, RLock, Thread
from typing import Any, Callable

from .types import AnalysisResult


def _assess_in_process(records, config, plan, options, cancellation, progress):
    from .pipeline import run_analysis_on_records

    def check_cancel():
        if cancellation.is_set():
            raise CancelledError("Operation cancelled.")

    def report(stage, current, total):
        check_cancel()
        progress.put((stage, current, total))

    check_cancel()
    result = run_analysis_on_records(
        records, config, plan, assessment_only=True,
        cancel_check=check_cancel, progress_callback=report, **options,
    )
    check_cancel()
    # AnalysisResult protects diagnostics with a non-picklable mappingproxy.
    # Reconstruct the contract in the parent instead of changing its immutability.
    payload = {field.name: getattr(result, field.name) for field in fields(result)}
    payload["diagnostics"] = dict(result.diagnostics)
    return payload


class AssessmentPool:
    """Reusable process limit shared by the cohort workflow threads of one UI.

    Resources start lazily on a workflow thread. Closing signals every job and
    reaps processes off the UI thread, after callers finish consuming progress.
    """

    def __init__(self, workers: int):
        if type(workers) is not int or workers < 1:
            raise ValueError("Assessment workers must be a positive integer.")
        self.workers = workers
        self._lock = RLock()
        self._manager = None
        self._executor = None
        self._jobs: dict[Any, Any] = {}
        self._closed = False
        self._idle = Event()
        self._idle.set()
        self._shutdown_thread = None

    def __call__(
        self, records, config, plan=None, *, assessment_only=True,
        cancel_check: Callable[[], None] | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
        **options,
    ) -> AnalysisResult:
        if assessment_only is not True:
            raise ValueError("AssessmentPool only runs model assessment.")

        def check_cancel():
            if cancel_check is not None:
                cancel_check()
            if self._closed:
                raise CancelledError("Assessment pool closed.")

        check_cancel()
        with self._lock:
            check_cancel()
            if self._executor is None:
                context = multiprocessing.get_context("spawn")
                manager = context.Manager()
                try:
                    executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=context)
                except BaseException:
                    manager.shutdown()
                    raise
                self._manager, self._executor = manager, executor
            cancellation = self._manager.Event()
            progress = self._manager.Queue()
            future = self._executor.submit(
                _assess_in_process, records, config, plan, options, cancellation, progress,
            )
            self._jobs[future] = cancellation
            self._idle.clear()

        try:
            while True:
                check_cancel()
                try:
                    update = progress.get(timeout=0.1)
                except Empty:
                    if future.done():
                        break
                else:
                    if progress_callback is not None:
                        progress_callback(*update)
            payload = future.result()
            check_cancel()
            return AnalysisResult(**payload)
        finally:
            if not future.done():
                cancellation.set()
                future.cancel()
            with self._lock:
                del self._jobs[future]
                if not self._jobs:
                    self._idle.set()

    def close(self, *, wait: bool = False) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                for future, cancellation in self._jobs.items():
                    cancellation.set()
                    future.cancel()
                if self._executor is not None:
                    self._shutdown_thread = Thread(target=self._shutdown, daemon=True)
                    self._shutdown_thread.start()
            shutdown_thread = self._shutdown_thread
        if wait and shutdown_thread is not None:
            shutdown_thread.join()

    def _shutdown(self):
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self._idle.wait()
            self._manager.shutdown()
