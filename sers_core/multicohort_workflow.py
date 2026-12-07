"""Owner-thread publication of generation-tagged multi-cohort runs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread, get_ident

from .config import AnalysisConfig
from .multicohort import (
    CancellationToken, ComparisonProgress, ComparisonRun, WindowCompatibility, run_comparison, window_compatibility,
)
from .multicohort_types import ComparisonRequest, ItemStatus


@dataclass(frozen=True, slots=True)
class MultiCohortSnapshot:
    generation: int = 0
    busy: bool = False
    statuses: tuple[ItemStatus, ...] = ()
    result: ComparisonRun | None = None
    error: str | None = None
    compatibility: WindowCompatibility = field(default_factory=lambda: window_compatibility({}))
    progress: tuple[ComparisonProgress, ...] = ()
    cancel_requested: bool = False


class MultiCohortWorkflow:
    """Workers enqueue events; only the creating thread's poll publishes them."""

    def __init__(self) -> None:
        self._owner = get_ident()
        self._generation = 0
        self._events: SimpleQueue[tuple[int, str, object]] = SimpleQueue()
        self._cancel = CancellationToken()
        self._snapshot = MultiCohortSnapshot()
        self.completion = Event()
        self._closed = False

    @property
    def snapshot(self) -> MultiCohortSnapshot:
        return self._snapshot

    @property
    def busy(self) -> bool:
        return self._snapshot.busy

    def _require_owner(self) -> None:
        if get_ident() != self._owner:
            raise RuntimeError("MultiCohortWorkflow must be driven by its owner thread.")

    def start(
        self, request: ComparisonRequest, output_root: str | Path, *, config: AnalysisConfig | None = None,
    ) -> None:
        self._require_owner()
        if self._closed:
            raise RuntimeError("MultiCohortWorkflow is closed.")
        self._cancel.set()
        self._generation += 1
        generation = self._generation
        token = self._cancel = CancellationToken()
        completion = self.completion = Event()
        statuses = tuple(
            [ItemStatus(entry.cohort_id, "cohort", "pending") for entry in request.cohorts]
            + [ItemStatus(entry.reference_id, "reference", "pending") for entry in request.references]
        )
        self._snapshot = MultiCohortSnapshot(generation, True, statuses)

        def work() -> None:
            try:
                result = run_comparison(
                    request, output_root, config=config, cancel=token,
                    progress=lambda status: self._events.put((generation, "item", status)),
                    compatibility=lambda gate: self._events.put((generation, "compatibility", gate)),
                    progress_callback=lambda update: self._events.put((generation, "progress", update)),
                )
                self._events.put((generation, "complete", result))
            except Exception as exc:
                self._events.put((generation, "error", f"{type(exc).__name__}: {exc}"))
            finally:
                completion.set()

        Thread(target=work, name=f"multicohort-{generation}", daemon=True).start()

    def cancel(self) -> None:
        self._require_owner()
        self._cancel.set()
        if self.busy:
            self._snapshot = replace(self._snapshot, progress=(), cancel_requested=True)

    def close(self) -> None:
        self._require_owner()
        self._cancel.set()
        self._generation += 1
        self._closed = True
        self._snapshot = MultiCohortSnapshot(self._generation)

    def poll(self) -> bool:
        self._require_owner()
        changed = False
        while True:
            try:
                generation, kind, payload = self._events.get_nowait()
            except Empty:
                break
            if generation != self._generation or self._closed:
                continue
            if kind == "progress":
                if self._cancel.is_set() or not self.busy:
                    continue
                assert isinstance(payload, ComparisonProgress)
                rows = {row.item_id: row for row in self._snapshot.progress}
                rows[payload.item_id] = payload
                self._snapshot = replace(self._snapshot, progress=tuple(rows.values()))
            elif kind == "item":
                assert isinstance(payload, ItemStatus)
                self._snapshot = replace(self._snapshot, statuses=tuple(
                    payload if item.item_id == payload.item_id else item for item in self._snapshot.statuses
                ))
            elif kind == "compatibility":
                assert isinstance(payload, WindowCompatibility)
                self._snapshot = replace(self._snapshot, compatibility=payload)
            elif kind == "complete":
                assert isinstance(payload, ComparisonRun)
                self._snapshot = replace(
                    self._snapshot, busy=False, result=payload, statuses=payload.stored.statuses,
                    compatibility=payload.compatibility,
                    progress=(),
                )
            else:
                assert isinstance(payload, str)
                self._snapshot = replace(self._snapshot, busy=False, error=payload, progress=())
            changed = True
        return changed
