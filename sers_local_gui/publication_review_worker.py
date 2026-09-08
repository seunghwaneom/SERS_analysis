"""Background rendering and export for the Tk publication-review window."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import queue
import threading
from typing import Literal, assert_never

from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core import general_sers_export, plotting
from sers_core.general_sers_publication_types import (
    PublicationBatchExportRequest,
    PublicationBatchExportResult,
)
from sers_core.nir_publication_plot_types import PublicationFigureAsset
from sers_core.nir_publication_result import PublicationQuantificationResult

from .publication_review_model import (
    PublicationReviewScope,
    displayed_assets,
    release_assets,
    scoped_result,
)

PublicationOperation = Literal["render", "export", "batch_export"]


class PublicationWorkerStateError(RuntimeError):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class PublicationRenderReady:
    generation: int
    assets: tuple[PublicationFigureAsset, ...]
    png_by_group: tuple[tuple[str, bytes], ...]


@dataclass(frozen=True, slots=True)
class PublicationExportReady:
    generation: int
    manifest_path: Path


@dataclass(frozen=True, slots=True)
class PublicationBatchExportReady:
    generation: int
    result: PublicationBatchExportResult


@dataclass(frozen=True, slots=True)
class PublicationReviewFailure:
    generation: int
    operation: PublicationOperation
    detail: str


PublicationReviewEvent = (
    PublicationRenderReady
    | PublicationExportReady
    | PublicationBatchExportReady
    | PublicationReviewFailure
)


class PublicationReviewWorker:
    """Own one non-overlapping review job and publish through a polled queue."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: queue.SimpleQueue[PublicationReviewEvent] = queue.SimpleQueue()
        self._generation = 0
        self._busy = False
        self._closed = False
        self._operation: PublicationOperation | None = None
        self._thread: threading.Thread | None = None
        self._release_when_done: tuple[PublicationFigureAsset, ...] = ()
        self.completed = threading.Event()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    @property
    def operation(self) -> PublicationOperation | None:
        with self._lock:
            return self._operation

    @property
    def cancellable(self) -> bool:
        with self._lock:
            return self._operation == "render"

    def _begin(self, operation: PublicationOperation) -> int:
        with self._lock:
            if self._closed:
                raise PublicationWorkerStateError(
                    "The publication review worker is closed."
                )
            if self._busy:
                raise PublicationWorkerStateError(
                    "A publication review operation is already running."
                )
            self._generation += 1
            self._busy = True
            self._operation = operation
            self.completed.clear()
            return self._generation

    def request_render(
        self,
        result: PublicationQuantificationResult,
        scope: PublicationReviewScope,
    ) -> int:
        generation = self._begin("render")
        thread = threading.Thread(
            target=self._render,
            args=(generation, result, scope),
            daemon=True,
            name="publication-review-render",
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return generation

    def request_export(
        self,
        assets: tuple[PublicationFigureAsset, ...],
        destination: Path,
    ) -> int:
        generation = self._begin("export")
        thread = threading.Thread(
            target=self._export,
            args=(generation, assets, destination),
            daemon=False,
            name="publication-review-export",
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return generation

    def request_batch_export(self, request: PublicationBatchExportRequest) -> int:
        generation = self._begin("batch_export")
        thread = threading.Thread(
            target=self._batch_export,
            args=(generation, request),
            daemon=False,
            name="publication-review-batch-export",
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return generation

    def _publish(self, generation: int, event: PublicationReviewEvent) -> bool:
        with self._lock:
            if self._closed or generation != self._generation:
                return False
            self._events.put(event)
            return True

    def _finish(self) -> None:
        with self._lock:
            deferred = self._release_when_done
            self._release_when_done = ()
            if deferred:
                release_assets(deferred)
            self._busy = False
            self._operation = None
            self.completed.set()

    def _render(
        self,
        generation: int,
        result: PublicationQuantificationResult,
        scope: PublicationReviewScope,
    ) -> None:
        built: tuple[PublicationFigureAsset, ...] = ()
        try:
            built = plotting.build_nir_publication_figures(scoped_result(result, scope))
            selected = displayed_assets(built, scope)
            selected_ids = {id(asset) for asset in selected}
            release_assets(tuple(asset for asset in built if id(asset) not in selected_ids))
            built = selected
            with plotting.MATPLOTLIB_LOCK:
                previews = []
                for asset in selected:
                    stream = BytesIO()
                    FigureCanvasAgg(asset.figure).print_png(stream)
                    previews.append((asset.group_id, stream.getvalue()))
            if self._publish(
                generation,
                PublicationRenderReady(generation, selected, tuple(previews)),
            ):
                built = ()
        except Exception as error:  # noqa: BROAD_EXCEPT_OK - worker boundary reports to Tk
            self._publish(
                generation,
                PublicationReviewFailure(generation, "render", str(error)),
            )
        finally:
            if built:
                release_assets(built)
            self._finish()

    def _export(
        self,
        generation: int,
        assets: tuple[PublicationFigureAsset, ...],
        destination: Path,
    ) -> None:
        try:
            manifest = plotting.export_nir_publication_figures(assets, destination)
            self._publish(generation, PublicationExportReady(generation, manifest))
        except Exception as error:  # noqa: BROAD_EXCEPT_OK - worker boundary reports to Tk
            self._publish(
                generation,
                PublicationReviewFailure(generation, "export", str(error)),
            )
        finally:
            self._finish()

    def _batch_export(
        self,
        generation: int,
        request: PublicationBatchExportRequest,
    ) -> None:
        try:
            with plotting.MATPLOTLIB_LOCK:
                result = general_sers_export.export_publication_batch(request)
            self._publish(
                generation,
                PublicationBatchExportReady(generation, result),
            )
        except Exception as error:  # noqa: BROAD_EXCEPT_OK - worker boundary reports to Tk
            self._publish(
                generation,
                PublicationReviewFailure(generation, "batch_export", str(error)),
            )
        finally:
            self._finish()

    def poll(self) -> tuple[PublicationReviewEvent, ...]:
        events: list[PublicationReviewEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return tuple(events)

    def _discard_events(self) -> None:
        for event in self.poll():
            match event:
                case PublicationRenderReady(assets=assets):
                    release_assets(assets)
                case (
                    PublicationExportReady()
                    | PublicationBatchExportReady()
                    | PublicationReviewFailure()
                ):
                    pass
                case unreachable:
                    assert_never(unreachable)

    def cancel(self) -> None:
        with self._lock:
            if self._closed or self._operation in ("export", "batch_export"):
                return
            self._generation += 1
        self._discard_events()

    def close(self, assets: tuple[PublicationFigureAsset, ...]) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            export_thread = (
                self._thread
                if self._operation in ("export", "batch_export")
                else None
            )
            if self._busy:
                self._release_when_done += assets
                assets = ()
        self._discard_events()
        if export_thread is not None and export_thread is not threading.current_thread():
            export_thread.join()
            self._discard_events()
        if assets:
            release_assets(assets)
