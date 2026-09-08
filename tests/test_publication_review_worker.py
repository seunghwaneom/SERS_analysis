from __future__ import annotations

from sers_local_gui.app import SersGuiApp
_REVIEW_PUBLICATION_RESULT = SersGuiApp.review_publication_result

from pathlib import Path
import threading

import pytest

from nir_publication_plot_fixtures import build_plot_fixture
from sers_core import general_sers_export, plotting
from sers_core.general_sers_publication_types import (
    GeneralSersPublicationEvidence,
    PublicationBatchExportRequest,
    PublicationBatchExportResult,
)
from sers_core.nir_publication_plot_types import PublicationFigureAsset
from sers_local_gui.publication_review_model import (
    PublicationReviewScope,
    displayed_assets,
)
from sers_local_gui.publication_review_worker import (
    PublicationReviewWorker,
    PublicationWorkerStateError,
)


def _scope() -> PublicationReviewScope:
    record = build_plot_fixture().records[0]
    return PublicationReviewScope(
        record.cohort_id,
        record.region.region_id,
        record.record_id,
    )


def _assets() -> tuple[PublicationFigureAsset, ...]:
    return plotting.build_nir_publication_figures(build_plot_fixture())


def test_worker_exposes_separate_complete_batch_export_operation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    destination = tmp_path / "complete"
    result = PublicationBatchExportResult(destination / "manifest.json", 3, 9, 6)
    daemon_states: list[bool] = []

    def blocked_export(request):
        daemon_states.append(threading.current_thread().daemon)
        started.set()
        assert release.wait(30.0)
        return result

    monkeypatch.setattr(
        general_sers_export,
        "export_publication_batch",
        blocked_export,
    )
    worker = PublicationReviewWorker()
    request = object()
    generation = worker.request_batch_export(request)
    assert started.wait(30.0)
    assert worker.operation == "batch_export"
    assert not worker.cancellable

    worker.cancel()
    assert worker.operation == "batch_export"
    release.set()
    assert worker.completed.wait(30.0)

    events = worker.poll()
    assert len(events) == 1
    assert events[0].generation == generation
    assert events[0].result is result
    assert daemon_states == [False]


def test_close_joins_non_daemon_complete_batch_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    close_claimed = threading.Event()
    destination = tmp_path / "complete"
    result = PublicationBatchExportResult(destination / "manifest.json", 1, 1, 0)

    def blocked_export(_request):
        started.set()
        assert release.wait(30.0)
        return result

    monkeypatch.setattr(
        general_sers_export,
        "export_publication_batch",
        blocked_export,
    )
    worker = PublicationReviewWorker()
    worker.request_batch_export(object())
    assert started.wait(30.0)
    discard = worker._discard_events

    def observed_discard() -> None:
        close_claimed.set()
        discard()

    monkeypatch.setattr(worker, "_discard_events", observed_discard)
    closer = threading.Thread(target=worker.close, args=((),))
    closer.start()
    assert close_claimed.wait(30.0)
    release.set()
    closer.join(30.0)

    assert not closer.is_alive()
    assert worker.completed.is_set()
    assert not worker.busy
    assert worker.poll() == ()


def test_complete_batch_export_excludes_other_matplotlib_users(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an exact signal while the worker is inside the batch exporter.
    entered = threading.Event()
    release = threading.Event()
    evidence = GeneralSersPublicationEvidence(build_plot_fixture(), ())
    request = PublicationBatchExportRequest(
        evidence,
        general_sers_export.complete_publication_coverage(evidence.quantification),
        tmp_path / "serialized",
    )
    result = PublicationBatchExportResult(request.output_dir / "manifest.json", 1, 1, 0)

    def blocked_export(_request: PublicationBatchExportRequest) -> PublicationBatchExportResult:
        entered.set()
        assert release.wait(30.0)
        return result

    monkeypatch.setattr(general_sers_export, "export_publication_batch", blocked_export)
    worker = PublicationReviewWorker()
    worker.request_batch_export(request)
    try:
        assert entered.wait(30.0)
        # When: another renderer attempts the shared lock during the export.
        acquired = plotting.MATPLOTLIB_LOCK.acquire(blocking=False)
        if acquired:
            plotting.MATPLOTLIB_LOCK.release()
        # Then: batch figure construction/export excludes that renderer.
        assert not acquired
    finally:
        release.set()
        assert worker.completed.wait(30.0)
        worker.close(())


def test_cancel_releases_render_completed_before_queue_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real render result queued after the worker has completed.
    result = build_plot_fixture()
    scope = _scope()
    built = _assets()
    selected = displayed_assets(built, scope)
    monkeypatch.setattr(plotting, "build_nir_publication_figures", lambda _result: built)
    worker = PublicationReviewWorker()
    worker.request_render(result, scope)
    assert worker.completed.wait(30.0)
    assert not worker.busy
    assert all(asset.figure.axes for asset in selected)

    # When: cancellation invalidates the completed job before a consumer polls it.
    worker.cancel()

    # Then: queued render ownership is released rather than silently discarded.
    assert worker.poll() == ()
    assert all(not asset.figure.axes for asset in selected)


def test_close_releases_render_completed_before_queue_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real render result queued after the worker has completed.
    result = build_plot_fixture()
    scope = _scope()
    built = _assets()
    selected = displayed_assets(built, scope)
    monkeypatch.setattr(plotting, "build_nir_publication_figures", lambda _result: built)
    worker = PublicationReviewWorker()
    worker.request_render(result, scope)
    assert worker.completed.wait(30.0)
    assert all(asset.figure.axes for asset in selected)

    # When: the worker closes before a consumer polls the completed result.
    worker.close(())

    # Then: the queued figures owned by that job are released exactly once.
    assert worker.poll() == ()
    assert all(not asset.figure.axes for asset in selected)


def test_non_overlapping_render_rejects_a_second_job_and_releases_its_own_assets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one render blocked inside the real publication-asset boundary.
    result = build_plot_fixture()
    scope = _scope()
    built = _assets()
    started = threading.Event()
    release = threading.Event()

    def blocked_build(_result):
        started.set()
        assert release.wait(30.0)
        return built

    monkeypatch.setattr(plotting, "build_nir_publication_figures", blocked_build)
    worker = PublicationReviewWorker()
    worker.request_render(result, scope)
    assert started.wait(30.0)

    # When: another job is requested before the first one completes.
    with pytest.raises(PublicationWorkerStateError):
        worker.request_render(result, scope)

    # Then: the first job remains authoritative and close releases only its figures.
    release.set()
    assert worker.completed.wait(30.0)
    worker.close(())
    assert all(not asset.figure.axes for asset in built)


def test_close_waits_for_non_daemon_export_and_releases_deferred_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an export blocked after observing its thread lifetime policy.
    assets = _assets()
    started = threading.Event()
    release_export = threading.Event()
    close_marked = threading.Event()
    export_daemon: list[bool] = []
    export = plotting.export_nir_publication_figures

    def blocked_export(
        owned_assets: tuple[PublicationFigureAsset, ...],
        destination: str | Path,
    ) -> Path:
        export_daemon.append(threading.current_thread().daemon)
        started.set()
        assert release_export.wait(30.0)
        return export(owned_assets, destination)

    monkeypatch.setattr(plotting, "export_nir_publication_figures", blocked_export)
    worker = PublicationReviewWorker()
    worker.request_export(assets, tmp_path / "joined-export")
    assert started.wait(30.0)
    discard_events = worker._discard_events

    def observed_discard() -> None:
        close_marked.set()
        discard_events()

    monkeypatch.setattr(worker, "_discard_events", observed_discard)
    close_thread = threading.Thread(target=worker.close, args=(assets,))

    # When: close claims the assets while the exporter is still writing them.
    close_thread.start()
    assert close_marked.wait(30.0)
    release_export.set()
    close_thread.join(30.0)

    # Then: close waits for export completion and publishes an atomic idle state.
    assert not close_thread.is_alive()
    assert worker.completed.is_set()
    assert not worker.busy
    assert export_daemon == [False]
    assert (tmp_path / "joined-export" / "manifest.json").is_file()
    assert all(not asset.figure.axes for asset in assets)
