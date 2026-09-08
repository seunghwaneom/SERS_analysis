from __future__ import annotations

from sers_local_gui.app import SersGuiApp
_REVIEW_PUBLICATION_RESULT = SersGuiApp.review_publication_result

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
import threading
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nir_publication_plot_fixtures import build_plot_fixture
from nir_publication_result_fixtures import record_result
from test_publication_general_exports import _evidence, _mixed_result
from sers_core import general_sers_export, plotting
from sers_core.general_sers_export import (
    complete_publication_coverage,
    validate_publication_batch,
)
from sers_core.nir_publication_plot_types import PublicationFigureAsset
from sers_local_gui.app import SersGuiApp
from sers_local_gui.publication_review import PublicationReviewWindow



@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


def _drain_completed(window: PublicationReviewWindow) -> None:
    assert window._worker.completed.wait(30.0)
    if window._after_id is not None:
        window.window.after_cancel(window._after_id)
        window._after_id = None
    window._drain()


def _open_review(root: tk.Tk) -> PublicationReviewWindow:
    app = SersGuiApp.__new__(SersGuiApp)
    app.root = root
    app._publication_reviews = []
    window = _REVIEW_PUBLICATION_RESULT(app, build_plot_fixture())
    _drain_completed(window)
    return window


def _complete_evidence():
    base = _mixed_result()
    usable_second_cohort = record_result(
        spot="C", scan="1", potential=1.0, cohort="cohort-b",
    )
    base = replace(base, records=base.records + (usable_second_cohort,))
    first = base.records[0]
    first_variant = first.variants[0]
    second_region = replace(first.region, region_id="band-2")
    second_variant = replace(
        first_variant,
        fit=replace(first_variant.fit, region_id="band-2"),
    )
    multi_region = replace(
        first,
        region=second_region,
        recommendation=replace(first.recommendation, region_id="band-2"),
        variants=(second_variant,),
    )
    return _evidence(replace(base, records=base.records + (multi_region,)))


def _open_complete_review(root: tk.Tk) -> PublicationReviewWindow:
    evidence = _complete_evidence()
    app = SersGuiApp.__new__(SersGuiApp)
    app.root = root
    app._publication_reviews = []
    window = _REVIEW_PUBLICATION_RESULT(
        app,
        evidence.quantification,
        evidence=evidence,
    )
    _drain_completed(window)
    return window


def test_real_review_exports_validated_complete_evidence_batch(
    tk_root: tk.Tk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _open_complete_review(tk_root)
    assert window.evidence is not None
    evidence = window.evidence
    destination = tmp_path / "complete-batch"
    submitted = []
    assets: tuple[PublicationFigureAsset, ...] = ()
    export = general_sers_export.export_publication_batch

    def observed_export(request):
        submitted.append(request)
        return export(request)

    monkeypatch.setattr(
        general_sers_export,
        "export_publication_batch",
        observed_export,
    )
    try:
        failure_entry = next(iter(window._failure_by_entry))
        window.view.select_entry(failure_entry)
        window.selection_changed()
        assert window.selected_failure is not None
        assert str(window.view.export_button.cget("state")) == "disabled"
        assert str(window.view.batch_export_button.cget("state")) == "normal"

        record_entry = next(iter(window._scope_by_entry))
        window.view.select_entry(record_entry)
        window.selection_changed()
        _drain_completed(window)
        assets = window.assets
        assert assets

        window.batch_export_to(destination)
        assert str(window.view.cancel_button.cget("state")) == "disabled"
        _drain_completed(window)

        assert len(submitted) == 1
        request = submitted[0]
        expected = complete_publication_coverage(evidence.quantification)
        assert request.evidence is evidence
        assert request.coverage == expected
        assert window.batch_export_result is not None
        manifest = validate_publication_batch(window.batch_export_result.manifest_path)
        assert manifest["exported_scope_count"] == len(expected)
        assert len(manifest["coverage"]) == sum(
            len(scope.group_ids) for scope in expected
        )
        assert manifest["record_region_count"] == 5
        assert manifest["failure_count"] == 1
        assert any(len(scope.cohort_ids) > 1 for scope in expected)
        assert all(asset.figure.axes for asset in assets)
    finally:
        window.close()
        assert all(not asset.figure.axes for asset in assets)


def test_completed_review_passes_exact_retained_evidence_keyword(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = _complete_evidence()
    opened = []
    app = SersGuiApp.__new__(SersGuiApp)
    app.root = tk_root
    app.state = SimpleNamespace(
        last_publication_evidence=evidence,
        last_publication_evidence_generation=7,
        last_result=SimpleNamespace(plan=object()),
        last_publication_error=None,
        workflow=SimpleNamespace(generation=7),
        analysis_type_var=SimpleNamespace(get=lambda: "nir"),
    )
    monkeypatch.setattr(app, "_is_busy", lambda: False)
    monkeypatch.setattr("sers_local_gui.app.AnalysisResult", object)
    monkeypatch.setattr(
        app,
        "review_publication_result",
        lambda result, *, evidence=None: opened.append((result, evidence)) or object(),
    )

    app.review_completed_publication()

    assert opened == [(evidence.quantification, evidence)]


def test_batch_failure_and_collision_preserve_preview_assets(
    tk_root: tk.Tk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _open_complete_review(tk_root)
    assets = window.assets
    shown = Mock()
    monkeypatch.setattr("sers_local_gui.publication_review.messagebox.showerror", shown)
    collision = tmp_path / "collision"
    collision.mkdir()
    sentinel = collision / "sentinel.bin"
    sentinel.write_bytes(b"preserve")
    try:
        window.batch_export_to(collision)
        _drain_completed(window)
        assert sentinel.read_bytes() == b"preserve"
        assert tuple(collision.iterdir()) == (sentinel,)
        assert shown.call_count == 1
        assert "already exists" in shown.call_args.args[1]
        assert window.assets == assets
        assert all(asset.figure.axes for asset in assets)

        failed = tmp_path / "failed"
        monkeypatch.setattr(
            general_sers_export,
            "export_publication_batch",
            Mock(side_effect=OSError("injected batch export failure")),
        )
        window.batch_export_to(failed)
        _drain_completed(window)
        assert shown.call_count == 2
        assert shown.call_args.args[1] == "injected batch export failure"
        assert not failed.exists()
        assert window.assets == assets
        assert all(asset.figure.axes for asset in assets)
    finally:
        window.close()
        assert all(not asset.figure.axes for asset in assets)


def test_exact_export_records_manifest_off_tk_thread(
    tk_root: tk.Tk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: five rendered exact assets and an observed exporter thread.
    window = _open_review(tk_root)
    assert str(window.view.batch_export_button.cget("state")) == "disabled"
    destination = tmp_path / "publication-review"
    caller_thread = threading.get_ident()
    export_threads: list[int] = []
    export = plotting.export_nir_publication_figures

    def observed_export(
        assets: tuple[PublicationFigureAsset, ...],
        output_dir: str | Path,
    ) -> Path:
        export_threads.append(threading.get_ident())
        return export(assets, output_dir)

    monkeypatch.setattr(plotting, "export_nir_publication_figures", observed_export)
    try:
        # When: export is requested through the review surface.
        window.export_to(destination)
        _drain_completed(window)

        # Then: the exact exporter publishes its manifest and all formats off-thread.
        assert len(export_threads) == 1
        assert export_threads[0] != caller_thread
        assert window.export_manifest == destination / "manifest.json"
        assert window.export_manifest.is_file()
        assert {path.suffix for path in destination.iterdir()} >= {
            ".pdf", ".svg", ".png", ".csv", ".json",
        }
        assert len(tuple(destination.glob("*.pdf"))) == len(window.assets)
        assert len(tuple(destination.glob("*.csv"))) == len(window.assets)
        assert not window._worker.busy
    finally:
        window.close()


def test_export_failure_displays_exception_copy_on_main_thread(
    tk_root: tk.Tk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a rendered review and a specific exporter exception.
    window = _open_review(tk_root)
    shown = Mock()
    failure = OSError("destination unavailable")
    monkeypatch.setattr(
        plotting,
        "export_nir_publication_figures",
        Mock(side_effect=failure),
    )
    monkeypatch.setattr("sers_local_gui.publication_review.messagebox.showerror", shown)
    try:
        # When: the worker completes before the pending Tk callback drains its event.
        window.export_to(tmp_path / "failed-export")
        assert window._worker.completed.wait(30.0)
        shown.assert_not_called()
        _drain_completed(window)

        # Then: the main-thread dialog receives an exact copy of the exception detail.
        shown.assert_called_once()
        assert shown.call_args.args[1] == str(failure)
        assert not window._worker.busy
        assert window.export_manifest is None
    finally:
        window.close()


def test_export_is_not_offered_as_cancellable(
    tk_root: tk.Tk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a rendered review whose real exporter is held at its boundary.
    window = _open_review(tk_root)
    started = threading.Event()
    release = threading.Event()
    export = plotting.export_nir_publication_figures

    def blocked_export(
        assets: tuple[PublicationFigureAsset, ...],
        output_dir: str | Path,
    ) -> Path:
        started.set()
        assert release.wait(30.0)
        return export(assets, output_dir)

    monkeypatch.setattr(plotting, "export_nir_publication_figures", blocked_export)
    try:
        # When: export begins.
        window.export_to(tmp_path / "non-cancellable-export")
        assert started.wait(30.0)

        # Then: Tk exposes no cancellation action for the non-cancellable exporter.
        assert window._worker.operation == "export"
        assert not window._worker.cancellable
        assert str(window.view.cancel_button.cget("state")) == "disabled"
        release.set()
        _drain_completed(window)
    finally:
        release.set()
        window.close()


def test_close_waits_for_active_export_before_destroying_tk_window(
    tk_root: tk.Tk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a review with an exact export blocked before any files are written.
    window = _open_review(tk_root)
    assets = window.assets
    export_started = threading.Event()
    close_started = threading.Event()
    release_export = threading.Event()
    export = plotting.export_nir_publication_figures

    def blocked_export(
        owned_assets: tuple[PublicationFigureAsset, ...],
        output_dir: str | Path,
    ) -> Path:
        export_started.set()
        assert release_export.wait(30.0)
        return export(owned_assets, output_dir)

    close_worker = window._worker.close

    def observed_close(
        owned_assets: tuple[PublicationFigureAsset, ...],
    ) -> None:
        close_started.set()
        close_worker(owned_assets)

    monkeypatch.setattr(plotting, "export_nir_publication_figures", blocked_export)
    monkeypatch.setattr(window._worker, "close", observed_close)
    destination = tmp_path / "close-joined-export"
    window.export_to(destination)
    assert export_started.wait(30.0)

    def release_after_close_claims_job() -> None:
        assert close_started.wait(30.0)
        release_export.set()

    releaser = threading.Thread(target=release_after_close_claims_job)
    releaser.start()

    # When: the Tk review closes while its non-cancellable export is active.
    window.close()
    releaser.join(30.0)

    # Then: teardown returns only after export finishes and owned figures are released.
    assert not releaser.is_alive()
    assert not window.is_open
    assert (destination / "manifest.json").is_file()
    assert all(not asset.figure.axes for asset in assets)
