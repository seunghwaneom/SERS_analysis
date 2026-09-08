from __future__ import annotations

from sers_local_gui.app import SersGuiApp
_REVIEW_PUBLICATION_RESULT = SersGuiApp.review_publication_result

from collections.abc import Iterator
from dataclasses import replace
import threading
import tkinter as tk

import pytest

from nir_publication_plot_fixtures import build_plot_fixture
from sers_core import plotting
from sers_local_gui.app import SersGuiApp
from sers_local_gui.publication_review import PublicationReviewWindow
from sers_local_gui.publication_review_model import FIGURE_GROUPS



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


def _preview_geometry(
    window: PublicationReviewWindow,
) -> tuple[tuple[int, int, int], ...]:
    geometry: list[tuple[int, int, int]] = []
    for index, (group_id, _label) in enumerate(FIGURE_GROUPS):
        window.notebook.select(index)
        window.window.update()
        canvas = window.view.canvases[group_id]
        images = [
            item for item in canvas.find_all() if canvas.type(item) == "image"
        ]
        assert len(images) == 1
        bounds = canvas.bbox(images[0])
        assert bounds is not None
        geometry.append((bounds[2] - bounds[0], bounds[2], canvas.winfo_width()))
    return tuple(geometry)


def test_previews_fit_the_gallery_after_supported_viewport_resize(
    tk_root: tk.Tk,
) -> None:
    # Given: all exact figure groups in the default native viewport.
    window = _open_review(tk_root)
    try:
        window.window.geometry("1180x820")
        window.window.update()
        default_geometry = _preview_geometry(window)

        # When: the review is resized to its supported compact viewport.
        window.window.geometry("1040x700")
        window.window.update()
        compact_geometry = _preview_geometry(window)

        # Then: images adapt without horizontal cropping or thumbnail-sized plots.
        assert all(
            right <= canvas_width
            for _width, right, canvas_width in (*default_geometry, *compact_geometry)
        )
        assert all(width >= 600 for width, _right, _canvas in compact_geometry)
        assert all(
            compact[0] <= default[0]
            for default, compact in zip(default_geometry, compact_geometry, strict=True)
        )
        assert any(
            compact[0] < default[0]
            for default, compact in zip(default_geometry, compact_geometry, strict=True)
        )
    finally:
        window.close()


def test_review_lists_typed_mixed_evidence_and_all_figure_groups(
    tk_root: tk.Tk,
) -> None:
    # Given: a real aggregate containing supported, withheld, failed, and source-failure evidence.
    window = _open_review(tk_root)
    try:
        # When: its initial cohort/region scope finishes rendering in a real Tk view.
        values = [window.tree.item(item, "values") for item in window.tree.get_children("")]
        descendants = [
            window.tree.item(variant, "values")
            for cohort in window.tree.get_children("")
            for region in window.tree.get_children(cohort)
            for record in window.tree.get_children(region)
            for variant in window.tree.get_children(record)
        ]
        selected_groups = []
        for index in range(5):
            window.notebook.select(index)
            selected_groups.append(window.notebook.tab("current", "text"))

        # Then: identities, reasons, exact group tabs, and worker state are published.
        assert any(row[0] == "failure" and row[1] == "failed" for row in values)
        assert {row[1] for row in descendants} == {"supported", "withheld", "failed"}
        assert any("baseline_sensitive" in row[2] for row in descendants)
        assert any("nonconvergence" in row[2] for row in descendants)
        assert tuple(selected_groups) == tuple(label for _group, label in FIGURE_GROUPS)
        assert {asset.group_id for asset in window.assets} == {
            group for group, _label in FIGURE_GROUPS
        }
        assert not window._worker.busy
        assert window._worker.completed.is_set()
    finally:
        window.close()


def test_compact_evidence_keeps_status_and_selected_reasons_readable(
    tk_root: tk.Tk,
) -> None:
    # Given: a retained alternative with a publication-withholding reason.
    window = _open_review(tk_root)
    entry = next(
        item for item in window._entries
        if item.kind == "variant" and item.status == "withheld"
    )
    try:
        # When: that alternative is selected at the compact viewport.
        window.window.geometry("1040x700")
        window.tree.selection_set(entry.entry_id)
        window.tree.see(entry.entry_id)
        window.selection_changed()
        window.window.update()

        # Then: its complete status column fits and details retain source values.
        bounds = window.tree.bbox(entry.entry_id, "status")
        assert bounds
        assert bounds[0] >= 0
        assert bounds[0] + bounds[2] <= window.tree.winfo_width()
        details = window.view.evidence.details.get("1.0", "end-1c")
        for value in (entry.label, entry.kind, entry.status, *entry.reasons):
            assert value in details
        assert str(window.view.evidence.details.cget("state")) == "disabled"
    finally:
        window.close()


def test_selecting_source_failure_clears_healthy_figures_and_shows_failure_evidence(
    tk_root: tk.Tk,
) -> None:
    # Given: a healthy rendered scope and a typed source-failure row.
    window = _open_review(tk_root)
    healthy_assets = window.assets
    failure_entry = next(entry for entry in window._entries if entry.failure is not None)

    # When: the real Treeview selects the source failure.
    window.tree.selection_set(failure_entry.entry_id)
    window.selection_changed()
    try:
        # Then: stale healthy evidence is released and dedicated failure evidence is visible.
        assert window.assets == ()
        assert window.selected_failure == failure_entry.failure
        assert all(not asset.figure.axes for asset in healthy_assets)
        first_group = FIGURE_GROUPS[0][0]
        assert window.view.canvases[first_group].find_all()
        assert str(window.view.export_button.cget("state")) == "disabled"
    finally:
        window.close()


def test_failure_only_result_opens_without_starting_a_render(tk_root: tk.Tk) -> None:
    # Given: an aggregate containing only a source failure.
    result = build_plot_fixture()
    failure_only = replace(result, records=())
    app = SersGuiApp.__new__(SersGuiApp)
    app.root = tk_root
    app._publication_reviews = []

    # When: the aggregate is opened through the application method.
    window = _REVIEW_PUBLICATION_RESULT(app, failure_only)
    try:
        # Then: the source failure is selected without a record lookup or worker job.
        assert window.selected_failure == failure_only.failures[0]
        assert window.assets == ()
        assert not window._worker.busy
        assert window._worker.operation is None
    finally:
        window.close()


def test_scope_replacement_closes_only_owned_figures(tk_root: tk.Tk) -> None:
    # Given: one rendered compatible cohort scope.
    window = _open_review(tk_root)
    first_assets = window.assets
    unrelated = next(
        entry
        for entry in window._entries
        if entry.kind == "record"
        and entry.scope is not None
        and entry.scope.cohort_id == "cohort-unrelated"
    )

    # When: the real Treeview selects the unrelated cohort scope.
    window.tree.selection_set(unrelated.entry_id)
    window.selection_changed()
    _drain_completed(window)
    try:
        # Then: replacement figures are distinct and prior owned figures are released.
        assert window.assets
        assert all(not asset.figure.axes for asset in first_assets)
        assert all(asset.figure.axes for asset in window.assets)
    finally:
        current = window.assets
        window.close()
    assert all(not asset.figure.axes for asset in current)


def test_close_discards_late_render_without_figure_leak(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: rendering blocked after the callback has subscribed to worker completion.
    started = threading.Event()
    release = threading.Event()
    built_assets = plotting.build_nir_publication_figures(build_plot_fixture())

    def blocked_build(_result):
        started.set()
        assert release.wait(30.0)
        return built_assets

    monkeypatch.setattr(plotting, "build_nir_publication_figures", blocked_build)
    app = SersGuiApp.__new__(SersGuiApp)
    app.root = tk_root
    app._publication_reviews = []
    window = _REVIEW_PUBLICATION_RESULT(app, build_plot_fixture())
    assert started.wait(30.0)

    # When: the window closes before rendering can publish.
    window.close()
    release.set()
    assert window._worker.completed.wait(30.0)

    # Then: stale callbacks cannot reopen Tk and every generated figure is released.
    assert not window.is_open
    assert window._worker.poll() == ()
    assert all(not asset.figure.axes for asset in built_assets)


def test_missing_voltage_withheld_and_failed_evidence_remain_reviewable(
    tk_root: tk.Tk,
) -> None:
    result = build_plot_fixture()
    first = result.records[0]
    no_voltage = replace(
        first,
        identity=replace(
            first.identity,
            potential_kind="unknown",
            potential_value_v=None,
            potential_label="not recorded",
        ),
    )
    result = replace(result, records=(no_voltage, *result.records[1:]))
    app = SersGuiApp.__new__(SersGuiApp)
    app.root = tk_root
    app._publication_reviews = []

    window = _REVIEW_PUBLICATION_RESULT(app, result)
    _drain_completed(window)
    try:
        descendants = [
            window.tree.item(item, "values")
            for item in window.tree.get_children("record:0")
        ]
        assert no_voltage.identity.potential_value_v is None
        assert {row[1] for row in descendants} == {
            "supported", "withheld", "failed",
        }
        assert window.assets
    finally:
        window.close()


def test_review_details_disclose_global_shared_shape_scope_without_width_claims(
    tk_root: tk.Tk,
) -> None:
    result = build_plot_fixture()
    record = result.records[0]
    selected = record.variants[0]
    assert selected.fit is not None
    global_fit = replace(
        selected.fit,
        fit_strategy="global_voltage_set",
        global_fit_id="global-region-1",
        global_shared_parameters=(("component_0_sigma_cm1", 2.5),),
    )
    global_variant = replace(selected, fit=global_fit)
    result = replace(
        result,
        records=(
            replace(record, variants=(global_variant, *record.variants[1:])),
            *result.records[1:],
        ),
    )
    app = SersGuiApp.__new__(SersGuiApp)
    app.root = tk_root
    app._publication_reviews = []
    window = _REVIEW_PUBLICATION_RESULT(app, result)
    try:
        window.tree.selection_set("variant:0:0")
        window.selection_changed()
        details = window.view.evidence.details.get("1.0", "end-1c")
        assert "Fit strategy: global_voltage_set" in details
        assert "global-region-1" in details
        assert "component_0_sigma_cm1=2.5" in details
        assert "Global shared FWHM is not a per-potential width estimate" in details
        assert "width stability" not in details.lower()
        assert "drift detection" not in details.lower()
    finally:
        window.close()
