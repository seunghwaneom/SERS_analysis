from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from sers_core import cpa_band, cpa_band_reporting
from sers_local_gui.app import SersGuiApp
from sers_local_gui.frames import ControlsWidgets


def test_tk_cpa_control_is_absent() -> None:
    # Given the desktop controls, when inspected, then no CPA slot exists.
    assert "cpa_button" not in ControlsWidgets.__dataclass_fields__


def test_core_cpa_analysis_remains_importable() -> None:
    # Given the retained core module, when resolved, then its public runner remains.
    assert callable(cpa_band.run_cpa_band_analysis)
    assert not hasattr(SersGuiApp, "_run_cpa_band_comparison")


def test_core_cpa_reporting_remains_importable() -> None:
    # Given core reporting, when resolved, then the report exporter remains.
    assert callable(cpa_band_reporting.save_cpa_band_report)
    assert not hasattr(SersGuiApp, "run_cpa_band_comparison")


def _widget_descendants(widget):
    pending = list(getattr(widget, "children", ()))
    descendants = []
    while pending:
        item = pending.pop()
        descendants.append(item)
        pending.extend(getattr(item, "children", ()))
    return descendants


def _explorer_control(app, widget_type, description: str):
    return next(
        widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widget_type) and widget.description == description
    )


@pytest.mark.parametrize("cancel_via_button", [True, False])
def test_widget_cpa_button_runs_with_explicit_output_root_and_cancels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cancel_via_button: bool,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign

    class FakeIOLoop:
        def __init__(self) -> None:
            self.scheduled = []

        def call_later(self, _delay, callback) -> None:
            self.scheduled.append(callback)

        def run_all(self) -> None:
            while self.scheduled:
                self.scheduled.pop(0)()

    class FakeShell:
        kernel = SimpleNamespace(io_loop=FakeIOLoop())

    started = threading.Event()
    release = threading.Event()
    cancelled = threading.Event()
    calls: dict[str, object] = {}
    controllers = []
    build_controller = explorer_redesign.build_staged_explorer_controller

    def capture_controller(**kwargs):
        controller = build_controller(**kwargs)
        controllers.append(controller)
        return controller

    monkeypatch.setattr(
        explorer_redesign, "build_staged_explorer_controller", capture_controller
    )

    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: FakeShell())
    monkeypatch.setattr(
        explorer_redesign,
        "_records_for_sources",
        lambda sources, *, cancel_check=None: ["record-1"],
    )

    def run_cpa(records, output_dir, *, progress_callback, cancel_check):
        calls["records"] = records
        calls["output_dir"] = Path(output_dir)
        progress_callback("widget progress marker")
        started.set()
        release.wait(1.0)
        try:
            if not cancel_via_button:
                raise CancelledError("Backend cancellation")
            cancel_check()
        except CancelledError:
            cancelled.set()
            raise
        return Path(output_dir) / "index.html"

    monkeypatch.setattr(explorer_redesign, "run_cpa_band_analysis", run_cpa, raising=False)
    monkeypatch.setattr("sers_core.cpa_band.run_cpa_band_analysis", run_cpa)

    app = explorer_redesign.build_explorer_gui(str(tmp_path / "source"))
    cpa_output = _explorer_control(app, widgets.Text, "CPA output")
    cpa_button = _explorer_control(app, widgets.Button, "CPA 2000 cm⁻¹ 비교")
    cancel_button = _explorer_control(app, widgets.Button, "Cancel operation")
    cpa_output.value = str(tmp_path / "reports")
    controller = controllers[0]
    existing_result = object()
    controller.result = existing_result
    existing_draft = controller.draft

    cpa_button.click()
    assert started.wait(0.2)
    assert cpa_button.disabled
    assert cpa_output.disabled

    if cancel_via_button:
        cancel_button.click()
    release.set()
    FakeShell.kernel.io_loop.run_all()

    assert cancelled.wait(0.2)
    assert calls["records"] == ["record-1"]
    assert Path(calls["output_dir"]).parent == tmp_path / "reports" / "cpa_2000_comparison"
    assert cpa_button.disabled is False
    assert cpa_output.disabled is False
    assert controller.result is existing_result
    assert controller.draft is existing_draft
    app.close()
