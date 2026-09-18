from __future__ import annotations

import io
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sers_core.gallery_rendering import GallerySelection, RenderedGalleryImage
from sers_local_gui.analysis_visualization import AnalysisVisualization, _SerializedTkCanvas
from sers_local_gui.app import SersGuiApp
from sers_local_gui.output_window import OutputWindow
from sers_local_gui.frames import COLORS, reveal_focused_widget


@pytest.mark.parametrize("has_text", (False, True))
def test_clearing_output_never_creates_or_reveals_a_window(has_text: bool) -> None:
    output = OutputWindow(Mock(), Mock())
    output.images.append(object())
    output.plot_items.append({"png_bytes": b"previous"})
    output.text = Mock() if has_text else None
    output.window = Mock()
    output.show = Mock(side_effect=AssertionError("Clear must not open a window"))

    output.clear_output()

    assert output.images == []
    assert output.plot_items == []
    output.show.assert_not_called()
    output.window.deiconify.assert_not_called()
    output.window.lift.assert_not_called()
    if has_text:
        output.text.delete.assert_called_once_with("1.0", "end")


def _polling_visualization(worker: Mock) -> AnalysisVisualization:
    view = AnalysisVisualization.__new__(AnalysisVisualization)
    view._closed = False
    view._gallery_worker = worker
    view._gallery_generation = 7
    view._gallery_render_pending = True
    view._gallery_invalidated = False
    view._gallery_after_id = "previous-timer"
    view._gallery_pngs = {}
    view._gallery_titles = {}
    view._copy_image = Mock()
    view._show_image = Mock()
    view.gallery_status_var = Mock()
    view.gallery_choice_var = Mock(get=Mock(return_value="Fit and residual"))
    view.gallery_copy_button = Mock()
    view.gallery_open_button = Mock()
    view.gallery_region_combo = Mock()
    view.gallery_spot_combo = Mock()
    view.gallery_voltage_combo = Mock()
    view.gallery_choice_combo = Mock()
    view.gallery_representative_combo = Mock()
    view._display_gallery_image = Mock()
    view._schedule_gallery_poll = Mock()
    return view


def test_polling_continues_when_worker_finishes_between_poll_and_state_read() -> None:
    completed = RenderedGalleryImage(
        7, GallerySelection("region-1"), "ready", png_bytes=b"current-png",
    )
    worker = Mock(state="ready")
    worker.poll.side_effect = ((), (completed,))
    view = _polling_visualization(worker)

    view._poll_gallery()

    view._schedule_gallery_poll.assert_called_once_with()
    assert view._gallery_render_pending
    view._poll_gallery()

    assert view._gallery_pngs == {"quality": b"current-png"}
    assert not view._gallery_render_pending
    view._display_gallery_image.assert_called_once_with("quality")
    view.gallery_copy_button.configure.assert_called_once_with(state="normal")
    view.gallery_open_button.configure.assert_called_once_with(state="normal")


def test_old_render_completion_does_not_replace_the_selected_plot() -> None:
    stale = RenderedGalleryImage(
        6, GallerySelection("region-2", category="voltage"), "ready", png_bytes=b"stale-png",
    )
    view = _polling_visualization(Mock(poll=Mock(return_value=(stale,)), state="pending"))

    view._poll_gallery()

    assert view._gallery_pngs == {}
    view._display_gallery_image.assert_not_called()
    view.gallery_copy_button.configure.assert_not_called()
    view._schedule_gallery_poll.assert_called_once_with()
    assert view._gallery_render_pending


def test_render_failure_is_terminal_and_keeps_copy_unavailable() -> None:
    failed = RenderedGalleryImage(
        7, GallerySelection("region-1"), "error", error="Missing covariance",
    )
    view = _polling_visualization(Mock(poll=Mock(return_value=(failed,)), state="error"))

    view._poll_gallery()

    assert not view._gallery_render_pending
    view.gallery_status_var.set.assert_called_once_with("Plot unavailable: Missing covariance")
    view.gallery_copy_button.configure.assert_not_called()
    view._schedule_gallery_poll.assert_not_called()


def test_new_analysis_invalidates_pending_images_and_copy_controls() -> None:
    view = _polling_visualization(Mock())

    view.invalidate_gallery()

    view._gallery_worker.invalidate.assert_called_once_with()
    assert view._gallery_generation == 8
    assert not view._gallery_render_pending
    assert view._gallery_invalidated
    view.gallery_copy_button.configure.assert_called_once_with(state="disabled")
    view.gallery_open_button.configure.assert_called_once_with(state="disabled")


def test_cancelled_or_saved_operation_restores_previous_gallery_selection() -> None:
    view = _polling_visualization(Mock())
    view.invalidate_gallery()
    view._gallery_selection_changed = Mock()

    view.resume_gallery()

    assert not view._gallery_invalidated
    view._gallery_selection_changed.assert_called_once_with()
    for control in view._gallery_selection_controls:
        control.configure.assert_called_with(state="readonly")


@pytest.mark.parametrize("operation", ("draw", "resize"))
def test_tk_matplotlib_work_reschedules_without_waiting_for_render_lock(operation: str) -> None:
    canvas = _SerializedTkCanvas.__new__(_SerializedTkCanvas)
    widget = Mock()
    widget.after.return_value = "retry"
    canvas.get_tk_widget = Mock(return_value=widget)
    lock = Mock()
    lock.acquire.return_value = False
    event = SimpleNamespace(width=500, height=320)

    with patch("sers_local_gui.analysis_visualization.MATPLOTLIB_LOCK", lock):
        for _ in range(2):
            if operation == "draw":
                canvas.draw()
            else:
                canvas.resize(event)

    assert lock.acquire.call_count == 2
    lock.acquire.assert_called_with(blocking=False)
    lock.release.assert_not_called()
    widget.after.assert_called_once()
    assert widget.after.call_args.args[0] == 25
    canvas.cancel_pending()
    widget.after_cancel.assert_called_once_with("retry")


def test_keyboard_reveals_quality_controls_after_model_decision_tab() -> None:
    app = SersGuiApp.__new__(SersGuiApp)
    source = Mock()
    region = Mock()
    region.cget.return_value = "readonly"
    region.winfo_viewable.return_value = False
    notebook = Mock()
    app.paths = SimpleNamespace(source_entry=source)
    app.options = SimpleNamespace(
        decision_region_combo=Mock(), decision_choice_check_frame=Mock(),
        workspace_notebook=notebook,
    )
    app.analysis_visualization = SimpleNamespace(
        focus_controls=(region,), summary_toggle=Mock(), _gallery_result=object(),
    )
    app._focus_order = (source, region)

    assert app._move_workflow_focus(0, 1) == "break"

    notebook.select.assert_called_once_with(0)
    region.focus_set.assert_called_once_with()


def test_real_tk_final_publication_uses_selected_image_worker() -> None:
    app = SersGuiApp.__new__(SersGuiApp)
    view = AnalysisVisualization.__new__(AnalysisVisualization)
    view.present_gallery = Mock()
    app.analysis_visualization = view
    app.output = Mock()
    result = object()

    with patch("sers_local_gui.app.build_analysis_gallery_result") as eager_gallery:
        app._publish_final_plot_gallery(result)

    view.present_gallery.assert_called_once_with(result)
    eager_gallery.assert_not_called()
    app.output.append_figure_output.assert_not_called()
    app.output.clear_output.assert_not_called()


def test_keyboard_moves_through_model_choices_then_returns_to_workflow() -> None:
    app = SersGuiApp.__new__(SersGuiApp)
    first, second = Mock(), Mock()
    group = object()
    app._decision_focus_widgets = Mock(return_value=(first, second))
    app.options = SimpleNamespace(decision_choice_check_frame=group)
    app._focus_order = (object(), group, object())
    app._move_workflow_focus = Mock()

    assert app._move_decision_choice_focus(0, 1) == "break"
    second.focus_set.assert_called_once_with()
    assert app._move_decision_choice_focus(1, -1) == "break"
    first.focus_set.assert_called_once_with()
    assert app._move_decision_choice_focus(1, 1) == "break"
    app._move_workflow_focus.assert_called_with(1, 1)
    assert app._move_decision_choice_focus(0, -1) == "break"
    app._move_workflow_focus.assert_called_with(1, -1)


@pytest.mark.parametrize("ancestor_event", (False, True))
def test_focus_on_a_visible_button_does_not_scroll_its_setup(ancestor_event: bool) -> None:
    content = Mock(master=None)
    content.winfo_rooty.return_value = 200
    content.winfo_height.return_value = 1000
    viewport = Mock()
    viewport.winfo_rooty.return_value = 200
    viewport.winfo_height.return_value = 650
    button = Mock(master=content)
    button.winfo_rooty.return_value = 735
    button.winfo_height.return_value = 30
    button.focus_get.return_value = button
    content.focus_get.return_value = button

    reveal_focused_widget(content if ancestor_event else button, viewport, content)

    viewport.yview_moveto.assert_not_called()


@pytest.mark.parametrize(("top", "expected_fraction"), ((170, 0.17), (855, 0.235)))
def test_keyboard_focus_reveals_offscreen_setup_controls(top: int, expected_fraction: float) -> None:
    content = Mock(master=None)
    content.winfo_height.return_value = 1000
    viewport = Mock()
    viewport.winfo_rooty.return_value = 200
    viewport.winfo_height.return_value = 650
    viewport.canvasy.return_value = 200
    button = Mock(master=content)
    button.focus_get.return_value = button
    button.winfo_rooty.return_value = top
    button.winfo_height.return_value = 30

    reveal_focused_widget(button, viewport, content)

    viewport.yview_moveto.assert_called_once_with(expected_fraction)


class _Value:
    def __init__(self, value: str) -> None:
        self.value = value

    def get(self) -> str:
        return self.value

    def set(self, value: str) -> None:
        self.value = value


@pytest.mark.parametrize(
    ("message", "busy", "color"),
    (
        ("Final analysis completed (9/9); 0 failed record(s), 0 failed region(s)", False, "accent"),
        ("Final analysis completed (8/9); 1 failed record(s), 0 failed region(s)", False, "danger"),
        ("Final analysis completed (8/9); 0 failed record(s), 1 failed region(s)", False, "danger"),
        ("Final analysis completed (9/19); 10 failed record(s), 0 failed region(s)", False, "danger"),
        ("Final analysis failed (0/0); 0 failed record(s), 0 failed region(s)", False, "danger"),
        ("Report saved, recording failed: destination unavailable", False, "danger"),
        ("Final analysis completed (9/9); 0 failed record(s), 0 failed region(s)", True, "signal"),
        ("Cancelled", False, "signal"),
    ),
)
def test_status_colors_distinguish_success_counts_from_actual_failures(
    message: str, busy: bool, color: str,
) -> None:
    app = SersGuiApp.__new__(SersGuiApp)
    app.workflow_header = SimpleNamespace(stages=(), hint_label=Mock())
    app._is_busy = Mock(return_value=busy)
    app._workflow_stage_index = Mock(return_value=5)
    app._workflow_hint = Mock(return_value="Completed")
    app.controls = Mock()
    app.header = SimpleNamespace(status_label=Mock())
    app.footer = SimpleNamespace(status_dot=Mock())
    app.state = SimpleNamespace(
        last_result=None,
        status_var=_Value(message), analysis_type_var=_Value("nir"),
        workflow=SimpleNamespace(draft=SimpleNamespace(lifecycle="resolved")),
    )

    app._refresh_visual_state()

    app.header.status_label.configure.assert_called_once_with(background=COLORS[color])
    app.footer.status_dot.configure.assert_called_once_with(foreground=COLORS[color])
    assert app.state.status_var.get() == message


@pytest.mark.parametrize(
    ("category", "figure_name", "spot_supported"),
    (
        ("quality", "representative-fit", True),
        ("voltage", "global-fit-voltage-set", True),
        ("voltage", "spot-slope-small-multiples", True),
        ("voltage", "aggregate-slope-forest", False),
        ("evidence", "candidate-model-comparison", False),
    ),
)
def test_spot_selector_matches_selected_plot_scope(
    category: str, figure_name: str, spot_supported: bool,
) -> None:
    worker = Mock(request=Mock(return_value=8))
    view = _polling_visualization(worker)
    view._gallery_registry = Mock(
        spots=Mock(return_value=("spot-a", "spot-b")),
        voltages=Mock(return_value=(0.0, 0.5)),
        choices=Mock(return_value=((figure_name, "Selected plot"),)),
    )
    view._gallery_region_ids = {"Region 1": "region-1"}
    view.gallery_region_var = _Value("Region 1")
    view.gallery_spot_var = _Value("spot-a")
    view.gallery_voltage_var = _Value("All voltages")
    view.gallery_choice_var = _Value("Selected plot")
    view.gallery_representative_var = _Value("Representative")
    view.title_var = Mock()
    view._gallery_category = Mock(return_value=category)
    view._gallery_canvases = {category: Mock()}
    view._gallery_photos = {}

    view._gallery_selection_changed()

    selection = worker.request.call_args.args[0]
    assert selection.figure_name == figure_name
    assert selection.spot_id == ("spot-a" if spot_supported else None)
    assert view.gallery_spot_var.get() == ("spot-a" if spot_supported else "All spots")
    view.gallery_spot_combo.configure.assert_called_with(
        state="readonly" if spot_supported else "disabled",
    )


@pytest.mark.parametrize("case", ("ready", "cleared", "save_failure"))
def test_legacy_figure_output_retries_lock_and_preserves_cleanup(case: str) -> None:
    output = OutputWindow(Mock(), Mock())
    lock = Mock(acquire=Mock(side_effect=(False, True)))
    events: list[str] = []

    def savefig(buffer: io.BytesIO, **kwargs: object) -> None:
        assert lock.release.call_count == 0
        assert kwargs == {"format": "png", "dpi": 68, "bbox_inches": "tight"}
        events.append("save")
        if case == "save_failure":
            raise ValueError("Render failed")
        buffer.write(b"rendered-png")

    def close(_figure: object) -> None:
        assert lock.release.call_count == 0
        events.append("close")

    def show_png(title: str, png_bytes: bytes) -> None:
        assert lock.release.call_count == 1
        assert (title, png_bytes) == ("Processing dashboard", b"rendered-png")
        events.append("display")

    figure = Mock(savefig=Mock(side_effect=savefig))
    output.append_png_output = Mock(side_effect=show_png)
    with (
        patch("sers_local_gui.output_window.MATPLOTLIB_LOCK", lock),
        patch("matplotlib.pyplot.close", side_effect=close) as close_figure,
    ):
        output.append_figure_output("Processing dashboard", figure)
        figure.savefig.assert_not_called()
        close_figure.assert_not_called()
        output.append_png_output.assert_not_called()
        lock.release.assert_not_called()
        delay, retry, *args = output.root.after.call_args.args
        assert delay == 25
        if case == "cleared":
            output.clear_output()
        if case == "save_failure":
            with pytest.raises(ValueError, match="Render failed"):
                retry(*args)
        else:
            retry(*args)

    assert lock.acquire.call_count == 2
    lock.acquire.assert_called_with(blocking=False)
    lock.release.assert_called_once_with()
    close_figure.assert_called_once_with(figure)
    assert events == {
        "ready": ["save", "close", "display"],
        "cleared": ["close"],
        "save_failure": ["save", "close"],
    }[case]


def test_control_keys_preserve_noncontiguous_and_native_range_selection() -> None:
    result = subprocess.run(
        [sys.executable, "-"],
        input=dedent("""
            import tkinter as tk
            from types import SimpleNamespace
            from unittest.mock import Mock
            from sers_local_gui.frames import _listbox_control_key

            try:
                root = tk.Tk()
            except tk.TclError as error:
                print(error)
                raise SystemExit(77)
            root.withdraw()
            root.attributes("-alpha", 0.0)
            root.geometry("1x1+0+0")
            listbox = tk.Listbox(root, selectmode=tk.EXTENDED, exportselection=False)
            listbox.insert(0, *(f"P{index + 1}" for index in range(6)))
            listbox.pack()
            root.deiconify()
            root.update()
            try:
                listbox.tk.call("tk::ListboxBeginSelect", listbox._w, 0, 0)
                listbox.activate(0)
                changed = Mock()
                listbox.bind("<<ListboxSelect>>", changed)
                event = SimpleNamespace(widget=listbox, state=0x0004)
                for _ in range(3):
                    assert _listbox_control_key(event, 1) == "break"
                    assert listbox.curselection() == (0,)
                assert listbox.index(tk.ACTIVE) == 3
                changed.assert_not_called()
                assert _listbox_control_key(event) == "break"
                assert listbox.curselection() == (0, 3)
                changed.assert_called_once()
                _listbox_control_key(event, -1)
                assert listbox.curselection() == (0, 3)
                assert listbox.index(tk.ACTIVE) == 2
                _listbox_control_key(event, 1)
                _listbox_control_key(event)
                assert listbox.curselection() == (0,)
                _listbox_control_key(event)
                listbox.tk.call("tk::ListboxExtendUpDown", listbox._w, 1)
                assert listbox.curselection() == (0, 3, 4)
                listbox.tk.call("tk::ListboxExtendUpDown", listbox._w, -1)
                assert listbox.curselection() == (0, 3)
                listbox.tk.call("tk::ListboxUpDown", listbox._w, 1)
                assert listbox.curselection() == (4,)
                listbox.tk.call("tk::ListboxExtendUpDown", listbox._w, 1)
                assert listbox.curselection() == (4, 5)
                shifted = SimpleNamespace(widget=listbox, state=0x0005)
                assert _listbox_control_key(shifted, -1) is None
                assert listbox.curselection() == (4, 5)
            finally:
                root.destroy()
        """),
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode == 77:
        pytest.skip(f"Tk display unavailable: {result.stdout}")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("width", "height"), ((1040, 900), (1160, 900)))
def test_real_tk_intake_and_source_qc_render_at_supported_viewports(
    width: int,
    height: int,
) -> None:
    """A fresh interpreter builds the real console and drives the new intake surface."""
    result = subprocess.run(
        [sys.executable, "-"],
        input=dedent(f"""
            import shutil
            import tempfile
            import tkinter as tk
            from pathlib import Path
            from types import SimpleNamespace

            from sers_core.general_sers_source import capture_publication_source_snapshot
            from sers_core.io import load_spectral_data
            from sers_core.nir_publication_conditions import parse_acquisition_settings
            from sers_local_gui.app import SersGuiApp
            from sers_local_gui.state import build_source_quality_snapshot

            WIDTH, HEIGHT = {width}, {height}

            def spectrum(offset, laser_power):
                rows = "\\n".join(
                    f"{{2200.0 + index * 10.0:.1f}}\\t{{100.0 + offset + index:.1f}}"
                    for index in range(6)
                )
                return (
                    "Date and Time:   Mon Jan 06 10:00:00 2026\\n"
                    "Exposure Time: 5\\n"
                    "Accumulations: 3\\n"
                    f"Laser Power: {{laser_power}}\\n"
                    + rows + "\\n"
                )

            workspace = Path(tempfile.mkdtemp(prefix="sers-p0b-qc-"))
            try:
                cohort = workspace / "cohort"
                cohort.mkdir()
                (cohort / "alpha.asc").write_text(spectrum(0.0, 10), encoding="utf-8")
                (cohort / "beta.asc").write_text(spectrum(4.0, 12), encoding="utf-8")
                (cohort / "broken.asc").write_text("2200.0\\n", encoding="utf-8")
                root = tk.Tk()
                core = SimpleNamespace(
                    DEFAULT_DATA_ROOT=workspace,
                    GUI_RECOVERY_PATH=workspace / "no-recovery.json",
                )
                app = SersGuiApp(core, root)
                try:
                    sized = tk.BooleanVar(root, False)
                    timed_out = []

                    def configured(event):
                        if (
                            event.widget is root
                            and event.width == WIDTH
                            and event.height == HEIGHT
                        ):
                            sized.set(True)

                    root.bind("<Configure>", configured, add="+")
                    guard = root.after(
                        10000, lambda: (timed_out.append(True), sized.set(True))
                    )
                    root.geometry(f"{{WIDTH}}x{{HEIGHT}}")
                    root.wait_variable(sized)
                    root.after_cancel(guard)
                    assert not timed_out, "viewport never reached the requested size"
                    root.update_idletasks()

                    options = app.options
                    assert options.intake_frame.winfo_ismapped() == 0
                    assert app.preprocessing_numbers_frame.winfo_ismapped() == 0
                    app.state.workflow.despike_max_width_var.set("6.0")

                    app.state.ui_mode_var.set("advanced")
                    root.update()
                    assert options.intake_frame.winfo_ismapped() == 1
                    assert options.profile_import_button.winfo_ismapped() == 1
                    assert options.plan_import_button.winfo_ismapped() == 1
                    assert app.preprocessing_numbers_frame.winfo_ismapped() == 1
                    assert app.state.workflow.despike_max_width_var.get() == "6.0"
                    assert options.profile_import_button in app._focus_order
                    assert options.plan_import_button in app._focus_order
                    entry = app.preprocessing_number_entries["despike_max_width_cm1"]
                    assert entry in app._focus_order
                    assert entry.winfo_ismapped() == 1

                    options.workspace_notebook.select(options.source_qc_host)
                    root.update()
                    admission = load_spectral_data(str(cohort))
                    snapshot = capture_publication_source_snapshot(admission)
                    settings = [
                        (entry_item.filepath, parse_acquisition_settings(Path(entry_item.filepath)))
                        for entry_item in admission.loaded
                    ]
                    app.state.workflow.source_quality = build_source_quality_snapshot(
                        snapshot,
                        settings,
                        generation=app.state.workflow.generation,
                        base_dir=str(cohort),
                    )
                    app._refresh_workflow_controls()
                    root.update()

                    rows = tuple(options.source_admission_listbox.get(0, "end"))
                    assert len(rows) == 3, rows
                    assert sum(row.startswith("[SKIPPED]") for row in rows) == 1, rows
                    assert sum(row.startswith("[ADMITTED]") for row in rows) == 2, rows
                    labels = options.source_condition_labels
                    assert len(labels) == 7
                    assert labels["exposure_time"].cget("text") == "5 s"
                    assert labels["grating"].cget("text") == "not recorded"
                    assert "10 mW" in labels["laser_power"].cget("text")
                    assert options.source_missing_label.cget("text").strip() != ""
                    assert app.state.workflow.source_qc_summary_var.get().strip() != ""
                    root.update_idletasks()
                finally:
                    app.shutdown()
            finally:
                shutil.rmtree(workspace, ignore_errors=True)
            print("OK")
        """),
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_real_tk_source_qc_exposes_the_whole_skip_reason_horizontally() -> None:
    """A skipped file's exact reason stays readable instead of being clipped away."""
    result = subprocess.run(
        [sys.executable, "-"],
        input=dedent("""
            import shutil
            import tempfile
            import tkinter as tk
            from pathlib import Path
            from types import SimpleNamespace

            from sers_core.general_sers_source import capture_publication_source_snapshot
            from sers_core.io import load_spectral_data
            from sers_local_gui.app import SersGuiApp
            from sers_local_gui.state import build_source_quality_snapshot

            def spectrum():
                rows = "\\n".join(
                    f"{2200.0 + index * 10.0:.1f}\\t{100.0 + index:.1f}"
                    for index in range(6)
                )
                return (
                    "Date and Time:   Mon Jan 06 10:00:00 2026\\n"
                    "Exposure Time: 5\\n"
                    "Accumulations: 3\\n"
                    + rows + "\\n"
                )

            workspace = Path(tempfile.mkdtemp(prefix="sers-p0b-xscroll-"))
            try:
                cohort = workspace / "cohort"
                cohort.mkdir()
                (cohort / "alpha.asc").write_text(spectrum(), encoding="utf-8")
                (cohort / "unreadable-instrument-export.asc").write_text(
                    "2200.0\\n", encoding="utf-8"
                )
                root = tk.Tk()
                core = SimpleNamespace(
                    DEFAULT_DATA_ROOT=workspace,
                    GUI_RECOVERY_PATH=workspace / "no-recovery.json",
                )
                app = SersGuiApp(core, root)
                try:
                    root.geometry("1040x900")
                    root.update()
                    options = app.options
                    options.workspace_notebook.select(options.source_qc_host)
                    admission = load_spectral_data(str(cohort))
                    app.state.workflow.source_quality = build_source_quality_snapshot(
                        capture_publication_source_snapshot(admission),
                        (),
                        generation=app.state.workflow.generation,
                        base_dir=str(cohort),
                    )
                    app._refresh_workflow_controls()
                    root.update()

                    listbox = options.source_admission_listbox
                    scrollbar = options.source_admission_xscroll
                    rows = tuple(listbox.get(0, "end"))
                    skipped = [row for row in rows if row.startswith("[SKIPPED]")]
                    assert len(skipped) == 1, rows
                    assert "unreadable-instrument-export.asc" in skipped[0]

                    assert scrollbar.winfo_ismapped() == 1
                    assert listbox.cget("xscrollcommand") != ""
                    first, last = listbox.xview()
                    assert first == 0.0
                    assert last < 1.0, (first, last)

                    listbox.xview_moveto(1.0)
                    root.update_idletasks()
                    assert listbox.xview()[1] == 1.0
                    assert scrollbar.get()[1] == 1.0
                finally:
                    app.shutdown()
            finally:
                shutil.rmtree(workspace, ignore_errors=True)
            print("OK")
        """),
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_real_tk_raw_spot_combination_opens_on_demand_and_keeps_every_control() -> None:
    """The secondary spot task must not spend the control column's height by default.

    Expanded it asks for more room than the whole scrolling control column has,
    which is what squeezes the candidate list the staged workflow depends on.
    """
    result = subprocess.run(
        [sys.executable, "-"],
        input=dedent("""
            import tkinter as tk

            import matplotlib
            matplotlib.use("Agg", force=True)

            import sers_core as core
            from sers_local_gui.app import SersGuiApp

            try:
                root = tk.Tk()
            except tk.TclError as error:
                print(error)
                raise SystemExit(77)
            try:
                root.geometry("1160x900+0+0")
                app = SersGuiApp(core, root)
                root.update_idletasks()
                root.update()

                body = app.options.spot_body
                toggle = app.options.spot_toggle_button

                # Collapsed by default, and the toggle says what it will open.
                assert not body.winfo_manager(), "raw spot combination must start collapsed"
                assert toggle.cget("text") == "Raw spot combination"

                # A committed combination is an analysis input, so its state must
                # stay readable while the editor is closed.
                assert app.options.spot_status_label.winfo_ismapped()

                def column_height():
                    widget = app.controls.candidate_listbox
                    chain = []
                    while widget is not None and widget is not root:
                        chain.append(widget)
                        widget = widget.master
                    return chain[5].winfo_height()

                collapsed_height = column_height()

                toggle.invoke()
                root.update_idletasks()
                root.update()
                assert body.winfo_manager(), "toggle must reveal the spot controls"
                assert toggle.cget("text") == "Hide raw spot combination"

                # Every control the task needs is still there once opened.
                assert app.options.spot_listbox.winfo_ismapped()
                assert app.options.spot_cohort_combo.winfo_ismapped()
                for control in app.options.spot_controls:
                    assert control.winfo_exists()

                expanded_height = column_height()
                assert expanded_height > collapsed_height, (
                    collapsed_height, expanded_height,
                )

                toggle.invoke()
                root.update_idletasks()
                assert not body.winfo_manager(), "toggle must close it again"
                assert toggle.cget("text") == "Raw spot combination"
            finally:
                root.destroy()
        """),
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode == 77:
        pytest.skip(f"Tk display unavailable: {result.stdout}")
    assert result.returncode == 0, result.stdout + result.stderr
