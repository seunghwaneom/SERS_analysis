from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
import subprocess
import sys
import tkinter as tk


def test_declined_peak_profile_change_restores_previous_control_level() -> None:
    from types import SimpleNamespace

    from sers_local_gui.app import SersGuiApp

    app = object.__new__(SersGuiApp)
    app.state = SimpleNamespace(ui_mode_var=tk.StringVar(tk.Tcl(), "advanced"))
    app._last_mode = "basic"
    app._is_cc_mode = lambda: False
    app._confirm_reset = lambda action: False

    app._on_mode_changed()

    assert app.state.ui_mode_var.get() == "basic"
    assert app._last_mode == "basic"


def test_compact_cc_workspace_and_workflow_guards(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from tests.test_cc_ui_workflow import _native_cc_workspace; "
                "_native_cc_workspace(Path(sys.argv[1]))"
            ),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _native_cc_workspace(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from tests.test_cc_gui_integration import _record, _selected_peak_draft
    from sers_core.spot_combination import spot_record_id
    from sers_local_gui.app import SersGuiApp
    from sers_local_gui.cc_comparison import CCExportOutcome

    root = tk.Tk()
    app = SersGuiApp(
        SimpleNamespace(
            DEFAULT_DATA_ROOT=tmp_path,
            GUI_RECOVERY_PATH=tmp_path / "recovery.json",
        ),
        root,
    )
    try:
        records = tuple(
            _record(tmp_path / f"{voltage:+g}V.asc", voltage, suffix=index)
            for index, voltage in enumerate((-0.4, 0.0, 0.4))
        )
        app.state.workflow.draft = _selected_peak_draft()
        app._publish_spot_catalogue(records)
        app.state.workflow.pending_spot_ids = {spot_record_id(records[0])}
        app._refresh_spot_list()
        app.analysis_mode_var.set("cc")
        app.cc_instrument_sigma_var.set("1.25")
        app.cc_noise_sigma_var.set("2.5")
        root.update_idletasks()

        assert app.options.cc_normal_body.winfo_ismapped()
        assert not app.options.cc_peak_editor.winfo_ismapped()
        assert not app.options.setup_canvas.winfo_ismapped()
        assert str(app.options.cc_spot_combo.cget("state")) == "readonly"
        assert app.options.cc_spot_combo.master is app.options.cc_raw_frame
        assert app.controls.cc_roles_frame.master is app.options.cc_normal_body
        assert app.controls.run_button.master is app.options.cc_action_strip
        assert app.controls.cancel_button.master is app.options.cc_action_strip
        assert not app.options.cc_policy_frame.winfo_ismapped()
        policy = app.cc_advanced_settings_var.get()

        choices = tuple(app.controls.cc_role_combos["lower_cc"].cget("values"))
        assert choices == (
            "P1 - 2205.0 cm^-1",
            "P2 - 2260.0 cm^-1",
            "P3 - 2270.0 cm^-1",
        )
        app.cc_role_display_vars["lower_cc"].set(choices[0])
        app.controls.cc_role_combos["lower_cc"].event_generate("<<ComboboxSelected>>")
        root.update_idletasks()
        assert app.cc_role_vars["lower_cc"].get() == "peak-1"

        assert app.cc_raw_error_var.get() == ""
        assert app.cc_role_error_var.get()
        assert app.cc_settings_error_var.get()
        assert str(app.controls.run_button.cget("state")) == "disabled"
        for role, display in zip(
            ("lower_cc", "upper_cc", "cn_nuisance"), choices, strict=True
        ):
            app.cc_role_display_vars[role].set(display)
            app.controls.cc_role_combos[role].event_generate("<<ComboboxSelected>>")
        root.update_idletasks()
        assert tuple(app.cc_role_vars[role].get() for role in app.cc_role_vars) == (
            "peak-1", "peak-2", "peak-3",
        )
        assert str(app.controls.run_button.cget("state")) == "normal"

        current_revision = app.cc_comparison_view.input_revision
        app.cc_comparison_view.result = object()
        app.cc_comparison_view._request = SimpleNamespace(input_revision=current_revision)
        app.cc_comparison_view.report_path = tmp_path / "current-report"
        app.cc_noise_sigma_var.set("2.75")
        root.update_idletasks()
        assert app.cc_comparison_view.input_revision > current_revision
        assert app.cc_comparison_view.result is None
        assert app.cc_comparison_view.report_path is None
        assert not app.cc_comparison_view.present_export(
            CCExportOutcome(current_revision, tmp_path / "stale-report")
        )

        app.state.ui_mode_var.set("advanced")
        root.update_idletasks()
        assert app.cc_advanced_settings_var.get() == policy
        assert app.options.cc_policy_toggle_button.winfo_ismapped()
        assert not app.options.cc_policy_frame.winfo_ismapped()
        app.options.cc_policy_toggle_button.invoke()
        root.update_idletasks()
        assert app.options.cc_policy_frame.winfo_ismapped()

        app.options.cc_edit_peaks_button.invoke()
        root.update_idletasks()
        assert not app.options.cc_normal_body.winfo_ismapped()
        assert app.options.cc_peak_editor.winfo_ismapped()
        app.options.cc_return_button.invoke()
        root.update_idletasks()
        assert app.options.cc_normal_body.winfo_ismapped()
        assert not app.options.cc_peak_editor.winfo_ismapped()

        peak_result = object()
        cc_result = object()
        revision = app.cc_comparison_view.input_revision
        request = SimpleNamespace(input_revision=revision)
        app.state.last_result = peak_result
        app.state.workflow.last_result = peak_result
        app.cc_comparison_view.result = cc_result
        app.cc_comparison_view._request = request
        for mode in ("peak", "cc"):
            app.analysis_mode_var.set(mode)
            root.update_idletasks()
        assert app.state.last_result is peak_result
        assert app.state.workflow.last_result is peak_result
        assert app.cc_comparison_view.result is cc_result
        assert app.cc_comparison_view._request is request
        assert app.cc_comparison_view.input_revision == revision

        app.cc_comparison_view.begin_export()
        app.state.running = True
        app._active_generation = app.state.workflow.generation
        app.events.put((
            "success", app.state.workflow.generation,
            CCExportOutcome(revision, tmp_path / "report" / "index.html"),
        ))
        app._drain()
        assert not app._is_busy()
        assert app.output.window is None
        assert app.cc_comparison_view.result is cc_result

        app.state.ui_mode_var.set("basic")
        for width, height in ((1040, 900), (1440, 1050)):
            root.geometry(f"{width}x{height}")
            root.update()
            bottom = root.winfo_rooty() + root.winfo_height()
            for name, widget in (
                ("raw", app.options.cc_raw_frame),
                ("confirmed", app.options.cc_confirmed_frame),
                ("roles", app.controls.cc_roles_frame),
                ("settings", app.options.cc_settings_frame),
                ("actions", app.options.cc_action_strip),
                ("run", app.controls.run_button),
                ("export", app.controls.export_button),
                ("cancel", app.controls.cancel_button),
            ):
                assert widget.winfo_viewable(), name
                assert widget.winfo_rooty() + widget.winfo_height() <= bottom, (name, widget.winfo_rooty(), widget.winfo_height(), bottom)
            strip = app.options.cc_action_strip
            left = strip.winfo_rootx()
            right = left + strip.winfo_width()
            for button in (
                app.controls.discover_button,
                app.controls.select_button,
                app.controls.run_button,
                app.controls.export_button,
                app.controls.cancel_button,
            ):
                assert left <= button.winfo_rootx()
                assert button.winfo_rootx() + button.winfo_width() <= right
            for widget in (
                app.options.cc_normal_body,
                app.options.workspace_notebook,
                app.options.cc_input_summary_label,
                *app.controls.cc_role_combos.values(),
                app.options.cc_instrument_sigma_entry,
                app.options.cc_noise_sigma_entry,
            ):
                assert widget.winfo_rooty() + widget.winfo_height() <= strip.winfo_rooty()
            assert all(button.winfo_viewable() for button in app.options.mode_buttons)
            normal_controls = (
                app.paths.source_entry,
                app.paths.browse_button,
                *app.options.analysis_type_buttons,
                *app.options.analysis_mode_buttons,
                *app.options.mode_buttons,
                *app.options.cc_raw_frame.winfo_children(),
                app.options.cc_confirmed_label,
                app.options.cc_edit_peaks_button,
                *app.controls.cc_role_combos.values(),
                app.options.cc_instrument_sigma_entry,
                app.options.cc_noise_sigma_entry,
                app.options.cc_input_summary_label,
                app.controls.discover_button,
                app.controls.select_button,
                app.controls.run_button,
                app.controls.export_button,
                app.controls.cancel_button,
                app.footer.frame,
            )
            for widget in normal_controls:
                if widget is app.options.cc_raw_error_label and not app.cc_raw_error_var.get():
                    continue
                assert widget.winfo_viewable(), str(widget)
                x, y = widget.winfo_rootx(), widget.winfo_rooty()
                w, h = widget.winfo_width(), widget.winfo_height()
                ancestor = widget.master
                while ancestor is not None:
                    if ancestor is root or isinstance(ancestor, tk.Canvas):
                        assert ancestor.winfo_rootx() <= x
                        assert ancestor.winfo_rooty() <= y
                        assert x + w <= ancestor.winfo_rootx() + ancestor.winfo_width()
                        assert y + h <= ancestor.winfo_rooty() + ancestor.winfo_height()
                    ancestor = ancestor.master

        box = app.options.cc_peak_listbox
        box.selection_set(0, tk.END)
        box.event_generate("<<ListboxSelect>>")
        root.update_idletasks()
        assert app.cc_role_vars["cn_nuisance"].get() == ""
        request = app._build_cc_run_request()
        assert len(request.peaks.roles) == 3
        assert all(role.key != "cn_nuisance" for role in request.peaks.roles)
        assert request.settings.cc_center_constraint_policy == "ordered"
        assert len(request.settings.center_bounds_cm1) == 3
        revision = app.cc_comparison_view.input_revision
        box.selection_clear(2)
        box.event_generate("<<ListboxSelect>>")
        root.update_idletasks()
        assert len(app._build_cc_run_request().peaks.roles) == 2
        assert app.cc_comparison_view.input_revision > revision

        app.state.running = True
        app._update_buttons()
        assert str(box.cget("state")) == "disabled"
        cohort_busy_state = str(app.options.cc_cohort_combo.cget("state"))
        load_button = next(
            widget for widget in app.options.cc_raw_frame.winfo_children()
            if widget.winfo_class() == "TButton"
        )
        load_busy_state = str(load_button.cget("state"))
        app.state.running = False
        app._update_buttons()
        assert cohort_busy_state == "disabled"
        assert load_busy_state == "disabled"

        app.analysis_mode_var.set("peak")
        root.update()
        for button in (
            app.controls.assess_button,
            app.controls.refit_button,
            app.controls.widen_button,
            app.controls.decide_button,
            app.controls.run_button,
            app.controls.cancel_button,
        ):
            assert button.winfo_viewable()
        assert app.controls.select_button.cget("text").startswith("2")
        app.cc_comparison_view.running = True
        app.cc_comparison_view.operation = "comparison"
        app.cc_comparison_view.finish_operation(CancelledError())
        assert (
            app.cc_comparison_view.status_var.get()
            == app.cc_comparison_view.result_status_var.get()
        )
    finally:
        app.shutdown()
