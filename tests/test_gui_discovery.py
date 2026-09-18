from __future__ import annotations

from dataclasses import fields, replace
from queue import SimpleQueue
from threading import Event, Thread, get_ident
from types import SimpleNamespace
import tkinter as tk

import pytest

from sers_core.types import AnalysisResult
from sers_local_gui import app as app_module
from sers_local_gui.app import AnalysisController, SersGuiApp, _WorkerCompletion
from sers_local_gui.state import create_gui_state


class _Root:
    def __init__(self):
        self.callbacks = []
        self.destroyed = False

    def after(self, _delay, callback):
        self.callbacks.append(callback)

    def destroy(self):
        self.destroyed = True


def _app(source):
    app = SersGuiApp.__new__(SersGuiApp)
    app.state = create_gui_state(tk.Tcl(), str(source))
    app.state.base_dir_var.set(str(source))
    app.root = _Root()
    app.events = SimpleQueue()
    app.cancel_event = Event()
    app.active_thread = None
    app.controller = AnalysisController(app)
    app._update_buttons = lambda: None
    app._refresh_workflow_controls = lambda: None
    app.output = SimpleNamespace(append_output_now=lambda _text: None)
    app._persist_recovery_snapshot = lambda: None
    return app


def _result(draft):
    return AnalysisResult(records=(), raw_records=(), draft=draft, plan=None,
                          region_results=(), diagnostics={})


@pytest.mark.parametrize("action", ("discover", "assess", "load_spots"))
def test_worker_uses_main_thread_snapshot_and_commits_only_when_drained(
    action, monkeypatch, tmp_path,
):
    app = _app(tmp_path)
    owner = get_ident()
    for state in (app.state, app.state.workflow):
        for item in fields(state):
            variable = getattr(state, item.name)
            if not isinstance(variable, tk.Variable):
                continue
            original_get = variable.get

            def get(original_get=original_get):
                assert get_ident() == owner, "Tk input read outside its owner thread"
                return original_get()

            monkeypatch.setattr(variable, "get", get)
    entered, release = Event(), Event()
    captured = []
    draft = app.state.workflow.draft

    def load(source, **_kwargs):
        captured.append(source)
        entered.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(app_module, "load_spectral_data", load)
    monkeypatch.setattr(app_module, "run_analysis_on_records",
                        lambda records, config, plan, **kwargs: _result(plan))
    getattr(app, action)()
    worker = app.active_thread
    try:
        assert entered.wait(5)
        app.state.base_dir_var.set(str(tmp_path / "changed"))
        app.state.plot_scope_var.set("extended")
        app.state.workflow.draft = replace(draft, lifecycle="needs_baseline_review")
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        assert captured == [str(tmp_path)]
        assert app.state.last_result is None
        assert app.state.last_config is None
        assert app.state.workflow.source_quality is None
        app._drain()
        if action != "load_spots":
            assert app.state.last_result.draft is draft
            assert app.state.last_config.base_dir == str(tmp_path)
            assert app.state.last_config.plot_scope != "extended"
        else:
            assert app.state.workflow.spot_records == ()
        assert not app.state.running
    finally:
        release.set()
        worker.join(5)


@pytest.mark.parametrize("failure_stage", ("controller", "gallery"))
def test_failed_publish_restores_result_config_and_controller_state(
    failure_stage, monkeypatch, tmp_path,
):
    app = _app(tmp_path)
    workflow = app.state.workflow
    previous_draft = workflow.draft
    previous_result = _result(previous_draft)
    previous_config = app._config()
    previous_export = object()
    workflow.selected_candidate_ids.add("kept")
    workflow.merged_candidate_groups.append(("kept", "other"))
    workflow.last_result = previous_result
    app.state.last_result = previous_result
    app.state.last_config = previous_config
    app.state.last_export = previous_export
    errors = []
    monkeypatch.setattr(app_module.messagebox, "showerror", lambda *args: errors.append(args))
    updated = _result(replace(previous_draft, lifecycle="discovered"))
    if failure_stage == "gallery":
        updated.plan = object()
    original_publish = app.controller.publish

    def publish(value):
        original_publish(value)
        if failure_stage == "controller":
            raise RuntimeError("injected controller failure")

    def gallery(*_args, **_kwargs):
        raise RuntimeError("injected gallery failure")

    app.controller.publish = publish
    app._publish_final_plot_gallery = gallery
    app.events.put(("success", workflow.generation, _WorkerCompletion(
        updated, replace(previous_config, plot_scope="extended"), source_quality=object(),
    )))
    app._drain()
    assert errors
    assert app.state.last_result is previous_result
    assert app.state.last_config is previous_config
    assert app.state.last_export is previous_export
    assert workflow.last_result is previous_result
    assert workflow.draft is previous_draft
    assert workflow.last_valid_draft is previous_draft
    assert workflow.selected_candidate_ids == {"kept"}
    assert workflow.merged_candidate_groups == [("kept", "other")]
    assert workflow.source_quality is None


def test_stale_completion_does_not_commit_metadata_and_closes_figures(monkeypatch, tmp_path):
    from matplotlib import pyplot as plt

    app = _app(tmp_path)
    old = _result(app.state.workflow.draft)
    app.state.last_result = old
    config = app._config()
    app.state.last_config = config
    figure = plt.figure()
    result = _result(app.state.workflow.draft)
    result.gallery_result = SimpleNamespace(figures={"plot": figure})
    app.events.put(("success", app.state.workflow.generation - 1, _WorkerCompletion(
        result, replace(config, plot_scope="extended"), source_quality=object(),
    )))
    app._drain()
    assert app.state.last_result is old
    assert app.state.last_config is config
    assert app.state.workflow.source_quality is None
    assert not plt.fignum_exists(figure.number)


def test_shutdown_keeps_tk_and_views_alive_until_worker_exits(tmp_path):
    from matplotlib import pyplot as plt

    app = _app(tmp_path)
    entered, release = Event(), Event()
    closed = []
    app.analysis_visualization = SimpleNamespace(close=lambda: closed.append(get_ident()))
    owner = get_ident()
    figure = plt.figure()
    result = _result(app.state.workflow.draft)
    result.gallery_result = SimpleNamespace(figures={"plot": figure})

    def work():
        entered.set()
        assert release.wait(5)
        app.events.put(("success", 0, _WorkerCompletion(result, source_quality=object())))

    worker = app.active_thread = Thread(target=work)
    worker.start()
    try:
        assert entered.wait(5)
        app.shutdown()
        assert app.cancel_event.is_set()
        assert worker.is_alive()
        assert not app.root.destroyed
        assert closed == []
        assert app.root.callbacks
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        app.root.callbacks.pop(0)()
        assert app.root.destroyed
        assert closed == [owner]
        assert app.active_thread is None
        assert app.events.empty()
        assert app.state.last_result is None
        assert app.state.workflow.source_quality is None
        assert not plt.fignum_exists(figure.number)
        app.shutdown()
        assert closed == [owner]
    finally:
        release.set()
        worker.join(5)
        plt.close(figure)


def test_shutdown_discards_queued_publication_package_figures(tmp_path):
    from matplotlib import pyplot as plt

    app = _app(tmp_path)
    figure = plt.figure()
    result = _result(app.state.workflow.draft)
    result.gallery_result = SimpleNamespace(figures={"plot": figure})
    app.events.put(("success", 0, ("publication_export", SimpleNamespace(result=result))))
    app.shutdown()
    assert app.root.destroyed
    assert app.state.last_export is None
    assert not plt.fignum_exists(figure.number)


def test_worker_failure_after_fitting_returns_figures_for_main_thread_cleanup(monkeypatch, tmp_path):
    from matplotlib import pyplot as plt

    app = _app(tmp_path)
    result = _result(app.state.workflow.draft)
    result.plan = object()
    figure = plt.figure()
    result.gallery_result = SimpleNamespace(figures={"plot": figure})
    quality = SimpleNamespace(source_snapshot=object())
    app._load_current_spectral_records = lambda config, **kwargs: ([], quality)
    monkeypatch.setattr(app_module, "run_analysis_on_records", lambda *args, **kwargs: result)

    def fail(*_args, **_kwargs):
        raise IndexError("unexpected evidence failure")

    monkeypatch.setattr(app_module, "build_general_sers_publication_evidence", fail)
    errors = []
    monkeypatch.setattr(app_module.messagebox, "showerror", lambda *args: errors.append(args))
    app._start("final", app._plan_operation(app.state.workflow.draft))
    worker = app.active_thread
    worker.join(5)
    try:
        assert not worker.is_alive()
        assert plt.fignum_exists(figure.number)
        app._drain()
        assert errors and "unexpected evidence failure" in errors[0][1]
        assert not plt.fignum_exists(figure.number)
        assert app.state.last_result is None
        assert app.state.last_config is None
    finally:
        plt.close(figure)
