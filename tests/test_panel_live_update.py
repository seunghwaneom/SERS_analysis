"""Live presentation patches keep published analyses and other windows intact."""
from pathlib import Path
import shutil
import sys
from unittest.mock import Mock

import panel as pn
import pytest

from sers_core import plotting, session_workflow
from sers_panel.app import build_app
from sers_panel import live_update
from test_comparison_plotting import _overview_fixture, _overview_snapshot
from test_plot_quality_rendering import scientific_result


@pytest.fixture
def view():
    app = build_app()
    yield app
    app.live_update.close()
    app.comparison_intake.close()
    app.comparison.state.close()
    app.session.close()


@pytest.fixture
def patch_root(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for name in live_update.VIEW_MODULES:
        relative = Path(name.replace(".", "/") + ".py")
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
    original = live_update.PresentationCode
    monkeypatch.setattr(live_update, "PresentationCode", lambda: original(tmp_path))
    return tmp_path


def patch_file(root, path, before, after):
    source = root / path
    text = source.read_text(encoding="utf-8")
    assert before in text
    source.write_text(text.replace(before, after), encoding="utf-8")


def test_retained_server_compiles_only_its_own_view_modules(monkeypatch):
    retained = live_update.VIEW_MODULES - {"sers_panel.cn_local_plot_view"}
    monkeypatch.setattr(live_update, "VIEW_MODULES", retained)
    code = live_update.PresentationCode()
    try:
        assert set(code.sources) == retained
    finally:
        code.close()


def test_button_applies_disk_patch_and_preserves_inputs_and_other_window(view, patch_root):
    other = build_app()
    try:
        source = view.sections["source"].form
        source._value = {key: widget.value for key, widget in source.widgets.items()}
        source.widgets["source"].value = "unsubmitted-folder-edit"
        submitted = source.value
        workflow = view.session.workflow
        patch_file(patch_root, "sers_panel/console_shell.py", "SERS Lab Console</div>", "PATCH APPLIED</div>")
        view.shell.update_button.clicks += 1
        assert "PATCH APPLIED" in view.shell.header.object
        assert "PATCH APPLIED" not in other.shell.header.object
        assert view.session.workflow is workflow
        assert view.sections["source"].form.value == submitted
        assert view.sections["source"].form.widgets["source"].value == "unsubmitted-folder-edit"
        assert not view.shell.update_button.disabled
    finally:
        other.live_update.close()
        other.comparison_intake.close()
        other.comparison.state.close()
        other.session.close()


def test_unsaved_single_result_retained_without_analysis_or_reset(view, monkeypatch):
    result = scientific_result()
    workflow = view.session.workflow
    workflow._state.result = result
    view.session.refresh(force=True)
    before = _overview_snapshot(result)
    assert not view.session.confirm_discard(("reset",), view.shell.reset_discard_notice)
    for name in ("reset", "run_final", "load_native_records", "configure"):
        monkeypatch.setattr(workflow, name, Mock(side_effect=AssertionError("must not run analysis")))
    assert view.live_update.apply()
    assert workflow.result is result
    assert _overview_snapshot(result) == before
    assert view.session.unsaved_result_lanes == ("a_result",)
    assert view.sections["results"].preview.object.startswith("<img")
    assert not view.session.confirm_discard(("reset",), view.shell.reset_discard_notice)


def test_comparison_and_graph_patch_preserve_results_selections_and_step(view, patch_root, monkeypatch):
    stored, results = _overview_fixture(3)
    state = view.comparison.state
    state.stored, state.request = stored, stored.request
    before = _overview_snapshot(stored)
    view.comparison_intake.mode.value = "multiple"
    state._notify()
    view.navigator.show("potential")
    view.comparison.dataset_checks.value = [stored.request.cohorts[1].cohort_id]
    view.comparison.show_spots.value = True
    view.comparison.dataset_positions["dataset-2"].value = 1
    chosen = list(view.comparison.dataset_checks.value)
    monkeypatch.setattr(state, "run", Mock(side_effect=AssertionError("must not refit")))
    patch_file(patch_root, "sers_panel/sections/comparison.py", "Comparison summary", "Patched summary")
    previous_plot = view.comparison.overview.objects[1].object
    path = patch_root / "sers_core/comparison_plotting.py"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('\n_original_panel = build_dataset_comparison_panel\n'
                     'def build_dataset_comparison_panel(*args, **kwargs):\n'
                     '    figure, rows = _original_panel(*args, **kwargs)\n'
                     '    figure.suptitle("LIVE GRAPH PATCH")\n'
                     '    return figure, rows\n')
    original_plot_module = sys.modules["sers_core.comparison_plotting"]
    assert view.live_update.apply(), view.shell.update_notice.object
    assert view.comparison.state is state and state.stored is stored
    assert _overview_snapshot(stored) == before
    assert all(state.folder_results[key] is value for key, value in results.items())
    assert view.navigator.current == "potential"
    assert view.comparison.dataset_checks.value == chosen
    assert view.comparison.show_spots.value is True
    assert view.comparison._dataset_order() == ("dataset-2", "dataset-0", "dataset-1")
    assert "Patched summary" in view.comparison.summary.object
    code = view.live_update.code
    assert view.comparison.overview.objects[1].object != previous_plot
    assert "LIVE GRAPH PATCH" in code.load("sers_core.comparison_plotting").build_dataset_comparison_panel.__code__.co_consts
    assert sys.modules["sers_core.comparison_plotting"] is original_plot_module
    assert code.load("sers_core.plotting").MATPLOTLIB_LOCK is plotting.MATPLOTLIB_LOCK
    assert code.load("sers_core.session_workflow") is session_workflow


def test_update_with_older_core_keeps_comparison_results(view, monkeypatch):
    from sers_core import multicohort

    stored, _ = _overview_fixture(2)
    state = view.comparison.state
    state.stored, state.request = stored, stored.request
    view.comparison_intake.mode.value = "multiple"
    state._notify()
    view.navigator.show("potential")
    view.comparison.dataset_checks.value = [stored.request.cohorts[1].cohort_id]
    selected = list(view.comparison.dataset_checks.value)
    before = _overview_snapshot(stored)
    runner = multicohort.run_comparison
    monkeypatch.setattr(state, "run", Mock(side_effect=AssertionError("must not refit")))
    # A long-running server keeps its original engine module after a UI patch.
    monkeypatch.delattr(multicohort, "comparison_worker_count")

    assert view.live_update.apply(), view.shell.update_notice.object
    assert view.comparison.state is state and state.stored is stored
    assert _overview_snapshot(stored) == before
    assert view.comparison.dataset_checks.value == selected
    assert view.navigator.current == "potential"
    assert not view.comparison.workers.visible
    assert view.comparison.overview.objects
    assert multicohort.run_comparison is runner
    assert not hasattr(multicohort, "comparison_worker_count")


def test_legacy_reverse_toggle_migrates_to_dataset_positions(view):
    stored, _ = _overview_fixture(3)
    state = view.comparison.state
    state.stored, state.request = stored, stored.request
    state._notify()
    # Simulate the preceding UI generation, which only offered a reverse toggle.
    del view.comparison.dataset_positions
    view.comparison.reverse_datasets = pn.widgets.Toggle(value=True)
    assert view.live_update.apply(), view.shell.update_notice.object
    assert view.comparison._dataset_order() == ("dataset-2", "dataset-1", "dataset-0")


@pytest.mark.parametrize("failure", ["syntax", "construction", "late_construction"])
def test_bad_patch_retains_old_screen_and_subscriptions(view, patch_root, failure):
    path = patch_root / "sers_panel/app.py"
    if failure == "syntax":
        path.write_text("def broken(:", encoding="utf-8")
    elif failure == "construction":
        patch_file(patch_root, "sers_panel/app.py", "sections = {", "raise RuntimeError('broken view')\n    sections = {")
    else:
        patch_file(patch_root, "sers_panel/app.py", "layout.append(body)", "raise RuntimeError('broken layout')\n    layout.append(body)")
    objects = list(view.objects)
    shell = view.shell
    subscriptions = tuple(view.session._subscribers)
    assert not view.live_update.apply()
    assert view.shell is shell and view.objects == objects
    assert tuple(view.session._subscribers) == subscriptions
    assert 'role="alert"' in shell.update_notice.object
    assert not shell.update_button.disabled
    assert view.live_update.code is None


def test_repeated_updates_do_not_accumulate_callbacks_or_modules(view):
    count = [len(items) for items in view.view_bindings.lists]
    for _ in range(3):
        previous = view.live_update.code
        assert view.live_update.apply()
        assert [len(items) for items in view.view_bindings.lists] == count
        if previous is not None:
            assert not any(name.startswith(previous.prefix) for name in sys.modules)


@pytest.mark.parametrize("owner", ["single", "loader", "comparison"])
def test_busy_update_is_refused_without_loading_code(view, monkeypatch, owner):
    factory = Mock(side_effect=AssertionError("must not load while busy"))
    monkeypatch.setattr(live_update, "PresentationCode", factory)
    if owner == "comparison":
        monkeypatch.setattr(type(view.comparison.state), "busy", property(lambda _: True))
    else:
        state = view.session if owner == "single" else view.comparison_intake.loader
        state.pending_label = "in progress"
    view.live_update.render()
    assert view.shell.update_button.disabled
    assert not view.live_update.apply()
    factory.assert_not_called()


def test_updated_layout_builds_a_real_bokeh_model(view):
    assert view.live_update.apply()
    model = view.get_root()
    assert model.children
    assert view.shell.update_button in view.select(pn.widgets.Button)


def test_live_update_resyncs_results_preview_when_category_restored(view):
    result = scientific_result()
    workflow = view.session.workflow
    workflow._state.result = result
    view.session.refresh(force=True)
    results_section = view.sections["results"]
    categories = list(results_section.category_select.options.values())
    assert "fits" in categories
    results_section.category_select.value = "fits"
    expected_category = results_section.category_select.value
    expected_figure = "quality|representative-fit-residual"
    assert expected_figure in results_section.figure_select.options.values()
    results_section.figure_select.value = expected_figure

    assert view.live_update.apply()
    fresh_results = view.sections["results"]
    assert fresh_results.category_select.value == expected_category
    assert fresh_results.figure_select.value == expected_figure
    assert fresh_results.preview.object.startswith("<img")
