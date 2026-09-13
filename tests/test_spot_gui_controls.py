"""Tcl-only spot handler contracts; no native windows."""
import csv
import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.types import SpectralRecord
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.spot_combination import spot_record_id
from sers_local_gui.app import SersGuiApp, AnalysisController
from sers_local_gui.state import create_gui_state


def make_app(root_path):
    app = object.__new__(SersGuiApp)
    app.root = tk.Tcl()
    app.state = create_gui_state(app.root, str(root_path))
    app.state.base_dir_var.set(str(root_path))
    app.controller = AnalysisController(app)
    app.active_thread = None
    app.cancel_event = threading.Event()
    app.events = queue.SimpleQueue()
    app._completed_configs = {}
    app._source_quality_snapshots = {}
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    app.output = SimpleNamespace(clear_output=lambda: None, append_output_now=lambda text: None)
    return app


def records(root_path):
    return [SpectralRecord(str(root_path / f'{spot}-{voltage}.asc'), None,
                           voltage, 0, spot, spot, np.array([2100., 2200., 2300.]),
                           np.array(y, dtype=float) + voltage,
                           {'voltage_kind': 'applied', 'is_voltage_applied': True})
            for spot, y in [('A', [1, 2, 3]), ('B', [4, 5, 6]), ('C', [10, 20, 30])]
            for voltage in [-1., 0., 1.]]


def loaded_app(tmp_path):
    app = make_app(tmp_path)
    app._publish_spot_catalogue(records(tmp_path))
    return app


def test_commit_clear_generation_and_real_pipeline(tmp_path):
    app = loaded_app(tmp_path)
    w = app.state.workflow
    ids = sorted({spot_record_id(r) for r in w.spot_records})
    w.pending_spot_ids = set(ids[:2])
    w.spot_mode_var.set('mean')
    assert w.generation == 0
    app.combine_selected_spots()
    assert w.generation == 1
    assert w.draft.lifecycle == 'needs_discovery'
    spec = dict(w.draft.preprocessing_provenance)['spot_combination']
    assert dict(spec)['mode'] == 'mean'
    app.combine_selected_spots()
    assert w.generation == 1
    app._load_current_spectral_records = lambda config: list(w.spot_records)
    app.cancel_event.clear()  # _start clears cancellation before each operation.
    result = app._run_plan(w.draft)
    np.testing.assert_array_equal(result.raw_records[0].intensities, [1.5, 2.5, 3.5])
    assert len(result.source_records) == 9
    app.clear_spot_combination()
    assert w.generation == 2
    assert 'spot_combination' not in dict(w.draft.preprocessing_provenance)
    app.cancel_event.clear()
    result = app._run_plan(w.draft)
    assert len(result.raw_records) == 9
    app.clear_spot_combination()
    assert w.generation == 2


def test_saved_selection_preprocessing_recovery_and_source_reset(tmp_path, monkeypatch):
    app = loaded_app(tmp_path)
    w = app.state.workflow
    w.pending_spot_ids = set(sorted({spot_record_id(r) for r in w.spot_records})[:2])
    app.combine_selected_spots()
    original = dict(w.draft.preprocessing_provenance)['spot_combination']
    app.controller.invalidate_for_preprocessing_change()
    assert dict(w.draft.preprocessing_provenance)['spot_combination'] == original
    payload = app._recovery_payload()
    restored = make_app(tmp_path)
    restored._apply_loaded_analysis_plan(analysis_plan_from_dict(payload['analysis_plan']), source_path=tmp_path/'plan.json')
    assert restored.state.workflow.spot_combination == w.spot_combination
    restored.controller.invalidate_for_preprocessing_change()
    assert dict(restored.state.workflow.draft.preprocessing_provenance)['spot_combination'] == original
    recovery = tmp_path/'recovery.json'
    recovery.write_text(json.dumps(payload), encoding='utf-8')
    recovered = make_app(tmp_path)
    recovered._recovery_path = recovery
    monkeypatch.setattr('sers_local_gui.app.messagebox.askyesno', lambda *args: True)
    recovered._offer_recovery_snapshot()
    assert recovered.state.workflow.spot_combination == w.spot_combination
    assert recovered.state.workflow.draft.content_sha256 == analysis_plan_from_dict(payload['analysis_plan']).content_sha256
    app.controller.invalidate_for_source_change('another')
    assert not w.spot_records and w.spot_combination is None


def test_total_handler_all_raw_and_export_no_overwrite(tmp_path, monkeypatch):
    app = loaded_app(tmp_path)
    w = app.state.workflow
    w.pending_spot_ids = set(sorted({spot_record_id(r) for r in w.spot_records})[:2])
    app.combine_selected_spots()
    captured = []
    app._show_spot_figure = lambda title, figure: captured.append(figure)
    app.preview_total_spot_sum()
    np.testing.assert_array_equal(captured[0].axes[0].lines[0].get_ydata(), [12, 24, 36])
    destination = tmp_path/'export'
    app.save_total_spot_sum(destination)
    assert {p.name for p in destination.iterdir()} == {'raw.png', 'raw.pdf', 'raw.csv', 'provenance.json'}
    with (destination/'raw.csv').open(newline='') as stream:
        rows = list(csv.reader(stream))
    assert [float(row[1]) for row in rows[1:]] == [12, 24, 36]
    assert json.loads((destination/'provenance.json').read_text())['conditions'][0]['contributor_count'] == 3
    before = (destination/'raw.png').read_bytes()
    monkeypatch.setattr('sers_local_gui.app.messagebox.showerror', lambda *args: None)
    app.save_total_spot_sum(destination)
    assert app.state.last_error_var.get()
    assert (destination/'raw.png').read_bytes() == before
    for figure in captured:
        figure.clear()


def test_multiple_cohorts_require_choice_and_pending_list_commit(tmp_path, monkeypatch):
    app = make_app(tmp_path)
    app._publish_spot_catalogue(records(tmp_path/'first') + records(tmp_path/'second'))
    assert app.state.workflow.spot_cohort_var.get() == ''
    with pytest.raises(ValueError):
        app._raw_spot_cohort()
    app.state.workflow.spot_cohort_var.set(spot_record_id(records(tmp_path/'first')[0]).rsplit('::', 1)[0])
    app._refresh_spot_list()
    app.options = SimpleNamespace(spot_listbox=SimpleNamespace(curselection=lambda: (0, 1)))
    app._on_spot_selection()
    del app.options
    app.combine_selected_spots()
    assert app.state.workflow.generation == 1
    assert len(app.state.workflow.spot_combination.spot_ids) == 2
    app.state.running = True
    app.clear_spot_combination()
    assert app.state.workflow.generation == 1


def test_load_admission_stale_and_cancelled_completion(tmp_path):
    app = make_app(tmp_path)
    expected = records(tmp_path)
    app._load_current_spectral_records = lambda config: expected
    def start(label, operation):
        app.events.put(('success', app.state.workflow.generation, operation()))
        app._drain()
    app._start = start
    app.load_spots()
    assert app.state.workflow.spot_records == tuple(expected)
    app.controller.invalidate_for_source_change('new')
    app.events.put(('success', 0, ('spots_loaded', expected)))
    app._drain()
    assert app.state.workflow.spot_records == ()
    app.cancel_event.set()
    app.events.put(('success', 1, ('spots_loaded', expected)))
    app._drain()
    assert app.state.workflow.spot_records == ()


def test_busy_catalogue_list_population_restores_disabled_state(tmp_path):
    app = make_app(tmp_path)
    class ListBoundary:
        state = 'disabled'
        rows = []
        def cget(self, key):
            return self.state
        def configure(self, **kwargs):
            self.state = kwargs['state']
        def delete(self, *args):
            if self.state == 'normal':
                self.rows = []
        def insert(self, index, value):
            if self.state == 'normal':
                self.rows.append(value)
        def selection_set(self, index):
            pass
    class ComboBoundary:
        values: list[str] | tuple[str, ...] = ()

        def configure(self, *, values: list[str] | tuple[str, ...]) -> None:
            self.values = values
    box = ListBoundary()
    app.cc_spot_display_var = tk.StringVar(app.root, "")
    app.options = SimpleNamespace(
        spot_listbox=box,
        spot_cohort_combo=ComboBoundary(),
        cc_cohort_combo=ComboBoundary(),
        cc_spot_combo=ComboBoundary(),
    )
    app._publish_spot_catalogue(records(tmp_path))
    assert len(box.rows) == 3
    assert box.state == 'disabled'
