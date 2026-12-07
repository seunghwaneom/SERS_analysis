"""Submit-gated correction controls and evidence downloads on both Panel hosts."""
import io
import json
import zipfile
from dataclasses import replace

from param.parameterized import discard_events
from panel.io.state import set_curdoc
import pytest

from sers_panel.cn_local_plot_view import CNLocalCorrectionView
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections.comparison import ComparisonSection
from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.state import SessionState
from test_cn_local_correction import paired_fixture
from test_comparison_response_plotting import response_fixture
from test_panel_plot_responsiveness import RenderDocument, manual_executor


def test_explicit_cross_region_assignment_downloads_and_stale_clearing(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Correction must not load raw data or refit")
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", forbidden)
    monkeypatch.setattr("sers_core.io.load_spectral_data", forbidden)
    _, results = paired_fixture()
    view = CNLocalCorrectionView()
    view.update(results)
    controls = view.choices["dataset-0"]
    assert controls["molecule"].value is None and view._evidence is None
    assert not controls["primary"].visible and not controls["in_phase"].visible
    controls["molecule"].value = "PhCCCN"
    controls["in_phase"].value = ("in", "z", "z")
    assert controls["primary"].value is None and not controls["primary"].visible
    assert view._evidence is None and controls["in_phase"].visible
    view.apply_button.clicks += 1
    assert view._evidence is not None, view.notice.object
    assert "data:image/png;base64," in view.figure.object
    zip_bytes = view.downloads.objects[-1].file.getvalue()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        assert len(zf.namelist()) == 7
        assert "CN_local_repeats.csv" in zf.namelist()
        assert zf.read("CN_local_correction.png").startswith(b"\x89PNG")
        assert zf.read("CN_local_correction.pdf").startswith(b"%PDF")
        assert json.loads(zf.read("CN_local_evidence.json")) == json.loads(json.dumps(view._evidence))
        summary = next(r for r in view._evidence["series"][0]["summary"]
                       if r["kind"] == "relative" and r["potential_v"] == 0)
        assert summary["sd_cm1"] == 0 and summary["display_sd_cm1"] > 0
        assert summary["display_sd_kind"] == "zero_reference_sd"
    view.update(results)
    assert view._evidence is not None  # ordinary polling retains the plot
    controls["in_phase"].value = None
    assert view._evidence is None and not view.downloads.objects and not view.figure.object
    view.apply_button.clicks += 1
    assert view._evidence["series"][0]["spots"] == []
    view.update(results, busy=True)
    assert view.apply_button.disabled and view._evidence is None


def test_comparison_dataset_filter_invalidates_and_preserves_assignments():
    state = ComparisonState()
    try:
        stored, results = response_fixture()
        state.stored, state.request = stored, stored.request
        section = ComparisonSection(state)
        assert section.cn_local.card in section.results_layout().objects
        assert set(section.cn_local.choices) == set(results)
        c = section.cn_local.choices["dataset-0"]
        c["molecule"].value = "PhCN"
        c["primary"].value = ("region", "z", "z")
        section.cn_local.apply_button.clicks += 1
        assert section.cn_local._evidence is not None
        section.dataset_checks.value = ["dataset-1"]
        assert section.cn_local._visible == ("dataset-1",)
        assert section.cn_local._evidence is None
        section.dataset_checks.value = ["dataset-0", "dataset-1"]
        assert c["molecule"].value == "PhCN"
    finally:
        state.close()


def test_single_published_result_hosts_same_correction_card():
    state = SessionState()
    try:
        _, results = response_fixture()
        result = results["dataset-0"]
        state.workflow._state.result = result
        section = PotentialResponseSection(state)
        assert section.cn_local.card in section.summary_layout().objects
        assert section.cn_local.card.visible
        controls = section.cn_local.choices["current"]
        controls["molecule"].value = "PhCN"
        controls["primary"].value = ("region", "z", "z")
        section.cn_local.apply_button.clicks += 1
        assert section.cn_local._evidence is not None, section.cn_local.notice.object
        state.workflow._state.result = replace(result)
        section.render()
        assert section.cn_local._evidence is None
    finally:
        state.close()


def test_presentation_restore_rebuilds_applied_plot_and_role_visibility():
    _, results = response_fixture()
    old, fresh = CNLocalCorrectionView(), CNLocalCorrectionView()
    for view in (old, fresh):
        view.update(results)
    old.choices["dataset-0"]["molecule"].value = "PhCN"
    old.choices["dataset-0"]["primary"].value = ("region", "z", "z")
    old.apply_button.clicks += 1
    for key, controls in old.choices.items():
        for role, source in controls.items():
            target = fresh.choices[key][role]
            with discard_events(target):
                target.value = source.value
    fresh.applied_settings.value = old.applied_settings.value
    fresh.update(results)
    assert fresh.choices["dataset-0"]["primary"].visible
    assert fresh._evidence == old._evidence
    assert fresh.figure.object and len(fresh.downloads.objects) == 5


def test_old_gap_method_settings_do_not_restore_as_new_method_evidence():
    _, results = paired_fixture()
    view = CNLocalCorrectionView()
    view.update(results)
    c = view.choices["dataset-0"]
    with discard_events(c["molecule"]):
        c["molecule"].value = "PhCCCN"
    with discard_events(c["primary"]):
        c["primary"].value = ("out", "z", "z")
    with discard_events(c["in_phase"]):
        c["in_phase"].value = ("in", "z", "z")
    view.applied_settings.value = json.dumps({"dataset-0": {
        role: w.value for role, w in c.items()}}, sort_keys=True)
    view.update(results)
    assert view._evidence is None and not view.downloads.objects
    assert not c["primary"].visible and c["in_phase"].visible
    view.apply_button.clicks += 1
    assert view._evidence["series"][0]["primary_peak"] == ("in", "z", "z")


def test_retained_refresh_module_paths_load_current_method(monkeypatch):
    from sers_panel import live_update

    legacy_paths = live_update.VIEW_MODULES - {
        "sers_panel.cn_local_plot_view", "sers_core.cn_local_correction_plotting",
        "sers_core.cn_local_correction"}
    monkeypatch.setattr(live_update, "VIEW_MODULES", legacy_paths)
    code = live_update.PresentationCode()
    try:
        module = code.load("sers_panel.cn_local_view")
        _, results = paired_fixture()
        view = module.CNLocalCorrectionView()
        view.update(results)
        controls = view.choices["dataset-0"]
        controls["molecule"].value = "PhCCCN"
        controls["in_phase"].value = ("in", "z", "z")
        view.apply_button.clicks += 1
        assert view._evidence is not None, view.notice.object
        assert view._evidence["schema_version"] == 2
        assert view._evidence["series"][0]["method"]["ratio"] == 2227.8192620 / 2399.6078217
    finally:
        code.close()


def _selected_view():
    _, results = paired_fixture()
    view = CNLocalCorrectionView()
    view.update(results)
    view.choices["dataset-0"]["molecule"].value = "PhCCCN"
    view.choices["dataset-0"]["in_phase"].value = ("in", "z", "z")
    return view, results


def test_live_cn_defers_work_and_preserves_png_csv_and_evidence(manual_executor):
    view, results = _selected_view()
    view._apply()
    expected = view._evidence, view.figure.object
    expected_csv = [download.file.getvalue() for download in view.downloads.objects[1:4]]
    key = view.applied_settings.value
    view._changed()
    # Exercise the live presentation-restore path, including repeated polling.
    view.applied_settings.value = key
    document = RenderDocument()
    with set_curdoc(document):
        view.update(results)
        view.update(results)
        assert view.apply_button.loading and view._evidence is None
        assert not view.downloads.objects
        executor, = manual_executor
        assert len(executor.jobs) == 1
        executor.finish()
        assert view._evidence is None  # worker cannot publish widgets
        document.ready.get_nowait()()
    assert (view._evidence, view.figure.object) == expected
    assert [d.file.getvalue() for d in view.downloads.objects[1:4]] == expected_csv
    assert not view.apply_button.loading and view.applied_settings.value == key


@pytest.mark.parametrize("change", ["selection", "source", "busy", "retired"])
def test_live_cn_never_publishes_invalidated_or_retired_work(manual_executor, change):
    view, results = _selected_view()
    active = True
    view._is_active = lambda: active
    document = RenderDocument()
    with set_curdoc(document):
        view._apply()
        if change == "selection":
            view.choices["dataset-0"]["in_phase"].value = None
        elif change == "source":
            view.update({key: replace(value) for key, value in results.items()})
        elif change == "busy":
            view.update(results, busy=True)
        else:
            active = False
        executor, = manual_executor
        executor.finish()
        document.ready.get_nowait()()
    assert view._evidence is None and not view.downloads.objects and not view.figure.object
    assert executor.closed


def test_live_cn_failure_can_retry(manual_executor, monkeypatch):
    from sers_panel import cn_local_view

    view, _results = _selected_view()
    build = cn_local_view._build_exports

    def broken(*args):
        raise ValueError("export failed")

    monkeypatch.setattr(cn_local_view, "_build_exports", broken)
    document = RenderDocument()
    with set_curdoc(document):
        view._apply()
        manual_executor[-1].finish()
        document.ready.get_nowait()()
        assert not view.apply_button.loading and "role='alert'" in view.notice.object
        assert not view.downloads.objects and not view.applied_settings.value
        monkeypatch.setattr(cn_local_view, "_build_exports", build)
        view._apply()
        manual_executor[-1].finish()
        document.ready.get_nowait()()
    assert view._evidence is not None and not view.apply_button.loading
