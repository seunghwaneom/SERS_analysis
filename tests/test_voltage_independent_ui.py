from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import threading
import tkinter as tk

import numpy as np
import pytest
from matplotlib.figure import Figure

from sers_core.config import (
    AnalysisConfig, acquisition_profile_sha256, build_analysis_plan_draft,
    built_in_acquisition_profile, derive_acquisition_profile,
)
from sers_core.cpa_band import BandModelFit, CPABandResult, CPABandSettings, native_band_input_sha256
from sers_core.candidate_discovery import record_content_digests
from sers_core.types import (
    AnalysisResult, CandidateSet, ComponentRecommendation, ModelAssessment, ModelChoice,
    PeakCandidate, SelectedRegion, SpectralRecord, VoltageIndependentRegionResult,
)
from sers_local_gui.analysis_rendering import render_voltage_independent
from sers_local_gui.app import AnalysisController, SersGuiApp
from sers_local_gui.state import create_gui_state, staged_preprocessing_provenance
from sers_core.pipeline import _prepare_staged_working_records, finalize_voltage_independent_analysis


def independent_result():
    profile = built_in_acquisition_profile()
    profile = derive_acquisition_profile(profile, region_search=replace(
        profile.region_search, search_range_cm1=(1900., 2120.), fallback_region_cm1=(1930., 2100.),
    ))
    config = AnalysisConfig(
        base_dir='.', acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind='ui_override', profile_base_id=profile.profile_id.split('@', 1)[0],
    )
    provenance = {**staged_preprocessing_provenance(profile, 'ui_override'), 'provisional': False}
    candidate = PeakCandidate('peak', 2010., 20., 25., 2, 2, 1., (), ())
    region = SelectedRegion('band', (1930., 2100.), ('peak',), 'automatic', 'Selected band')
    choices = (ModelChoice('pseudo_voigt', 1), ModelChoice('asymmetric_pseudo_voigt', 1))
    assessments = tuple(ModelAssessment(
        choice=choice, record_count=2, n_points=81, n_parameters=8,
        neg2_log_likelihood=100., aic=116., aicc=120., bic=130.,
        covariance_condition=10., eligible=False, rejection_reasons=('possible_saturation',),
        residuals=(), fit_status='fit_failed',
    ) for choice in choices)
    recommendation = ComponentRecommendation(
        region_id='band', status='no_eligible_model', recommendation=None,
        assessments=assessments, rationale='Global fit rejected', assessment_input_sha256='a' * 64,
    )
    x = np.linspace(*region.bounds_cm1, 81)
    raw_records = []
    working_records = []
    independent = []
    for index, voltage in enumerate((0., .1)):
        baseline = 10. + .2 * (x - np.mean(x))
        component = 100 * np.exp(-((x - 2010 - index) / 12) ** 2)
        raw = SpectralRecord(f'Ag/CPA/A/spectrum-{index}.asc', None, voltage, index,
                             'A', 'A', x, baseline + component, {'metal_group_path': 'Ag'})
        raw_records.append(raw)
        # Use the same producer as real assessment; provenance alone is not evidence.
        working = _prepare_staged_working_records([raw], config, profile, cancel_check=None)[0]
        working_records.append(working)
        baseline = working.intensities - component
        fits = tuple(BandModelFit(
            choice=choice, bounds_cm1=region.bounds_cm1, baseline_degree=1,
            success=True, flags=() if index == 0 else ('ambiguous_components',),
            n_points=x.size, n_parameters=6, successful_starts=2, near_best_starts=2,
            rmse_counts=1., aicc=120., bic=130., residual_lag1=0., noise_sigma_counts=1.,
            jacobian_condition=10., centers_cm1=(2010. + index,), fwhm_cm1=(20.,),
            heights_counts=(100.,), center_standard_errors_cm1=(.1,), center_start_spans_cm1=(.1,),
            component_areas=(2000.,), band_area=2000., band_centroid_cm1=2010. + index,
            parameters=np.array([[100., 2010. + index, 12., .5]]), baseline_coefficients=np.array([10., 0.]),
            x=x, raw_y=working.intensities, baseline=baseline, components=component[None, :],
            fitted_y=working.intensities, component_labels=('effective-envelope',) if index == 0 else (),
            component_identity_status='effective_envelope' if index == 0 else 'ambiguous',
        ) for choice in choices)
        independent.append(CPABandResult(
            filepath=raw.filepath, metal='Ag', spot='A', voltage=voltage,
            settings=CPABandSettings(bounds_cm1=region.bounds_cm1, check_sensitivity=False),
            input_sha256=native_band_input_sha256(x, working.intensities), fits=fits, sensitivity_fits=(),
            center_drifts_cm1={}, status='review_required', preferred_model=None, notes=(),
            voltage_label=f'{voltage:g} V',
        ))
    draft = build_analysis_plan_draft(
        lifecycle='assessed', acquisition_profile=profile,
        candidates=CandidateSet((1900., 2120.), (candidate,), profile.discovery,
                                tuple(item.filepath for item in raw_records),
                                record_digests=record_content_digests(raw_records)),
        selected_regions=(region,), recommendations=(recommendation,), preprocessing_provenance=provenance,
    )
    return AnalysisResult(
        records=tuple(working_records), raw_records=tuple(raw_records), draft=draft, plan=None,
        region_results=(), diagnostics={}, voltage_independent_results=(VoltageIndependentRegionResult(
            region, 'a' * 64, ('possible_saturation',), tuple(independent),
        ),),
    )


def _assert_independent_report_roundtrip(index_path, result):
    from sers_core.voltage_independent_reporting import load_voltage_independent_report_manifest

    view = load_voltage_independent_report_manifest(index_path)
    assert view['voltage_independent_finalized']
    assert view['global_decision_state'] == 'unresolved'
    assert tuple(view['finalized_region_ids']) == ('band',)
    assert tuple(view['unresolved_region_ids']) == ('other',)
    assert result.plan is None
    sources = {item['filepath']: item for item in view['sources']}
    for raw, working in zip(result.raw_records, result.records):
        source = sources[raw.filepath]
        assert source['input_sha256'] == native_band_input_sha256(raw.wavenumbers, raw.intensities)
        assert source['working_input_sha256'] == native_band_input_sha256(working.wavenumbers, working.intensities)
        assert source['input_sha256'] != source['working_input_sha256']
        with np.load(index_path.parent / source['native_asset'], allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['x'], raw.wavenumbers)
            np.testing.assert_array_equal(arrays['raw_y'], raw.intensities)
        with np.load(index_path.parent / source['working_asset'], allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['x'], working.wavenumbers)
            np.testing.assert_array_equal(arrays['working_y'], working.intensities)


@pytest.mark.parametrize('input_stage', [None, 'original_native_raw_spectrum', 'audited_preprocessed_native_spectrum'])
def test_independent_report_caption_names_the_actual_fit_input(input_stage):
    from sers_core.cpa_band_reporting import _render_html

    manifest = {}
    if input_stage is not None:
        manifest['voltage_independent_context'] = {
            'region': {'bounds_cm1': (1930., 2100.)},
            'global_assessment_input_sha256': 'a' * 64,
            'global_rejection_reasons': ['possible_saturation'],
            'maximum_component_count': 1, 'independent_policy': {'input': input_stage},
        }
    page = _render_html(manifest, [])
    if input_stage == 'audited_preprocessed_native_spectrum':
        assert 'cm⁻¹ preprocessed native data.' in page
        assert 'preprocessed / baseline / fitted / components' in page
        assert 'native raw data' not in page
    else:
        assert 'native raw data' in page
        assert 'raw / baseline / fitted / components' in page
        assert 'preprocessed native data' not in page


def test_independent_legacy_result_without_preprocessing_provenance_is_rejected():
    result = independent_result()
    draft = result.draft
    legacy = build_analysis_plan_draft(
        lifecycle=draft.lifecycle, acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates, selected_regions=draft.selected_regions,
        recommendations=draft.recommendations, preprocessing_provenance={},
    )
    with pytest.raises(ValueError, match='requires complete preprocessing provenance'):
        replace(result, draft=legacy)


@pytest.mark.parametrize('finalized', [False, True])
def test_independent_inspector_preserves_native_curves_and_does_not_join_ambiguous_points(finalized):
    result = independent_result()
    if finalized:
        result = finalize_voltage_independent_analysis(result)
    figure = Figure()
    view = render_voltage_independent(figure, result, record_index=1, model_key='asymmetric_pseudo_voigt/1')
    assert view.mode == ('final' if finalized else 'assessed')
    raw, working = result.raw_records[1], result.records[1]
    expected_raw = 10. + .2 * (raw.wavenumbers - np.mean(raw.wavenumbers))
    expected_raw += 100 * np.exp(-((raw.wavenumbers - 2011.) / 12) ** 2)
    np.testing.assert_array_equal(raw.intensities, expected_raw)
    np.testing.assert_array_equal(working.wavenumbers, raw.wavenumbers)
    assert not np.allclose(working.intensities, raw.intensities)
    np.testing.assert_array_equal(figure.axes[0].lines[0].get_ydata(), result.records[1].intensities)
    assert 'asymmetric_pseudo_voigt/1' in figure.axes[0].get_title()
    assert 'possible_saturation' in view.summary
    assert 'a' * 64 in view.summary
    figure.clear()
    render_voltage_independent(figure, result, metric='Area')
    axis = figure.axes[0]
    assert not axis.lines  # No line may bridge ambiguous or count-changing spectra.
    assert 'Unidentified / review only' in axis.get_legend_handles_labels()[1]
    np.testing.assert_allclose([item.get_offsets()[0, 1] for item in axis.collections], [2000., 2000.])
    figure.clear()


@pytest.mark.parametrize('invalidate', ['source', 'profile'])
def test_tk_independent_final_export_never_approves_global_and_input_changes_clear_it(monkeypatch, tmp_path, invalidate):
    result = independent_result()
    app = object.__new__(SersGuiApp)
    app.state = create_gui_state(tk.Tcl(), str(tmp_path))
    app.state.workflow.profile = result.draft.acquisition_profile
    app.state.workflow.draft = result.draft
    app.state.last_result = result
    app.cancel_event = threading.Event()
    app.controller = AnalysisController(app)
    app.controller.publish(result)
    assert app.controller.can_run
    assert not app.state.workflow.decision_choice_var.get()
    with pytest.raises(ValueError):
        app.controller.promote()
    completed = []
    app._start = lambda _label, operation: completed.append(operation())
    app.run_final()
    app.state.last_result = completed[0]
    app.controller.publish(completed[0])
    assert completed[0].voltage_independent_finalized
    from sers_core import voltage_independent_reporting
    calls = []

    def write_report(completed, output, **kwargs):
        assert completed.plan is None
        assert completed.voltage_independent_finalized
        assert completed.draft.recommendations[0].status == 'no_eligible_model'
        calls.append(completed)
        return tmp_path / 'index.html'

    monkeypatch.setattr(voltage_independent_reporting, 'write_voltage_independent_report', write_report)
    monkeypatch.setattr('sers_local_gui.app.export_and_record_nir', lambda *_: pytest.fail('No resolved/global export'))
    assert app.export_result(
        tmp_path, result=app.state.last_result, source=str(tmp_path),
    ) == tmp_path / 'index.html'
    assert calls[0].voltage_independent_results == result.voltage_independent_results
    assert calls[0].voltage_independent_results is result.voltage_independent_results
    if invalidate == 'source':
        app.controller.invalidate_for_source_change('changed-source')
    else:
        app.controller.apply_advanced_overrides({'minimum_width_cm1': .75})
    assert app.state.last_result is None
    assert app.state.last_export is None
    with pytest.raises(ValueError):
        app.export_result(tmp_path, result=app.state.last_result, source=str(tmp_path))


def test_notebook_controller_keeps_independent_assessment_and_invalidates_on_source_change():
    from sers_core.explorer_redesign import build_staged_explorer_controller

    result = independent_result()
    controller = build_staged_explorer_controller(
        mode='advanced', acquisition_profile=result.draft.acquisition_profile,
        discover_candidates=lambda *_: result.draft.candidates,
        assess_regions=lambda *_: result,
    )
    controller._publish(build_analysis_plan_draft(
        lifecycle='regions_selected', acquisition_profile=result.draft.acquisition_profile,
        candidates=result.draft.candidates, selected_regions=result.draft.selected_regions,
        preprocessing_provenance=result.draft.preprocessing_provenance,
    ))
    controller.assess(('source',))
    assert controller.result.voltage_independent_results == result.voltage_independent_results
    assert dict(controller.draft.preprocessing_provenance)['provisional'] is False
    with pytest.raises(ValueError):
        controller.promote()
    controller.invalidate_for_source_change(('different-source',))
    assert controller.result is None


def mixed_independent_result():
    result = independent_result()
    draft = result.draft
    other = SelectedRegion('other', (2060., 2100.), ('other-peak',), 'automatic', 'Other band')
    choice = ModelChoice('pseudo_voigt', 1)
    recommendation = replace(
        draft.recommendations[0], region_id='other', status='recommended', recommendation=choice,
        assessment_input_sha256='b' * 64,
        assessments=tuple(replace(item, eligible=item.choice == choice,
                                  rejection_reasons=() if item.choice == choice else item.rejection_reasons,
                                  fit_status='fit_success' if item.choice == choice else item.fit_status)
                          for item in draft.recommendations[0].assessments),
    )
    candidates = replace(draft.candidates, candidates=(
        *draft.candidates.candidates,
        replace(draft.candidates.candidates[0], candidate_id='other-peak', center_cm1=2080.),
    ))
    mixed_draft = build_analysis_plan_draft(
        lifecycle='assessed', acquisition_profile=draft.acquisition_profile, candidates=candidates,
        selected_regions=(*draft.selected_regions, other),
        recommendations=(*draft.recommendations, recommendation),
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    return replace(result, draft=mixed_draft)


def test_mixed_notebook_decision_keeps_completed_independent_analysis():
    from sers_core.explorer_redesign import build_staged_explorer_controller

    mixed = mixed_independent_result()
    mixed_draft = mixed.draft
    candidates = mixed_draft.candidates
    choice = ModelChoice('pseudo_voigt', 1)
    controller = build_staged_explorer_controller(
        mode='advanced', acquisition_profile=mixed_draft.acquisition_profile,
        discover_candidates=lambda *_: candidates, assess_regions=lambda *_: mixed,
    )
    controller._publish(mixed_draft)
    controller.result = mixed
    controller.decide('other', choice)
    assert controller.result.voltage_independent_results == mixed.voltage_independent_results
    assert controller.result.draft.partial_decisions[0].region_id == 'other'
    assert controller.result.plan is None
    with pytest.raises(ValueError):
        controller.promote()


def test_tk_recovered_independent_result_rebuilds_before_final(tmp_path):
    completed = subprocess.run(
        [sys.executable, '-c',
         'from pathlib import Path; import sys; '
         'from tests.test_voltage_independent_ui import _exercise_tk_recovered_independent; '
         '_exercise_tk_recovered_independent(Path(sys.argv[1]))', str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    if completed.returncode == 77:
        pytest.skip(completed.stderr)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _exercise_tk_recovered_independent(tmp_path):
    from sers_local_gui import app as app_module

    recovery = tmp_path / 'recovery.json'
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(error, file=sys.stderr)
        raise SystemExit(77)
    root.withdraw()
    result = mixed_independent_result()
    app = SersGuiApp(SimpleNamespace(
        DEFAULT_DATA_ROOT=str(tmp_path), GUI_RECOVERY_PATH=recovery,
    ), root)
    try:
        app.state.base_dir_var.set(str(tmp_path))
        app.state.workflow.profile = result.draft.acquisition_profile
        app.controller.publish(result)
        app.state.workflow.decision_region_var.set('other')
        app.controller.sync_decision_choice()
        app.controller.save_decision()
        recovered_draft = app.state.workflow.draft
        result = replace(result, draft=recovered_draft)
        app.state.last_result = result
        app.state.workflow.last_result = result
        app._persist_recovery_snapshot()
    finally:
        app.shutdown()

    root = tk.Tk()
    root.withdraw()
    rebuilt = threading.Event()
    finalized = threading.Event()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app_module.messagebox, 'askyesno', lambda *_: True)
        patch.setattr(app_module.messagebox, 'showerror', lambda *args: pytest.fail(str(args)))
        app = SersGuiApp(SimpleNamespace(
            DEFAULT_DATA_ROOT=str(tmp_path), GUI_RECOVERY_PATH=recovery,
        ), root)
        try:
            assert app.state.last_result is None
            assert app.state.workflow.draft == recovered_draft
            assert app.state.workflow.draft.partial_decisions == recovered_draft.partial_decisions
            assert not app.controls.assess_button.instate(('disabled',))
            assert app.controls.run_button.instate(('disabled',))

            def rebuild(plan, *, assessment_only=False, **_snapshot):
                assert assessment_only
                assert plan is app.state.workflow.draft
                rebuilt.set()
                return replace(result, draft=plan)

            patch.setattr(app, '_run_plan', rebuild)
            app.controls.assess_button.invoke()
            assert rebuilt.wait(5)
            worker = app.active_thread
            assert worker is not None
            worker.join(5)
            assert not worker.is_alive()
            app._drain()
            assert app.state.last_result.voltage_independent_results is result.voltage_independent_results
            assert app.state.workflow.draft.partial_decisions == recovered_draft.partial_decisions
            assert not app.controls.run_button.instate(('disabled',))

            real_finalizer = app_module.finalize_voltage_independent_analysis
            def finalize(value):
                completed = real_finalizer(value)
                finalized.set()
                return completed
            patch.setattr(app_module, 'finalize_voltage_independent_analysis', finalize)
            app.controls.run_button.invoke()
            assert finalized.wait(5)
            worker = app.active_thread
            assert worker is not None
            worker.join(5)
            assert not worker.is_alive()
            app._drain()
            final = app.state.last_result
            assert final.voltage_independent_finalized
            assert final.plan is None
            assert final.voltage_independent_results is result.voltage_independent_results
            assert final.draft.partial_decisions == recovered_draft.partial_decisions
            app.state.base_dir_var.set(str(tmp_path / 'changed'))
            assert app.state.last_result is None
            assert app.controls.assess_button.instate(('disabled',))
            assert app.controls.run_button.instate(('disabled',))
        finally:
            app.shutdown()


def test_tk_actual_final_button_cancellation_inspection_and_export(tmp_path):
    # Tk's process-global interpreter must not outlive its owner thread or
    # collide with other GUI tests in the suite.
    completed = subprocess.run(
        [sys.executable, '-c',
         'from pathlib import Path; import sys; '
         'from tests.test_voltage_independent_ui import _exercise_tk_final_button; '
         '_exercise_tk_final_button(Path(sys.argv[1]))', str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    if completed.returncode == 77:
        pytest.skip(completed.stderr)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _exercise_tk_final_button(tmp_path):
    from sers_local_gui import app as app_module

    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(error, file=sys.stderr)
        raise SystemExit(77)
    root.withdraw()
    result = mixed_independent_result()
    release = threading.Event()
    entered = threading.Event()
    app = SersGuiApp(SimpleNamespace(
        DEFAULT_DATA_ROOT=str(tmp_path), GUI_RECOVERY_PATH=tmp_path / 'recovery.json',
    ), root)

    def blocked_finalizer(value):
        entered.set()
        assert release.wait(5)
        return finalize_voltage_independent_analysis(value)

    def finish_worker():
        worker = app.active_thread
        assert worker is not None
        worker.join(10)
        assert not worker.is_alive()
        app._drain()

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(app_module.messagebox, 'showerror', lambda *args: pytest.fail(str(args)))
            patch.setattr(app_module.messagebox, 'askyesno', lambda *_: True)
            patch.setattr(app_module.filedialog, 'askdirectory', lambda **_: str(tmp_path / 'report'))
            patch.setattr('webbrowser.open', lambda *_: False)
            patch.setattr(app, '_run_plan', lambda *_: pytest.fail('Independent final must not refit'))
            patch.setattr(app, '_publish_final_plot_gallery', lambda *_: pytest.fail('No global gallery'))
            app.state.base_dir_var.set(str(tmp_path))
            app.state.workflow.profile = result.draft.acquisition_profile
            app.state.last_result = result
            app.controller.publish(result)
            app._update_buttons()
            assert not app.controls.run_button.instate(('disabled',))
            with pytest.raises(ValueError):
                app.controller.promote()
            patch.setattr(app_module, 'finalize_voltage_independent_analysis', blocked_finalizer)
            app.controls.run_button.invoke()
            assert entered.wait(5)
            assert app.controls.run_button.instate(('disabled',))
            assert app.controls.export_button.instate(('disabled',))
            assert not app.controls.cancel_button.instate(('disabled',))
            app.controls.cancel_button.invoke()
            release.set()
            finish_worker()
            assert app.state.last_result is result
            assert not result.voltage_independent_finalized
            assert not app.controls.run_button.instate(('disabled',))
            patch.setattr(app_module, 'finalize_voltage_independent_analysis', finalize_voltage_independent_analysis)
            app.controls.run_button.invoke()
            finish_worker()
            finalized = app.state.last_result
            assert finalized.voltage_independent_finalized
            assert finalized.plan is None
            assert finalized.draft.partial_decisions == ()
            assert finalized.voltage_independent_results is result.voltage_independent_results
            assert app.state.workflow.resolved_plan is None
            assert app._workflow_stage_index() == 5
            assert app.options.workspace_notebook.select() == str(app.options.analysis_host)
            view = app.analysis_visualization
            assert view._last_view.mode == 'final'
            assert 'other' in view.summary_var.get()
            assert 'unresolved / not finalized' in view.summary_var.get()
            assert view.independent_controls.grid_info()
            for metric, expected in (('Center', [2010., 2011.]), ('Area', [2000., 2000.]), ('FWHM', [20., 20.])):
                view.independent_metric_var.set(metric)
                view._independent_combos[3].event_generate('<<ComboboxSelected>>')
                axis = view.figure.axes[0]
                assert not axis.lines
                np.testing.assert_allclose([item.get_offsets()[0, 1] for item in axis.collections], expected)
            app.controls.export_button.invoke()
            finish_worker()
            assert app.state.last_export.is_file()
            _assert_independent_report_roundtrip(app.state.last_export, finalized)
            assert finalized.voltage_independent_finalized
            app.state.base_dir_var.set(str(tmp_path / 'changed-source'))
            assert app.state.last_result is None
            assert app.state.last_export is None
            assert app.controls.run_button.instate(('disabled',))
            assert not view.independent_controls.grid_info()
    finally:
        release.set()
        if app.active_thread is not None:
            app.active_thread.join(10)
        app.shutdown()


@pytest.mark.parametrize('invalidate', ['source', 'profile'])
def test_notebook_actual_final_button_preserves_diagnostic_scope_and_export(monkeypatch, tmp_path, invalidate):
    import ipywidgets as widgets
    from sers_core import explorer_redesign, pipeline, voltage_independent_reporting
    from tests.test_explorer_staged import _explorer_control, _widget_descendants

    result = mixed_independent_result()
    build_controller = explorer_redesign.build_staged_explorer_controller
    numerical_calls = []

    def selected_controller(**kwargs):
        kwargs['acquisition_profile'] = result.draft.acquisition_profile
        controller = build_controller(**kwargs)
        controller._publish(build_analysis_plan_draft(
            lifecycle='regions_selected', acquisition_profile=result.draft.acquisition_profile,
            candidates=result.draft.candidates, selected_regions=result.draft.selected_regions,
            preprocessing_provenance=result.draft.preprocessing_provenance,
        ))
        return controller

    def assess(_records, _config, _plan, **kwargs):
        assert kwargs['assessment_only']
        numerical_calls.append(_plan)
        return result

    monkeypatch.setattr(explorer_redesign, 'build_staged_explorer_controller', selected_controller)
    monkeypatch.setattr(explorer_redesign, '_records_for_sources', lambda *_args, **_kwargs: list(result.raw_records))
    monkeypatch.setattr(pipeline, 'run_analysis_on_records', assess)
    monkeypatch.setattr(explorer_redesign._NotebookResultGallery, 'set_result',
                        lambda *_: pytest.fail('Independent final must not publish global gallery'))
    app = explorer_redesign.build_explorer_gui('source')
    entered, release = threading.Event(), threading.Event()

    def blocked_finalizer(value):
        entered.set()
        assert release.wait(5)
        return finalize_voltage_independent_analysis(value)

    try:
        control = lambda kind, description: _explorer_control(app, kind, description)
        control(widgets.Dropdown, 'Mode').value = 'advanced'
        control(widgets.Button, 'Assess models').click()
        app.manual_qa_wait_idle()
        run = control(widgets.Button, '5  Run final analysis')
        export = control(widgets.Button, 'Save independent report…')
        assert not run.disabled
        descendants = _widget_descendants(app)
        for description in ('Independent region', 'Independent spectrum', 'Independent model', 'Independent view'):
            assert sum(getattr(item, 'description', '') == description for item in descendants) == 1
        panel = next(item for item in descendants if isinstance(item, widgets.VBox)
                     and control(widgets.Dropdown, 'Independent region') in _widget_descendants(item))
        image = next(item for item in panel.children if isinstance(item, widgets.Image))
        assessed_image = image.value
        monkeypatch.setattr(pipeline, 'finalize_voltage_independent_analysis', blocked_finalizer)
        run.click()
        assert entered.wait(5)
        assert run.disabled and export.disabled
        control(widgets.Button, 'Cancel operation').click()
        release.set()
        app.manual_qa_wait_idle()
        assert not run.disabled and not export.disabled
        assert image.value == assessed_image
        monkeypatch.setattr(pipeline, 'finalize_voltage_independent_analysis', finalize_voltage_independent_analysis)
        run.click()
        app.manual_qa_wait_idle()
        banner = next(item for item in panel.children if isinstance(item, widgets.HTML))
        assert 'Final voltage-independent analysis' in banner.value
        assert 'Other global regions remain unresolved / not finalized: other' in banner.value
        assert 'possible_saturation' in banner.value
        assert app.manual_qa_snapshot()['draft_lifecycle'] == 'assessed'
        assert not app.result_gallery_snapshot()['rendered_keys']
        assert len(numerical_calls) == 1
        metric = control(widgets.Dropdown, 'Independent view')
        for name in ('Center', 'Area', 'FWHM'):
            previous = image.value
            metric.value = name
            assert image.value != previous
            assert 'Final voltage-independent analysis' in banner.value
        exported = []
        exported_paths = []
        write_report = voltage_independent_reporting.write_voltage_independent_report

        def export_report(value, destination, **kwargs):
            exported.append(value)
            index_path = write_report(value, destination, **kwargs)
            exported_paths.append(index_path)
            return index_path

        monkeypatch.setattr(voltage_independent_reporting, 'write_voltage_independent_report', export_report)
        control(widgets.Text, 'Export output').value = str(tmp_path)
        export.click()
        app.manual_qa_wait_idle()
        assert exported[0].voltage_independent_finalized
        assert exported[0].plan is None
        assert exported[0].draft.partial_decisions == ()
        assert exported[0].voltage_independent_results is result.voltage_independent_results
        assert len(exported_paths) == 1 and exported_paths[0].is_file()
        _assert_independent_report_roundtrip(exported_paths[0], exported[0])
        if invalidate == 'source':
            control(widgets.Text, 'Source').value = 'changed-source'
        else:
            control(widgets.Textarea, 'Advanced overrides').value = '{"minimum_width_cm1": 0.75}'
            control(widgets.Button, 'Apply Advanced Overrides').click()
        assert run.disabled and export.disabled
        assert panel.layout.display == 'none'
        assert not image.value
    finally:
        release.set()
        app.manual_qa_wait_idle()
        app.close()
