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
    AnalysisConfig, acquisition_profile_sha256, analysis_plan_content_sha256, build_analysis_plan_draft,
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
    # Historical v1 evidence is constructed with its original policy identity;
    # the v2 producer must never emit a new no-eligible independent result.
    v2_recommendation = replace(
        recommendation, status='fit_failed', assessments=tuple(
            replace(item, rejection_reasons=()) for item in assessments
        ),
    )
    draft = build_analysis_plan_draft(
        lifecycle='assessed', acquisition_profile=profile,
        candidates=CandidateSet((1900., 2120.), (candidate,), profile.discovery,
                                tuple(item.filepath for item in raw_records),
                                record_digests=record_content_digests(raw_records)),
        selected_regions=(region,), recommendations=(v2_recommendation,), preprocessing_provenance=provenance,
    )
    draft = replace(draft, schema_version=1, recommendations=(recommendation,))
    draft = replace(draft, content_sha256=analysis_plan_content_sha256(draft))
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
    draft = replace(result.draft, preprocessing_provenance=())
    draft = replace(draft, content_sha256=analysis_plan_content_sha256(draft))
    with pytest.raises(ValueError, match='preprocessing provenance'):
        replace(result, draft=draft)


@pytest.mark.parametrize('finalized', [False, True])
def test_independent_inspector_preserves_native_curves_and_does_not_join_ambiguous_points(finalized):
    result = independent_result()
    if finalized:
        result = replace(result, voltage_independent_finalized=True)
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
def test_tk_archived_independent_result_cannot_start_new_final_or_export(monkeypatch, tmp_path, invalidate):
    result = independent_result()
    app = object.__new__(SersGuiApp)
    app.state = create_gui_state(tk.Tcl(), str(tmp_path))
    app.state.workflow.draft = result.draft
    app.state.last_result = result
    app.cancel_event = threading.Event()
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    assert not app.controller.can_run
    dispatched = []
    errors = []
    monkeypatch.setattr('sers_local_gui.app.messagebox.showerror', lambda *_args: errors.append(_args))
    app._start = lambda *_args: dispatched.append(_args)
    app.run_final()
    assert not dispatched and errors
    if invalidate == 'source':
        app.controller.invalidate_for_source_change('changed-source')
    else:
        app.controller.apply_advanced_overrides({'minimum_width_cm1': .75})
    assert app.state.last_result is None

def test_notebook_controller_requires_reselection_after_failed_v2_fit():
    from sers_core.explorer_redesign import build_staged_explorer_controller

    historical = independent_result()
    failed = replace(historical.draft, schema_version=2,
        recommendations=(replace(historical.draft.recommendations[0],
            status='fit_failed', assessments=tuple(replace(item, rejection_reasons=())
                for item in historical.draft.recommendations[0].assessments)),))
    failed = replace(failed, content_sha256=analysis_plan_content_sha256(failed))
    controller = build_staged_explorer_controller(
        mode='advanced', acquisition_profile=failed.acquisition_profile,
        discover_candidates=lambda *_: failed.candidates,
        assess_regions=lambda *_: replace(historical, draft=failed, voltage_independent_results=()),
    )
    controller._publish(failed)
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


def test_notebook_cannot_decide_failed_model_as_independent_fallback():
    from sers_core.explorer_redesign import build_staged_explorer_controller

    result = independent_result()
    controller = build_staged_explorer_controller(
        mode='advanced', acquisition_profile=result.draft.acquisition_profile,
        discover_candidates=lambda *_: result.draft.candidates,
        assess_regions=lambda *_: result,
    )
    with pytest.raises(ValueError):
        controller.decide('band', ModelChoice('pseudo_voigt', 1))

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
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(error, file=sys.stderr)
        raise SystemExit(77)
    root.withdraw()
    app = SersGuiApp(SimpleNamespace(
        DEFAULT_DATA_ROOT=str(tmp_path), GUI_RECOVERY_PATH=tmp_path / 'recovery.json',
    ), root)
    try:
        assert not hasattr(app.controls, 'widen_button')
        assert not hasattr(app.controls, 'refit_button')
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
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(error, file=sys.stderr)
        raise SystemExit(77)
    root.withdraw()
    app = SersGuiApp(SimpleNamespace(
        DEFAULT_DATA_ROOT=str(tmp_path), GUI_RECOVERY_PATH=tmp_path / 'recovery.json',
    ), root)
    try:
        app.state.base_dir_var.set(str(tmp_path))
        app.state.workflow.draft = independent_result().draft
        app.controller.sync_decision_controls()
        app._update_buttons()
        assert app.controls.run_button.instate(('disabled',))
        assert app.controls.export_button.instate(('disabled',))
        assert not app.state.workflow.decision_choices_var.get()
    finally:
        app.shutdown()


@pytest.mark.parametrize('invalidate', ['source', 'profile'])
def test_notebook_actual_final_button_preserves_diagnostic_scope_and_export(monkeypatch, tmp_path, invalidate):
    from sers_core.explorer_redesign import build_staged_explorer_controller

    result = independent_result()
    controller = build_staged_explorer_controller(
        mode='advanced', acquisition_profile=result.draft.acquisition_profile,
        discover_candidates=lambda *_: result.draft.candidates,
        assess_regions=lambda *_: result,
    )
    with pytest.raises(ValueError):
        controller.promote()
    if invalidate == 'source':
        controller.invalidate_for_source_change(('different-source',))
    else:
        controller.invalidate_for_source_change(('changed-profile',))
    assert controller.result is None
