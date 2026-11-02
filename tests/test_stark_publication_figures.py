from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core.stark_fit_figures import StarkFigureProfile, export_stark_fit_assets
from sers_core.stark_inference_figures import (
    build_stark_inference_figures, load_stark_figure_package,
    reference_center_table, stark_inference_panel_choices,
)


def inference_context():
    axes = [['matrix', spot, float(u).hex(), f'{spot}-{i}', 'candidate', 'component']
            for spot in ('spot-a', 'spot-b') for i, u in enumerate((-1, 0, 1))]
    covariance = (np.eye(6) + np.ones((6, 6)) * .2).tolist()
    centers = [99., 100., 101., 97., 100., 103.]
    bindings, slopes = [], []
    for spot, indices, value in (('spot-a', [0, 1, 2], 1.), ('spot-b', [3, 4, 5], 3.)):
        identity = ['region', 'matrix', 'choice', 'candidate', 'component', spot]
        bindings.append({'row_identity': identity, 'full_center_covariance_id': 'covariance',
            'target': {'reference_potential_v': None}, 'estimate': {'estimate_id': 'estimate-' + spot},
            'basis': {'center_axis_order': axes, 'member_axis_indices': indices,
                'original_centers_cm1': centers, 'identity_valid_mask': [True] * 6,
                'matrix_covariance_cm2': covariance, 'matrix_covariance_usable': True}})
        slopes.append(dict(zip(('region_id', 'matrix_id', 'selected_choice_id', 'candidate_id', 'component_id', 'spot_id'), identity),
            slope=value, standard_error=.2, interval_95=[value - .392, value + .392],
            voltage_count=3, status='available', method='native_weight_gls', uncertainty_unavailable_reason=None,
            inference={'target_id': 'target', 'confidence_level': .95, 'interval_status': 'available',
                'uncertainty_kind': 'conditional_fit_covariance', 'alignment_state': 'unresolved'}))
    observed = dict(mean=.5, interval=[.1, .9], confidence_level=.95, weights=[1.25, -.25],
        aggregate_kind='native_weight_gls', aggregate_target='observed_spot_slopes', interval_status='conditional_plugin')
    equal = dict(observed, mean=2., interval=[1., 3.], weights=[.5, .5], aggregate_kind='equal_observed_spot')
    population = {'mean': None, 'interval': None, 'diagnostic_interval': [-100., 100.],
        'interval_status': 'unsupported', 'target_scope': 'electrode_population', 'independent_electrode_count': None}
    hierarchy = {'region_id': 'region', 'summary': {'ordered_member_ids': [row['row_identity'] for row in bindings],
        'target_ids': ['target', 'target'], 'covariance_id': 'slope-covariance',
        'native_observed': observed, 'equal_observed': equal, 'population': population}}
    return {'analysis_result': {'region_results': [{'region': {'region_id': 'region'}, 'spot_slopes': slopes}]},
        'slope_bindings': bindings, 'trend_diagnostics': [], 'hierarchy_summaries': [hierarchy],
        'measured_diagnostics': {'status': 'not_run'}, 'coverage_evidence': [], 'parsed_native_basis': {}}


def test_reference_subtraction_uses_full_correlated_component_basis():
    binding = inference_context()['slope_bindings'][0]
    table = reference_center_table(binding, 'spot-a-0')
    np.testing.assert_allclose([row['display_value_cm1'] for row in table['rows']], [0., 1., 2.])
    np.testing.assert_allclose(table['transformed_covariance_cm2'], [[0, 0, 0], [0, 2, 1], [0, 1, 2]])
    assert np.shape(table['transform']) == (3, 6)
    assert table['rows'][0]['standard_error_cm1'] == 0.
    assert table['rows'][1]['standard_error_cm1'] == pytest.approx(np.sqrt(2))
    malformed = deepcopy(binding)
    malformed['basis']['center_axis_order'][0][5] = 'other-component'
    with pytest.raises(ValueError, match='full slope row identity'):
        reference_center_table(malformed, 'spot-a-0')


def test_missing_reference_and_covariance_are_absolute_and_unavailable():
    binding = inference_context()['slope_bindings'][0]
    binding['basis']['matrix_covariance_cm2'] = None
    table = reference_center_table(binding, 'unobserved-record')
    assert table['display_mode'] == 'absolute_center'
    assert [row['display_value_cm1'] for row in table['rows']] == [99., 100., 101.]
    assert all(row['standard_error_cm1'] is None and row['uncertainty_unavailable_reason'] for row in table['rows'])
    assert table['transformed_covariance_cm2'] is None


@pytest.mark.parametrize('mask', [None, [True], [1] * 6, ['unknown'] * 6])
def test_center_identity_validity_requires_explicit_full_boolean_mask(mask):
    binding = inference_context()['slope_bindings'][0]
    if mask is None:
        binding['basis'].pop('identity_valid_mask')
    else:
        binding['basis']['identity_valid_mask'] = mask
    with pytest.raises(ValueError, match='explicit boolean mask'):
        reference_center_table(binding)


def test_reference_covariance_rejects_wrong_dimensions_and_indefinite_matrix():
    binding = inference_context()['slope_bindings'][0]
    binding['basis']['matrix_covariance_cm2'] = [[1.]]
    with pytest.raises(ValueError, match='shape'):
        reference_center_table(binding)
    binding['basis']['matrix_covariance_cm2'] = np.diag([1, 1, 1, -1, 1, 1]).tolist()
    with pytest.raises(ValueError, match='positive semidefinite'):
        reference_center_table(binding)


def test_m3_actual_intervals_signed_weights_and_unsupported_population():
    context = inference_context()
    asset = build_stark_inference_figures(context, panel_ids=('M3',))[0]
    np.testing.assert_allclose(asset.figure.get_size_inches() * 25.4, [180, 145])
    spot_axis = asset.figure.axes[1]
    bars = [line for line in spot_axis.lines if str(line.get_gid()).startswith('interval:')]
    np.testing.assert_allclose(bars[0].get_xdata(), [.608, 1.392])
    weights = [row['weight'] for row in asset.source_rows if row['row_kind'] == 'aggregate_weight']
    assert weights == [1.25, -.25, .5, .5]
    assert asset.figure.axes[3].get_xlim()[0] < -.25
    summaries = [row for row in asset.source_rows if row['row_kind'] == 'summary']
    assert [row['value'] for row in summaries] == [.5, 2., None]
    assert summaries[-1]['interval'] is None
    assert summaries[-1]['source']['diagnostic_interval'] == [-100., 100.]
    assert 'unsupported' in [text.get_text() for text in asset.figure.axes[2].texts]
    assert asset.metadata['independent_electrode_count'] is None
    FigureCanvasAgg(asset.figure).draw()


def test_missing_spot_interval_does_not_draw_zero_width_bar():
    context = inference_context()
    slope = context['analysis_result']['region_results'][0]['spot_slopes'][0]
    slope['interval_95'] = None
    slope['inference']['interval_status'] = 'unavailable'
    slope['uncertainty_unavailable_reason'] = 'rank_deficient'
    asset = build_stark_inference_figures(context, panel_ids=('M3',))[0]
    assert len([line for line in asset.figure.axes[1].lines if str(line.get_gid()).startswith('interval:')]) == 1
    row = next(row for row in asset.source_rows if row['row_kind'] == 'spot_slope')
    assert row['interval'] is None and row['uncertainty_unavailable_reason'] == 'rank_deficient'


def test_mixed_reference_availability_never_mixes_center_origins():
    context = inference_context()
    identity = tuple(context['slope_bindings'][0]['row_identity'])
    asset = build_stark_inference_figures(context, panel_ids=('M3',), reference_record_ids={identity: 'spot-a-0'})[0]
    rows = [row for row in asset.source_rows if row['row_kind'] == 'center']
    assert all(row['display_mode'] == 'absolute_center' for row in rows)
    assert all(row['reference_unavailable_reason'] == 'group_reference_availability_differs_absolute_display' for row in rows)


@pytest.mark.parametrize('mutation', ['wrong_level', 'unsupported_spot', 'unsupported_population', 'unsupported_observed'])
def test_inconsistent_interval_contract_rejected(mutation):
    context = inference_context()
    if mutation == 'wrong_level':
        context['analysis_result']['region_results'][0]['spot_slopes'][0]['inference']['confidence_level'] = .9
    elif mutation == 'unsupported_spot':
        context['analysis_result']['region_results'][0]['spot_slopes'][0]['inference']['interval_status'] = 'unsupported'
    elif mutation == 'unsupported_population':
        context['hierarchy_summaries'][0]['summary']['population']['interval'] = [-1., 2.]
    else:
        context['hierarchy_summaries'][0]['summary']['native_observed']['interval_status'] = 'unsupported'
    with pytest.raises(ValueError):
        build_stark_inference_figures(context, panel_ids=('M3',))


def test_different_targets_stay_separate_and_each_group_selectable():
    context = inference_context()
    slopes = context['analysis_result']['region_results'][0]['spot_slopes']
    slopes[1]['inference']['target_id'] = 'different-target'
    choices = [row for row in stark_inference_panel_choices(context) if row['panel_id'] == 'M3']
    assert len(choices) == len({row['label'] for row in choices}) == 2
    for choice in choices:
        assets = build_stark_inference_figures(context, asset_keys=(choice['asset_key'],))
        assert len(assets) == 1
        assert len([row for row in assets[0].source_rows if row['row_kind'] == 'spot_slope']) == 1
        assert not [row for row in assets[0].source_rows if row['row_kind'] == 'summary']


def test_uncomputed_m4_and_supplement_omissions_are_explicit():
    asset = build_stark_inference_figures(inference_context(), panel_ids=('M4',))[0]
    assert asset.source_rows[0]['status'] == 'not_run'
    assert all(not ax.lines for ax in asset.figure.axes)
    omissions = {row['panel_id']: row for row in asset.metadata['supplement_availability']}
    assert set(omissions) == {'S1', 'S2', 'S3', 'S4', 'S5', 'S6'}
    assert omissions['S6']['status'] == 'omitted'
    assert omissions['S1']['status'] == 'companion_renderer'


def measured_context():
    context = inference_context()
    identity = {'region_id': 'region', 'matrix_id': 'matrix', 'spot_id': 'spot-a', 'component_id': 'component'}
    slopes = [{**identity, 'variant_id': name, 'slope_cm1_v': value, 'unavailable_reason': reason}
        for name, value, reason in (('shared', 1., None), ('unshared', 1.3, None), ('failed', None, 'fit_failed'))]
    sensitivity = [{**identity, 'variant_id': 'unshared', 'reference_variant_id': 'shared',
        'comparison_variant_id': 'unshared', 'comparison_slope_at_reference_weights': 1.2,
        'delta_slope': .3, 'center_at_reference_weights': .2, 'weight_at_comparison_centers': .1,
        'center_at_comparison_weights': .15, 'weight_at_reference_centers': .15, 'cross_term': -.05,
        'reference_linear_map': [-.5, 0, .5], 'comparison_linear_map': [-.6, .2, .4]}]
    lovo = [{**identity, 'variant_id': 'shared', 'scope': scope, 'removed_potential_v': voltage,
        'delta_slope_cm1_v': delta, 'removed_record_ids': ['repeat-0', 'repeat-1'],
        'unavailable_reason': 'refit_failed' if delta is None else None}
        for scope, voltage, delta in (('conditional_centers', -1., .1), ('conditional_centers', 0., .2),
            ('full_spectral_refit', -1., .3), ('full_spectral_refit', 0., None))]
    maps = [{**identity, 'variant_id': 'shared', 'record_id': str(i), 'potential_v': float(i - 1), 'residual_cm1': .1 * i} for i in range(3)]
    variants = [{'region_id': 'region', 'matrix_id': 'matrix', 'variant_id': row['variant_id'],
        'fit_success': row['slope_cm1_v'] is not None, 'likelihood_status': 'incomparable'} for row in slopes]
    shapes = [{'region_id': 'region', 'matrix_id': 'matrix', 'component_id': 'component', 'variant_id': variant,
        'potential_v': float(i - 1), 'fit_success': True, 'record_id': str(i),
        'fwhm_cm1': 4. + (i * .2 if variant == 'unshared' else 0), 'eta': .3,
        'asymmetry_parameter': 0., 'area': 10., 'area_bounds_cm1': [90., 110.],
        'area_definition': 'trapezoid_on_native_observed_ROI', 'component_fraction': .7}
        for variant in ('shared', 'unshared') for i in range(3)]
    context['measured_diagnostics'] = {'settings': {'reference_variant': 'shared'}, 'matrices': [{
        'region_id': 'region', 'matrix_id': 'matrix', 'information_criteria': [{'status': 'incomparable', 'reason': 'different_roi'}]}],
        'tables': {'slopes': slopes, 'sensitivity': sensitivity, 'lovo': lovo, 'maps': maps,
            'variants': variants, 'shapes': shapes, 'residuals': []}}
    return context


def test_m4_keeps_failed_variants_full_and_conditional_lovo_and_both_decompositions():
    asset = build_stark_inference_figures(measured_context(), panel_ids=('M4',))[0]
    variants = [row for row in asset.source_rows if row['row_kind'] == 'variant_native_projection']
    assert len(variants) == 3 and variants[-1]['slope_cm1_v'] is None
    assert all(row['interval'] is None for row in variants)
    lovo = [row for row in asset.source_rows if row['row_kind'] == 'lovo']
    assert len(lovo) == 4
    assert {row['scope'] for row in lovo} == {'conditional_centers', 'full_spectral_refit'}
    assert any(row['unavailable_reason'] == 'refit_failed' for row in lovo)
    assert all(row['removed_record_ids'] == ['repeat-0', 'repeat-1'] for row in lovo)
    sensitivity = next(row for row in asset.source_rows if row['row_kind'] == 'observed_reference_sensitivity')
    assert sensitivity['center_at_reference_weights'] + sensitivity['weight_at_comparison_centers'] == pytest.approx(sensitivity['delta_slope'])
    assert sensitivity['center_at_comparison_weights'] + sensitivity['weight_at_reference_centers'] == pytest.approx(sensitivity['delta_slope'])
    plotted = [float(value) for line in asset.figure.axes[0].lines for value in line.get_xdata()]
    assert 1.2 in plotted and 0. not in plotted
    FigureCanvasAgg(asset.figure).draw()


def test_failed_reference_diagnostics_explain_empty_panels_without_false_ticks():
    context = measured_context()
    tables = context['measured_diagnostics']['tables']
    tables['slopes'][0].update(slope_cm1_v=None, unavailable_reason='spectral_refit_failed')
    tables['maps'] = []
    tables['lovo'] = []
    tables['sensitivity'] = [{**tables['sensitivity'][0], **{key: None for key in (
        'comparison_slope_at_reference_weights', 'center_at_reference_weights', 'weight_at_comparison_centers',
        'center_at_comparison_weights', 'weight_at_reference_centers')}, 'reason': 'reference_fit_unavailable'}]
    asset = build_stark_inference_figures(context, panel_ids=('M4',))[0]
    FigureCanvasAgg(asset.figure).draw()
    for ax in asset.figure.axes[2:]:
        assert any('unavailable' in text.get_text().lower() for text in ax.texts)
        assert not ax.get_xticks().size and not ax.get_yticks().size
        assert not ax.lines
    assert 'spectral refit failed' in asset.figure.axes[2].texts[0].get_text()
    assert 'reference fit unavailable' in asset.figure.axes[3].texts[0].get_text()


def test_lovo_failure_count_is_outside_the_data_rectangle():
    asset = build_stark_inference_figures(measured_context(), panel_ids=('M4',))[0]
    ax = asset.figure.axes[1]
    canvas = FigureCanvasAgg(asset.figure)
    canvas.draw()
    assert '1/4 unavailable' in ax.get_title()
    assert ax.title.get_window_extent(canvas.get_renderer()).y0 >= ax.bbox.y1


def test_missing_recovery_values_are_explicit_not_an_empty_numeric_plot():
    context = inference_context()
    context['coverage_evidence'] = [{'scope': 'final', 'status': 'unavailable', 'receipt': {}}]
    asset = build_stark_inference_figures(context, panel_ids=('S4',))[0]
    FigureCanvasAgg(asset.figure).draw()
    ax = asset.figure.axes[2]
    assert any('unavailable' in text.get_text().lower() for text in ax.texts)
    assert not ax.get_xticks().size and not ax.get_yticks().size


def test_vertical_covariance_colorbar_does_not_acquire_horizontal_ticks():
    asset = build_stark_inference_figures(inference_context(), panel_ids=('S2',))[0]
    FigureCanvasAgg(asset.figure).draw()
    assert not asset.figure.axes[1].get_xticks().size


def test_s3_actual_challenger_shapes_are_not_shared_shape_validation():
    asset = build_stark_inference_figures(measured_context(), panel_ids=('S3',))[0]
    shapes = [row for row in asset.source_rows if row['row_kind'] == 'challenger_shape']
    assert len(shapes) == 6 and all(row['area_definition'] == 'trapezoid_on_native_observed_ROI' for row in shapes)
    np.testing.assert_allclose(asset.figure.axes[1].lines[1].get_ydata(), [4., 4.2, 4.4])
    assert 'imposed model constraints' in asset.caption
    assert any(row['status'] == 'incomparable' for row in asset.source_rows if row['row_kind'] == 'information_criteria_comparison')
    FigureCanvasAgg(asset.figure).draw()


def test_validation_coverage_keeps_denominators_and_mcse_separate_from_estimator_ci():
    from sers_core.stark_validation_protocol import TrialOutcome, summarize_trial_outcomes
    context = inference_context()
    metrics = summarize_trial_outcomes(('a', 'b', 'c', 'missing'), (
        TrialOutcome('a', True, 1., (.5, 1.5), 1.),
        TrialOutcome('b', True, 2., (1.6, 2.5), 1.),
        TrialOutcome('c', False, None, None, 1.)))
    context['coverage_evidence'] = [{'scope': 'development', 'measured_run_validation_supported': False,
        'receipt': {'summaries': [{'scenario_id': 'recovery', 'method': 'conditional_plugin', **metrics}], 'producer_id': 'fixture'}}]
    asset = build_stark_inference_figures(context, panel_ids=('S4',))[0]
    row = next(row for row in asset.source_rows if row['row_kind'] == 'validation_scenario')
    assert row['conditional_coverage']['value'] == .5
    assert row['conditional_coverage']['denominator'] == 2
    assert row['success_and_coverage']['value'] == .25
    assert row['success_and_coverage']['denominator'] == 4
    assert row['n_trials'] == 4 and row['n_missing_prediction'] == 1
    plotted = [float(v) for line in asset.figure.axes[1].lines for v in line.get_xdata()]
    assert .5 in plotted and .25 in plotted
    assert asset.metadata['monte_carlo_error_bars'] == '1 MCSE; not estimator CI'
    FigureCanvasAgg(asset.figure).draw()


def test_mixed_timestamp_conventions_stay_unknown_instead_of_inferred_timezone():
    context = inference_context()
    context['parsed_native_basis'] = {str(i): {'experimental_metadata': {'acquisition_time': stamp}, 'observed_potential_v': i}
        for i, stamp in enumerate(('2026-09-08T00:00:00', '2026-09-08T01:00:00+09:00'))}
    asset = build_stark_inference_figures(context, panel_ids=('S6',))[0]
    assert all(row['elapsed_seconds'] is None and row['unavailable_reason'] == 'mixed_timezone_conventions' for row in asset.source_rows)
    assert not asset.figure.axes[0].lines


def test_export_uses_exact_shared_pdf_svg_png_csv_caption_and_hashes(tmp_path):
    import csv
    from PIL import Image
    asset = build_stark_inference_figures(inference_context(), panel_ids=('M3',))[0]
    path = export_stark_fit_assets((asset,), tmp_path / 'figures', profile=StarkFigureProfile(dpi=100))
    manifest = json.loads(path.read_text(encoding='utf-8'))
    assert manifest['figures'][0]['physical_size_mm'] == [180., 145.]
    assert manifest['figures'][0]['table_sha256'] == asset.table_sha256
    assert {Path(row['path']).suffix for row in manifest['assets']} == {'.pdf', '.svg', '.png', '.csv', '.txt'}
    for row in manifest['assets']:
        output = path.parent / row['path']
        assert sha256(output.read_bytes()).hexdigest() == row['sha256']
        if output.suffix == '.csv':
            with output.open(encoding='utf-8', newline='') as stream:
                table = list(csv.DictReader(stream))
            first = next(row for row in table if row['row_kind'] == 'spot_slope')
            assert json.loads(first['interval']) == [.608, 1.392]
        if output.suffix == '.png':
            with Image.open(output) as image:
                assert image.size == (708, 570)


def test_multiline_title_survives_successive_vector_and_raster_exports():
    from io import BytesIO
    from PIL import Image
    asset = build_stark_inference_figures(measured_context(), panel_ids=('M4',))[0]
    figure = asset.figure
    for suffix in ('pdf', 'svg', 'png'):
        output = BytesIO()
        figure.savefig(output, format=suffix, dpi=300)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        title = figure._suptitle.get_window_extent(canvas.get_renderer())
        assert 0 < title.x0 < title.x1 < figure.bbox.width
        assert 0 < title.y0 < title.y1 < figure.bbox.height
        assert all(ax.title.get_window_extent(canvas.get_renderer()).y1 < title.y0
                   for ax in figure.axes[:2])
        if suffix == 'png':
            pixels = np.asarray(Image.open(output))
            assert np.all(pixels[:8, :, :3] == 255)


def test_portable_package_hash_verification_and_tamper_rejection(tmp_path, monkeypatch):
    context = inference_context()
    files = {'analysis_result': 'analysis-result.json', 'slope_bindings': 'slope-bindings.json',
        'trend_diagnostics': 'trend-diagnostics.json', 'hierarchy_summaries': 'hierarchy-summaries.json',
        'measured_diagnostics': 'measured-diagnostics.json', 'coverage_evidence': 'coverage-evidence.json',
        'parsed_native_basis': 'parsed-native-basis.json'}
    assets = {}
    for key, name in files.items():
        path = tmp_path / name
        path.write_text(json.dumps(context[key]), encoding='utf-8')
        assets[name] = sha256(path.read_bytes()).hexdigest()
    manifest = {'schema_version': 'sers-stark-publication-run/v1', 'assets': assets}
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    manifest['package_content_id'] = sha256(canonical.encode()).hexdigest()
    (tmp_path / 'package-manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    original_read = Path.read_bytes
    reads = {}
    def read_once(path):
        reads[path] = reads.get(path, 0) + 1
        if reads[path] > 1:
            return b'[]'
        return original_read(path)
    monkeypatch.setattr(Path, 'read_bytes', read_once)
    loaded = load_stark_figure_package(tmp_path)
    assert loaded['slope_bindings'] == context['slope_bindings']
    assert all(count == 1 for count in reads.values())
    monkeypatch.setattr(Path, 'read_bytes', original_read)
    (tmp_path / 'slope-bindings.json').write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='artifact mismatch'):
        load_stark_figure_package(tmp_path)


def test_tiny_negative_covariance_diagonal_has_explicit_unavailable_reason():
    binding = inference_context()['slope_bindings'][0]
    covariance = np.eye(6)
    covariance[0, 0] = -1e-12
    binding['basis']['matrix_covariance_cm2'] = covariance.tolist()
    row = reference_center_table(binding)['rows'][0]
    assert row['standard_error_cm1'] is None
    assert row['uncertainty_unavailable_reason'] == 'transformed_covariance_negative_diagonal'


def test_partial_membership_summary_is_not_presented_as_full_group_summary():
    context = inference_context()
    context['hierarchy_summaries'][0]['summary']['ordered_member_ids'] = context['hierarchy_summaries'][0]['summary']['ordered_member_ids'][:1]
    asset = build_stark_inference_figures(context, panel_ids=('M3',))[0]
    assert len([row for row in asset.source_rows if row['row_kind'] == 'spot_slope']) == 2
    assert not [row for row in asset.source_rows if row['row_kind'] == 'summary']


def covariance_subset_context():
    """Three SPOTs of one band; spot-b has no slope covariance, so the group falls back."""
    spots = ('spot-a', 'spot-b', 'spot-c')
    axes = [['matrix', spot, float(u).hex(), f'{spot}-{i}', 'candidate', 'component']
            for spot in spots for i, u in enumerate((-1, 0, 1))]
    covariance = (np.eye(9) + np.ones((9, 9)) * .2).tolist()
    centers = [99., 100., 101., 97., 100., 103., 98., 100., 102.]
    bindings, slopes = [], []
    for index, (spot, value) in enumerate(zip(spots, (1., 3., 2.))):
        identity = ['region', 'matrix', 'choice', 'candidate', 'component', spot]
        bindings.append({'row_identity': identity, 'full_center_covariance_id': 'covariance',
            'target': {'reference_potential_v': None}, 'estimate': {'estimate_id': 'estimate-' + spot},
            'basis': {'center_axis_order': axes, 'member_axis_indices': [3 * index, 3 * index + 1, 3 * index + 2],
                'original_centers_cm1': centers, 'identity_valid_mask': [True] * 9,
                'matrix_covariance_cm2': covariance, 'matrix_covariance_usable': True}})
        row = dict(zip(('region_id', 'matrix_id', 'selected_choice_id', 'candidate_id', 'component_id', 'spot_id'), identity),
            slope=value, standard_error=.2, interval_95=[value - .392, value + .392],
            voltage_count=3, status='slope_included', method='correlated_gls', uncertainty_unavailable_reason=None,
            inference={'target_id': 'target', 'confidence_level': .95, 'interval_status': 'available',
                'uncertainty_kind': 'conditional_fit_covariance', 'alignment_state': 'unresolved'})
        if spot == 'spot-b':  # descriptive slope only: its fit had no usable center covariance
            row.update(standard_error=None, interval_95=None, status='slope_ci_unavailable', method='descriptive_ols',
                       uncertainty_unavailable_reason='correlated_center_covariance_unavailable',
                       inference={'target_id': 'target', 'confidence_level': None, 'interval_status': 'unavailable',
                                  'uncertainty_kind': 'none', 'alignment_state': 'unresolved'})
        slopes.append(row)
    members = [row['row_identity'] for row in bindings]
    fallback = dict(mean=2., interval=None, confidence_level=None, weights=[1 / 3] * 3,
        aggregate_kind='equal_observed_fallback', aggregate_target='observed_spot_slopes', interval_status='unavailable')
    equal = dict(fallback, aggregate_kind='equal_observed_spot')
    population = {'mean': None, 'interval': None, 'diagnostic_interval': None,
        'interval_status': 'unsupported', 'target_scope': 'electrode_population', 'independent_electrode_count': None}
    subset = {'scope': 'covariance_bearing_spots', 'ordered_member_ids': [members[0], members[2]],
        'input': {'ordered_member_ids': [members[0], members[2]], 'target_ids': ['target'] * 2,
                  'slopes': [1., 2.], 'covariance_id': 'subset-covariance'},
        'omitted_member_ids': [members[1]], 'omitted_reasons': ['correlated_center_covariance_unavailable'],
        'covariance_id': 'subset-covariance', 'native_observed': dict(mean=1.4, interval=[1., 1.8],
            confidence_level=.95, weights=[.6, .4], aggregate_kind='native_weight_gls',
            aggregate_target='covariance_bearing_observed_spot_slopes', interval_status='conditional_plugin')}
    hierarchy = {'region_id': 'region', 'covariance_subset': subset, 'summary': {'ordered_member_ids': members,
        'target_ids': ['target'] * 3, 'covariance_id': None,
        'native_observed': fallback, 'equal_observed': equal, 'population': population}}
    return {'analysis_result': {'region_results': [{'region': {'region_id': 'region'}, 'spot_slopes': slopes}]},
        'slope_bindings': bindings, 'trend_diagnostics': [], 'hierarchy_summaries': [hierarchy],
        'measured_diagnostics': {'status': 'not_run'}, 'coverage_evidence': [], 'parsed_native_basis': {}}


def test_m3_shows_covariance_spot_gls_beside_the_group_fallback():
    context = covariance_subset_context()
    asset = build_stark_inference_figures(context, panel_ids=('M3',))[0]
    summaries = [row for row in asset.source_rows if row['row_kind'] == 'summary']
    # The subset row follows both whole-group rows so it is not read as the group's interval.
    assert [row['label'] for row in summaries] == ['Equal fallback\n(group covariance incomplete)', 'Equal observed',
        'Population target', 'GLS, covariance-available\nSPOTs only (2 of 3)']
    group, subset = summaries[0], summaries[3]
    assert group['interval'] is None and group['observed_spot_count'] == 3 and len(group['target_ids']) == 3
    assert subset['interval'] == [1., 1.8] and subset['marker'] == 'D'
    assert subset['interval_label'] == '95% conditional plug-in, subset only'
    assert subset['observed_spot_count'] == 2 and subset['covariance_id'] == 'subset-covariance'
    assert [row[-1] for row in subset['ordered_member_ids']] == ['spot-a', 'spot-c']
    assert len(subset['target_ids']) == 2
    assert [row[-1] for row in subset['omitted_member_ids']] == ['spot-b']
    assert subset['omitted_reasons'] == ['correlated_center_covariance_unavailable']
    assert subset['target_kind'] == 'covariance_bearing_observed_spot_slopes'
    # The publication graph needs a receipt, members and value/interval on every summary row.
    assert all(isinstance(row['source'], dict) and row['ordered_member_ids'] and {'value', 'interval'} <= set(row)
               for row in summaries)
    weights = [(row['summary_kind'], row['member_id'][-1], row['weight'])
               for row in asset.source_rows if row['row_kind'] == 'aggregate_weight']
    assert {row['covariance_id'] for row in asset.source_rows if row['row_kind'] == 'aggregate_weight'
            and row['summary_kind'] == 'native_weight_gls_covariance_subset'} == {'subset-covariance'}
    assert {row['covariance_id'] for row in asset.source_rows if row['row_kind'] == 'aggregate_weight'
            and row['summary_kind'] != 'native_weight_gls_covariance_subset'} == {None}
    assert [item for item in weights if item[0] == 'native_weight_gls_covariance_subset'] == [
        ('native_weight_gls_covariance_subset', 'spot-a', .6), ('native_weight_gls_covariance_subset', 'spot-c', .4)]
    legend = [text.get_text() for text in asset.figure.legends[0].get_texts()]
    assert 'GLS weights, covariance-available SPOTs only' in legend
    assert 'pools 2 of 3 SPOTs and leaves out spot-b (spot-b: no usable center covariance' in asset.caption
    assert 'fit outcome' in asset.caption and 'does not account for how it was selected' in asset.caption
    assert 'not an interval for the whole group' in asset.caption
    FigureCanvasAgg(asset.figure).draw()

    del context['hierarchy_summaries'][0]['covariance_subset']
    plain = build_stark_inference_figures(context, panel_ids=('M3',))[0]
    assert [row['label'] for row in plain.source_rows if row['row_kind'] == 'summary'] == [
        'Equal fallback (covariance absent)', 'Equal observed', 'Population target']
    assert 'covariance-available' not in plain.caption


@pytest.mark.parametrize('mutation, message', [
    ('no_omitted', 'split its group'), ('overlap', 'split its group'), ('single_covered', 'split its group'),
    ('foreign_member', 'split its group'), ('no_interval', 'native GLS interval'),
    ('fallback_kind', 'native GLS interval'), ('wrong_scope', 'declared scope'),
    ('missing_scope', 'declared scope'), ('missing_reasons', 'reason for each omitted'),
    ('empty_reason', 'reason for each omitted'), ('input_mismatch', 'input must match'),
    ('beside_full_gls', 'only accompanies a group without slope covariance'),
    ('beside_group_covariance', 'only accompanies a group without slope covariance'),
    ('duplicate_covered', 'split its group'), ('duplicate_omitted', 'split its group'),
    ('target_count', 'input must match'), ('target_mismatch', 'input must match'),
    ('covariance_id_mismatch', 'input must match'), ('reason_count', 'reason for each omitted'),
    ('slope_mismatch', 'covered SPOT slopes'), ('covered_without_interval', 'covered SPOT slopes'),
    ('reason_vs_row', 'agree with the omitted SPOT row'), ('weights_missing', 'interval and weights'),
])
def test_covariance_spot_summary_must_match_its_group_and_carry_an_interval(mutation, message):
    context = covariance_subset_context()
    subset = context['hierarchy_summaries'][0]['covariance_subset']
    summary = context['hierarchy_summaries'][0]['summary']
    members = summary['ordered_member_ids']
    if mutation == 'no_omitted':
        subset['ordered_member_ids'], subset['omitted_member_ids'] = members, []
    elif mutation == 'overlap':
        subset['omitted_member_ids'] = [members[1], members[2]]
    elif mutation == 'single_covered':
        subset['ordered_member_ids'], subset['omitted_member_ids'] = [members[0]], members[1:]
    elif mutation == 'foreign_member':
        subset['omitted_member_ids'] = [members[1][:5] + ['spot-z']]
    elif mutation == 'no_interval':
        subset['native_observed']['interval'] = None
    elif mutation == 'fallback_kind':
        subset['native_observed']['aggregate_kind'] = 'equal_observed_fallback'
    elif mutation == 'wrong_scope':
        subset['scope'] = 'something_else'
    elif mutation == 'missing_scope':
        del subset['scope']
    elif mutation == 'missing_reasons':
        del subset['omitted_reasons']
    elif mutation == 'empty_reason':
        subset['omitted_reasons'] = ['']
    elif mutation == 'input_mismatch':
        subset['input']['ordered_member_ids'] = [members[2], members[0]]
    elif mutation == 'duplicate_covered':
        subset['ordered_member_ids'] = subset['input']['ordered_member_ids'] = [members[0], members[0], members[2]]
    elif mutation == 'duplicate_omitted':
        subset['omitted_member_ids'] = [members[1], members[1]]
    elif mutation == 'target_count':
        subset['input']['target_ids'] = ['target'] * 3
    elif mutation == 'target_mismatch':
        subset['input']['target_ids'] = ['target', 'other-target']
    elif mutation == 'covariance_id_mismatch':
        subset['input']['covariance_id'] = 'another-covariance'
    elif mutation == 'reason_count':
        subset['omitted_reasons'] = ['correlated_center_covariance_unavailable'] * 2
    elif mutation == 'slope_mismatch':
        subset['input']['slopes'] = [1., 2.5]
    elif mutation == 'covered_without_interval':
        context['analysis_result']['region_results'][0]['spot_slopes'][2]['interval_95'] = None
    elif mutation == 'reason_vs_row':
        subset['omitted_reasons'] = ['joint_slope_covariance_unusable']
    elif mutation == 'weights_missing':
        subset['native_observed']['weights'] = []
    elif mutation == 'beside_full_gls':
        summary['native_observed'] = dict(summary['native_observed'], aggregate_kind='native_weight_gls')
    else:
        summary['covariance_id'] = 'group-covariance'
    with pytest.raises(ValueError, match=message):
        build_stark_inference_figures(context, panel_ids=('M3',))


def test_coverage_receipt_region_binding_and_global_scope_are_explicit():
    context = inference_context()
    context['analysis_result']['region_results'].append({'region': {'region_id': 'second'}, 'spot_slopes': []})
    context['coverage_evidence'] = [{'scope': 'development', 'region_id': 'second', 'receipt': {}},
        {'scope': 'final', 'receipt': {}}]
    choices = [row for row in stark_inference_panel_choices(context) if row['panel_id'] == 'S4']
    assert len(choices) == 2
    assert next(row for row in choices if row['group'][0] == 0)['region_id'] == 'second'
    global_choice = next(row for row in choices if row['group'][0] == 1)
    assert 'package-level' in global_choice['label']
    assets = build_stark_inference_figures(context, panel_ids=('S4',))
    assert {asset.region_id for asset in assets} == {'package', 'second'}
    assert next(asset for asset in assets if asset.region_id == 'package').metadata['validation_region_id'] is None
