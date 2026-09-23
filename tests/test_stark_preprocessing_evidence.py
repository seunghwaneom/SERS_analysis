from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core.config import analysis_plan_content_sha256
from sers_core.pipeline import _prepare_staged_working_records
from sers_core.publication_provenance import ProvenanceGraph, ProvenanceNode
from sers_core.reporting import write_report_manifest
from sers_core.stark_fit_figures import StarkFigureProfile, build_stark_fit_figures, export_stark_fit_assets
from sers_core.stark_preprocessing_evidence import preprocessing_source_tables
from sers_core.stark_publication_graph import build_package_graph
from sers_core.stark_publication_run import _methods, _write_tables
from tests.test_stark_publication_graph import _fixture, _rewrite_figure_source
from tests.test_stark_publication_run import config_for
from tests.test_reporting import _staged_reporting_result


def complete_stark_fixture_assessment(fixture):
    """Keep the synthetic publication fixture's v2 comparison complete."""
    result = fixture.result
    original = result.plan.recommendations[0]
    comparison = _staged_reporting_result(result.raw_records[0].filepath).plan.recommendations[0]
    assessments = (
        replace(original.assessments[0], matrix_fit_provenance=()),
        original.assessments[1],
        replace(comparison.assessments[2], matrix_fit_provenance=original.assessments[0].matrix_fit_provenance),
        comparison.assessments[3],
    )
    recommendation = replace(original, assessments=assessments)
    plan = replace(result.plan, recommendations=(recommendation,))
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    fixture.result = replace(result, plan=plan, region_results=(
        replace(result.region_results[0], recommendation=recommendation),
    ))
    return fixture


def preprocessing_fixture(directory):
    fixture = complete_stark_fixture_assessment(_fixture(directory))
    config = replace(config_for(fixture.result), despike_enabled=True,
                     spectrum_normalization='minmax', endpoint_leveling_enabled=True)
    records = []
    for i, record in enumerate(fixture.result.raw_records):
        x = np.arange(2100., 2300.1, .5)
        y = 150. + (0.15 + i * .03) * (x - 2200.)
        y += 90. * np.exp(-.5 * ((x - 2230.) / 4.)**2)
        y += np.random.default_rng(i).normal(0., .1, len(x))
        y[40] += 500.
        if i == 0:
            y[80] += 600.
        np.savetxt(record.filepath, np.column_stack((x, y)), fmt='%.17g')
        records.append(replace(record, wavenumbers=x, intensities=y))
        basis = fixture.kwargs['parsed_basis'][record.filepath]
        basis.update(raw_sha256=sha256(Path(record.filepath).read_bytes()).hexdigest(),
            sample_count=len(x), native_grid_sha256=sha256(x.astype('<f8').tobytes()).hexdigest(),
            native_intensity_sha256=sha256(y.astype('<f8').tobytes()).hexdigest())
    working = _prepare_staged_working_records(records, config, config.acquisition_profile, cancel_check=None)
    fits = []
    for fit, record in zip(fixture.result.region_results[0].fits, working, strict=True):
        indices = np.searchsorted(record.wavenumbers, fit.x_roi)
        baseline = np.full_like(fit.x_roi, .1)
        fit = replace(fit, x_corrected=fit.x_roi.copy(), baseline=baseline,
                      y_corrected=record.intensities[indices] - baseline,
                      y_roi=record.intensities[indices] - baseline)
        fits.append(fit)
    region = replace(fixture.result.region_results[0], fits=tuple(fits), spot_slopes=(),
                     aggregate_slopes=(), slope_covariance=None)
    fixture.result = replace(fixture.result, raw_records=tuple(records), records=tuple(working), region_results=(region,))
    fixture.kwargs['bindings'] = []
    fixture.protocol.config = config
    fixture.protocol.payload['analysis_config'] = asdict(config)
    fixture.protocol.source_path.write_text(json.dumps(fixture.protocol.payload), encoding='utf-8')
    fixture.protocol.source_sha256 = sha256(fixture.protocol.source_path.read_bytes()).hexdigest()
    return fixture


def exported_preprocessing_case(directory):
    fixture = preprocessing_fixture(directory)
    profile = StarkFigureProfile(width_mm=200, height_mm=150, dpi=90)
    assets = build_stark_fit_figures(fixture.result, panel_ids=('P0',), profile=profile)
    manifest = export_stark_fit_assets(assets, directory / 'figures', profile=profile)
    exported = json.loads(manifest.read_text(encoding='utf-8'))
    receipt = {'schema_version': 1, 'style': asdict(profile),
        'figures': [{**entry, 'source_rows': json.loads(json.dumps(asset.source_rows))}
                    for entry, asset in zip(exported['figures'], assets, strict=True)],
        'assets': [{**entry, 'path': 'figures/' + entry['path']} for entry in exported['assets']],
        'manifest_path': 'figures/manifest.json', 'manifest_sha256': sha256(manifest.read_bytes()).hexdigest()}
    return SimpleNamespace(fixture=fixture, directory=directory / 'figures', assets=assets, receipt=receipt)


def write_graph(case, output, *, tables=()):
    fixture = case.fixture
    return write_report_manifest(fixture.result, output,
        assets={'publication_figures': tuple(case.directory.iterdir()), 'exact_data': tuple(tables)},
        provenance_graph=lambda manifest: build_package_graph(manifest, fixture.result,
            fixture.protocol, **fixture.kwargs, figure_exports=case.receipt))


def test_full_range_stage_rows_and_P0_artists_preserve_units_and_selection(tmp_path, monkeypatch):
    fixture = preprocessing_fixture(tmp_path)
    import scipy.optimize
    monkeypatch.setattr(scipy.optimize, 'least_squares', lambda *a, **kw: pytest.fail('renderer refitted'))
    tables = preprocessing_source_tables(fixture.result)
    assert len(tables['preprocessing_audit']) == 12
    assert len(tables['preprocessing_native']) == 12 * 401
    assert sum(row['spike_corrected'] for row in tables['preprocessing_native']) >= 13
    record = fixture.result.raw_records[0]
    rows = [row for row in tables['preprocessing_native'] if row['record_id'] == record.filepath]
    np.testing.assert_array_equal([row['raw_intensity'] for row in rows], record.intensities)
    assert min(row['x'] for row in rows) < fixture.result.region_results[0].region.bounds_cm1[0]
    assert max(row['x'] for row in rows) > fixture.result.region_results[0].region.bounds_cm1[1]
    assert max(row['leveled_intensity'] for row in rows) > 100
    assert max(row['working_intensity'] for row in rows) == pytest.approx(1.)
    asset = build_stark_fit_figures(fixture.result, panel_ids=('P0',))[0]
    assert asset.metadata['all_record_count'] == 12
    assert len(asset.metadata['record_ids']) == 2
    assert asset.figure.axes[0].get_xlim() == (2100., 2300.)
    assert len(asset.figure.axes[1].patches) == 2
    for axis in asset.figure.axes:
        for line in axis.lines:
            identity, field = line.get_gid().rsplit(':', 1)
            kind = 'preprocessing_baseline_context' if field in {'baseline_intensity', 'baseline_corrected_intensity'} or axis.get_title().startswith('C') else 'preprocessing_native'
            expected = [row for row in asset.source_rows if row['record_id'] == identity and row['row_kind'] == kind]
            np.testing.assert_array_equal(line.get_ydata(), [row[field] for row in expected])
    FigureCanvasAgg(asset.figure).draw()


def test_source_tables_cover_all_45_observed_records(tmp_path):
    fixture = preprocessing_fixture(tmp_path)
    raw, working = [], []
    for i in range(45):
        path = f'full-record-{i:02d}'
        raw.append(replace(fixture.result.raw_records[i % 12], filepath=path))
        working.append(replace(fixture.result.records[i % 12], filepath=path))
    result = replace(fixture.result, raw_records=tuple(raw), records=tuple(working),
                     region_results=tuple(replace(region, fits=()) for region in fixture.result.region_results))
    tables = preprocessing_source_tables(result)
    assert len(tables['preprocessing_audit']) == 45
    assert len(tables['preprocessing_native']) == 45 * 401
    assert {row['record_id'] for row in tables['preprocessing_native']} == {record.filepath for record in raw}


def test_preprocessing_graph_links_replayed_batch_without_attesting_original_fits(tmp_path):
    case = exported_preprocessing_case(tmp_path)
    tables = preprocessing_source_tables(case.fixture.result)
    entries = _write_tables(tmp_path / 'tables', tables)
    manifest = write_graph(case, tmp_path / 'report', tables=[tmp_path / item['path'] for item in entries])
    graph = ProvenanceGraph.from_dict(manifest['provenance']['graph'])
    producer = next(node for node in graph.nodes if node.kind == 'preprocessing_run')
    assert producer.payload['verification_scope'] == 'internal_consistency'
    assert len(producer.payload['ordered_record_evidence']) == 12
    assert len([node for node in graph.nodes if node.kind == 'exact_table' and producer.node_id in node.parent_ids]) == 4
    assert all(node.payload['primary_source_attestation'] == 'unavailable'
               for node in graph.nodes if node.kind == 'fit_run')
    panel = next(node for node in graph.nodes if node.kind == 'figure_panel')
    assert not panel.payload['estimate_ids']
    assert ProvenanceGraph.from_dict(graph.to_dict()).to_dict() == graph.to_dict()


@pytest.mark.parametrize('mutation', ['value', 'deleted', 'duplicated', 'reordered', 'marker'])
def test_coherently_rehashed_P0_source_tampering_rejected(tmp_path, mutation):
    case = exported_preprocessing_case(tmp_path)
    entry = case.receipt['figures'][0]
    rows = entry['source_rows']
    index = next(i for i, row in enumerate(rows) if row['row_kind'] == 'preprocessing_native')
    if mutation == 'value':
        rows[index]['leveled_intensity'] += 1.
    elif mutation == 'marker':
        rows[index]['spike_corrected'] = not rows[index]['spike_corrected']
    elif mutation == 'deleted':
        rows.pop(index)
    elif mutation == 'duplicated':
        rows.append(deepcopy(rows[index]))
    else:
        rows[-2], rows[-1] = rows[-1], rows[-2]
    _rewrite_figure_source(case.directory, case.receipt, entry)
    with pytest.raises(ValueError, match='P0 preprocessing source rows'):
        write_graph(case, tmp_path / 'report')


def test_coherently_rehashed_all_record_table_tampering_rejected(tmp_path):
    case = exported_preprocessing_case(tmp_path)
    tables = deepcopy(preprocessing_source_tables(case.fixture.result))
    tables['preprocessing_native'][0]['despiked_intensity'] += 1.
    entries = _write_tables(tmp_path / 'tables', tables)
    with pytest.raises(ValueError, match='Exact preprocessing table differs'):
        write_graph(case, tmp_path / 'report', tables=[tmp_path / item['path'] for item in entries])


def test_graph_rejects_retained_working_values_or_frozen_settings_that_differ(tmp_path):
    case = exported_preprocessing_case(tmp_path)
    record = case.fixture.result.records[0]
    saved = record.intensities[20]
    record.intensities[20] = saved + 1.
    with pytest.raises(ValueError, match='replay differs'):
        write_graph(case, tmp_path / 'report')
    record.intensities[20] = saved
    case.fixture.protocol.config = replace(case.fixture.protocol.config,
                                                   endpoint_leveling_enabled=False)
    with pytest.raises(ValueError, match='configuration differs'):
        write_graph(case, tmp_path / 'report')


@pytest.mark.parametrize('mutate_payload', [False, True])
def test_coherent_config_and_working_replay_cannot_override_frozen_bytes(tmp_path, mutate_payload):
    case = exported_preprocessing_case(tmp_path)
    changed = replace(case.fixture.protocol.config, endpoint_leveling_enabled=False)
    case.fixture.protocol.config = changed
    case.fixture.result.records = tuple(_prepare_staged_working_records(
        list(case.fixture.result.raw_records), changed, changed.acquisition_profile, cancel_check=None))
    if mutate_payload:
        case.fixture.protocol.payload['analysis_config'] = asdict(changed)
    with pytest.raises(ValueError, match='configuration differs'):
        write_graph(case, tmp_path / 'report')


def test_methods_disclose_order_and_uncertainty_limits(tmp_path):
    fixture = preprocessing_fixture(tmp_path)
    text = _methods(fixture.protocol, fixture.result, [], 'synthetic', 'provided_current_result')
    assert text.index('original full native grid') < text.index('endpoint')
    assert 'preprocessing-estimation uncertainty' in text
    assert 'no spectral solver refit' in text


def test_legacy_descending_raw_remains_unavailable_and_keeps_native_indices(tmp_path):
    fixture = _fixture(tmp_path)
    raw = fixture.result.raw_records[0]
    raw = replace(raw, wavenumbers=raw.wavenumbers[::-1].copy(),
                  intensities=raw.intensities[::-1].copy())
    fixture.result.raw_records = (raw, *fixture.result.raw_records[1:])
    tables = preprocessing_source_tables(fixture.result)
    audit = next(row for row in tables['preprocessing_audit'] if row['record_id'] == raw.filepath)
    rows = [row for row in tables['preprocessing_native'] if row['record_id'] == raw.filepath]
    assert audit['status'] == 'unavailable'
    assert [row['native_index'] for row in rows] == list(range(len(rows) - 1, -1, -1))
    np.testing.assert_array_equal([row['raw_intensity'] for row in rows], raw.intensities[::-1])
    assert all(row['despiked_intensity'] is None for row in rows)


def test_baseline_context_depends_on_retained_fit_receipt(tmp_path):
    case = exported_preprocessing_case(tmp_path)
    entries = _write_tables(tmp_path / 'tables', preprocessing_source_tables(case.fixture.result))
    manifest = write_graph(case, tmp_path / 'report', tables=[tmp_path / item['path'] for item in entries])
    graph = ProvenanceGraph.from_dict(manifest['provenance']['graph'])
    fits = [node for node in graph.nodes if node.kind == 'fit_run']
    contexts = [node for node in graph.nodes if node.kind == 'exact_table' and (
        node.payload['source_table'] == 'preprocessing_baseline_context' or node.payload['source_table'].startswith('001-P0'))]
    assert len(contexts) == 2
    assert all(any(fit.node_id in table.parent_ids for fit in fits) for table in contexts)
    invalidated = graph.invalidated([fit.node_id for fit in fits])
    assert all(invalidated.by_id[table.node_id].status == 'stale' for table in contexts)


@pytest.mark.parametrize('missing', ['settings', 'ordered_record_evidence', 'verification_scope'])
def test_serialized_preprocessing_producer_requires_its_evidence(tmp_path, missing):
    case = exported_preprocessing_case(tmp_path)
    manifest = write_graph(case, tmp_path / 'report')
    graph = ProvenanceGraph.from_dict(manifest['provenance']['graph'])
    node = next(node for node in graph.nodes if node.kind == 'preprocessing_run')
    payload = node.to_dict()['payload']
    payload.pop(missing)
    with pytest.raises(ValueError):
        ProvenanceNode('preprocessing_run', payload, node.parent_ids)


def test_retained_result_portable_profile_configuration_exports(tmp_path):
    from sers_core.stark_publication_run import _plain as portable
    case = exported_preprocessing_case(tmp_path)
    protocol = case.fixture.protocol
    protocol.payload['analysis_config'] = portable(protocol.config, [])
    assert isinstance(protocol.payload['analysis_config']['acquisition_profile']['discovery']['baseline']['parameters'], dict)
    protocol.source_path.write_text(json.dumps(protocol.payload), encoding='utf-8')
    protocol.source_sha256 = sha256(protocol.source_path.read_bytes()).hexdigest()
    manifest = write_graph(case, tmp_path / 'report')
    graph = ProvenanceGraph.from_dict(manifest['provenance']['graph'])
    assert any(node.kind == 'preprocessing_run' for node in graph.nodes)
    assert all(node.payload['primary_source_attestation'] == 'unavailable'
               for node in graph.nodes if node.kind == 'fit_run')


def test_portable_profile_parameter_value_tamper_remains_rejected(tmp_path):
    from sers_core.stark_publication_run import _plain as portable
    case = exported_preprocessing_case(tmp_path)
    protocol = case.fixture.protocol
    protocol.payload['analysis_config'] = portable(protocol.config, [])
    parameters = protocol.payload['analysis_config']['acquisition_profile']['discovery']['baseline']['parameters']
    parameters['lam'] = parameters['lam'] * 2.
    protocol.source_path.write_text(json.dumps(protocol.payload), encoding='utf-8')
    protocol.source_sha256 = sha256(protocol.source_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='configuration differs'):
        write_graph(case, tmp_path / 'report')
