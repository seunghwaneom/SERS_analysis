"""Measured package DAG tests using finite synthetic acquisition records.

The center covariance is a numerical fixture, not an experimental validation.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import shutil

import numpy as np
import pytest

from sers_core.analysis import aggregate_spot_slopes, compute_correlated_slope_inference
from sers_core.config import analysis_plan_content_sha256
from sers_core.models import pseudo_voigt
from sers_core.publication_metadata import ExperimentalMetadata
from sers_core.publication_provenance import ProvenanceGraph
from sers_core.reporting import load_report_manifest, write_report_manifest
from sers_core.stark_slope_binding import bind_slope_results
from sers_core.types import VoltageMatrixRow, VoltageMatrixQCCell, VoltageSetMatrix
from tests.test_analysis import _correlated_slope_fixture
from tests.test_reporting import _global_reporting_result


def _fixture(tmp_path, *, covariance_kind='valid'):
    root = tmp_path / 'sources'
    root.mkdir()
    fits, provenances, _ = _correlated_slope_fixture(covariance_kind=covariance_kind)
    rename = {fit.filepath: str(root / (fit.filepath + '.asc')) for fit in fits}
    old = provenances[0]
    rows = tuple((row[0], row[1], row[2], rename[row[3]]) for row in old.objective_row_ids)
    center_cov = old.center_covariance
    if center_cov is not None:
        order = tuple(axis for old_axis in center_cov.order for axis in (
            replace(old_axis, record_id=rename[old_axis.record_id], candidate_id='candidate-a', component_id='component-a'),
            replace(old_axis, record_id=rename[old_axis.record_id], candidate_id='candidate-b', component_id='component-b'),
        ))
        values = np.kron(center_cov.values, np.asarray([[1.0, .2], [.2, 2.0]]))
        center_cov = replace(center_cov, values=values, order=order,
                             condition_number=float(np.linalg.cond(values)))
    provenance = replace(old, objective_row_ids=rows, choice_id='pseudo_voigt_2',
                         center_covariance=center_cov,
                         center_covariance_axis_ids=() if center_cov is None else center_cov.scalar_identity)
    base = _global_reporting_result(next(iter(rename.values())))
    x = np.linspace(2210.0, 2250.0, 81)
    records, updated_fits, raw, parsed, metadata = [], [], {}, {}, {}
    for index, fit in enumerate(fits):
        path = rename[fit.filepath]
        first = replace(fit.components[0], center_cm1=2200 + fit.components[0].center_cm1,
                        candidate_id='candidate-a', component_id='component-a')
        second = replace(first, center_cm1=first.center_cm1 + 5,
                         candidate_id='candidate-b', component_id='component-b', height=60.)
        y = pseudo_voigt(x, first.height, first.center_cm1, first.sigma_cm1, first.eta)
        y += pseudo_voigt(x, second.height, second.center_cm1, second.sigma_cm1, second.eta)
        y += 1.0 + np.arange(len(x)) * 1e-4
        np.savetxt(path, np.column_stack((x, y)), fmt='%.17g')
        record = replace(base.records[0], filepath=path, voltage=fit.voltage, suffix=index,
                         spot_folder=fit.spot_folder, spot_letter=fit.spot_letter,
                         wavenumbers=x.copy(), intensities=y.copy(), metadata={})
        records.append(record)
        updated_fits.append(replace(fit, filepath=path, region_id='region-a',
                                   region_bounds_cm1=(2210., 2250.), components=(first, second),
                                   x_roi=x.copy(), y_roi=y.copy(), fitted_y=y.copy()))
        raw[path] = sha256(Path(path).read_bytes()).hexdigest()
        metadata[path] = ExperimentalMetadata(observed_potential_v=fit.voltage)
        parsed[path] = {'raw_sha256': raw[path], 'sample_count': len(x),
                        'native_grid_sha256': sha256(np.asarray(x, dtype='<f8').tobytes()).hexdigest(),
                        'native_intensity_sha256': sha256(np.asarray(y, dtype='<f8').tobytes()).hexdigest(),
                        'experimental_metadata': metadata[path].to_dict()}
    bases = {}
    slopes, slope_covariance, _ = compute_correlated_slope_inference(
        'region-a', 'pseudo_voigt_2', updated_fits, (provenance,), basis_collector=bases)
    batch = bind_slope_results(slopes, bases, run_id='graph-test-run',
                              raw_sha256_by_record=raw, metadata_by_record=metadata)
    aggregates = tuple(row for group in batch.compatible_groups
                       for row in aggregate_spot_slopes(group, slope_covariance))
    matrix_rows = tuple(VoltageMatrixRow(row[0], row[1], float.fromhex(row[2]), row[3], row[3], 'included_global') for row in rows)
    matrix = VoltageSetMatrix(old.matrix_id, old.matrix_input_sha256, 'region-a', (2210., 2250.),
                              str(root), ('candidate-a', 'candidate-b'), matrix_rows, (),
                              tuple(VoltageMatrixQCCell(old.matrix_id, row.spot_id, row.voltage, 'observed', (row.record_id,)) for row in matrix_rows),
                              'global_eligible', (), np.tile(x, (len(rows), 1)),
                              np.asarray([record.intensities for record in records]),
                              np.ones((len(rows), len(x))), np.ones((len(rows), len(x)), dtype=bool))
    assessment = replace(base.region_results[0].recommendation.assessments[0],
                         record_count=len(records), matrix_fit_provenance=(provenance,),
                         covariance_condition=None if center_cov is None else center_cov.condition_number)
    recommendation = replace(base.region_results[0].recommendation,
                             assessments=(assessment, base.region_results[0].recommendation.assessments[1]),
                             assessment_input_sha256=old.assessment_input_sha256)
    region = replace(base.region_results[0], fits=tuple(updated_fits), recommendation=recommendation,
                     voltage_matrices=(matrix,), final_fit_provenance=(provenance,),
                     spot_slopes=batch.spot_slopes, slope_covariance=slope_covariance,
                     aggregate_slopes=aggregates)
    candidates = tuple(replace(candidate, observations=tuple(
        replace(observation, record_id=records[0].filepath) for observation in candidate.observations))
        for candidate in base.plan.candidates.candidates)
    plan = replace(base.plan, candidates=replace(base.plan.candidates,
                   candidates=candidates, record_ids=tuple(rename.values())), recommendations=(recommendation,))
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    result = replace(base, records=tuple(records), raw_records=tuple(records),
                     region_results=(region,), plan=plan)
    protocol_path = tmp_path / 'protocol.json'
    protocol_payload = {'analysis_config': {'fixture': 'two-components-full-native-covariance'},
                        'unknown_metadata': ['electrode', 'reference_electrode']}
    protocol_path.write_text(json.dumps(protocol_payload), encoding='utf-8')
    protocol = SimpleNamespace(source_path=protocol_path, payload=protocol_payload,
                               source_sha256=sha256(protocol_path.read_bytes()).hexdigest())
    table = tmp_path / 'slopes.csv'
    table.write_text('spot,component,slope\n' + ''.join(
        f'{row.spot_id},{row.component_id},{row.slope:.17g}\n' for row in batch.spot_slopes), encoding='utf-8')
    kwargs = {'run_id': 'graph-test-run', 'source': {'scope': 'numerical-fixture', 'sha256': 'd' * 64},
              'environment': {'python': 'test-runtime'}, 'parsed_basis': parsed,
              'bindings': list(batch.bindings)}
    return SimpleNamespace(result=result, protocol=protocol, kwargs=kwargs, table=table)


def _write(fixture, output):
    from sers_core.stark_publication_graph import build_package_graph
    written = write_report_manifest(fixture.result, output, assets={'exact_data': (fixture.table,)},
        provenance_graph=lambda manifest: build_package_graph(
            manifest, fixture.result, fixture.protocol, **fixture.kwargs))
    return load_report_manifest(written)


def _nodes(graph, kind):
    return [node for node in graph.nodes if node.kind == kind]


def test_full_joint_covariance_and_exact_report_assets_roundtrip(tmp_path):
    fixture = _fixture(tmp_path)
    output = tmp_path / 'report'
    written = _write(fixture, output)
    loaded = load_report_manifest(output / 'summary_manifest.json')
    graph = loaded.provenance_graph
    assert isinstance(graph, ProvenanceGraph)
    assert graph.graph_id == written.provenance_graph.graph_id
    assert len(_nodes(graph, 'raw_spectrum')) == 12
    assert len(_nodes(graph, 'native_grid')) == 12
    expected_raw = {path: basis['raw_sha256'] for path, basis in fixture.kwargs['parsed_basis'].items()}
    assert {node.payload['record_id']: node.payload['raw_sha256']
            for node in _nodes(graph, 'raw_spectrum')} == expected_raw
    graph.verify_source_bytes({node.node_id: Path(node.payload['record_id']).read_bytes()
                               for node in _nodes(graph, 'raw_spectrum')})
    centers = [node for node in _nodes(graph, 'covariance') if node.payload['basis_kind'] == 'center']
    assert len(centers) == 1
    expected = fixture.result.region_results[0].final_fit_provenance[0].center_covariance
    assert len(centers[0].payload['ordered_member_ids']) == 24
    assert np.array_equal(centers[0].payload['values'], expected.values)
    assert np.asarray(centers[0].payload['values'])[0, 1] != 0
    assert len(_nodes(graph, 'center_estimate')) == 4
    assert len(_nodes(graph, 'slope_estimate')) == 4
    expected_ids = {binding['estimate']['estimate_id'] for binding in fixture.kwargs['bindings']}
    assert {node.payload['estimate_id'] for node in _nodes(graph, 'slope_estimate')} == expected_ids
    assert _nodes(graph, 'aggregate_summary')
    tables = _nodes(graph, 'exact_table')
    for asset in loaded['assets']:
        if asset['kind'] != 'analysis_report':
            assert any(node.payload.get('asset_path') == asset['path'] and
                       node.payload['table_sha256'] == asset['sha256'] for node in tables)
    experimental_claims = [node for node in _nodes(graph, 'claim')
                           if node.payload['claim_type'] in ('experimental', 'mechanistic')]
    assert all(node.status != 'available' for node in experimental_claims)
    assert ProvenanceGraph.from_dict(graph.to_dict()).graph_id == graph.graph_id


def test_missing_covariance_keeps_finite_points_without_available_uncertainty(tmp_path):
    fixture = _fixture(tmp_path, covariance_kind='missing')
    graph = _write(fixture, tmp_path / 'report').provenance_graph
    covariance_nodes = _nodes(graph, 'covariance')
    assert covariance_nodes
    assert all(node.status != 'available' and node.payload['values'] is None for node in covariance_nodes)
    assert not any(node.status == 'available' for node in _nodes(graph, 'uncertainty'))
    assert not any(node.status == 'available' for node in _nodes(graph, 'claim'))
    for slope in _nodes(graph, 'slope_estimate'):
        assert slope.payload['value'] is not None


@pytest.mark.parametrize('mutation', ['raw_bytes', 'native_grid', 'native_intensity', 'center', 'covariance', 'map', 'raw_binding', 'joint_slope_covariance', 'binding_metadata'])
def test_mutated_producer_evidence_is_rejected(tmp_path, mutation):
    fixture = _fixture(tmp_path)
    if mutation == 'raw_bytes':
        raw = Path(fixture.result.raw_records[0].filepath)
        raw.write_bytes(raw.read_bytes() + b'\n')
    elif mutation in ('native_grid', 'native_intensity'):
        record = fixture.result.raw_records[0]
        array = record.wavenumbers if mutation == 'native_grid' else record.intensities
        array[0] += .01
    elif mutation == 'joint_slope_covariance':
        region = fixture.result.region_results[0]
        values = region.slope_covariance.values.copy()
        values[0, 1] += .001
        values[1, 0] += .001
        fixture.result = replace(fixture.result, region_results=(replace(region,
            slope_covariance=replace(region.slope_covariance, values=values)),))
    else:
        fixture.kwargs['bindings'] = deepcopy(fixture.kwargs['bindings'])
        binding = fixture.kwargs['bindings'][0]
        if mutation == 'center':
            binding['basis']['original_centers_cm1'][0] += .01
        elif mutation == 'covariance':
            binding['basis']['matrix_covariance_cm2'][0][0] += .01
        elif mutation == 'map':
            binding['basis']['full_slope_map'][0] += .01
        elif mutation == 'binding_metadata':
            binding['experimental_metadata'][0]['observed_potential_v'] += .1
        else:
            binding['ordered_full_raw_sha256s'][0] = 'f' * 64
    with pytest.raises((ValueError, RuntimeError)):
        _write(fixture, tmp_path / 'report')


def test_report_loader_rejects_changed_managed_table_bytes(tmp_path):
    fixture = _fixture(tmp_path)
    output = tmp_path / 'report'
    report = _write(fixture, output)
    asset = next(asset for asset in report['assets'] if asset['kind'] == 'exact_data')
    (output / asset['path']).write_text('changed,values\n', encoding='utf-8')
    with pytest.raises(ValueError):
        load_report_manifest(output / 'summary_manifest.json')


@pytest.mark.parametrize('execution,attestation,binding_scope,node_status', [
    ('unavailable', 'unavailable', 'binding_export_only_original_fit_code_unavailable', 'unsupported'),
    ('executed_with_frozen_source_checks', 'verified', 'primary_fit_and_export', 'available'),
])
def test_fit_source_attestation_is_explicit_not_inferred_from_export_snapshot(
        tmp_path, execution, attestation, binding_scope, node_status):
    """Test caller attestation plumbing; the numerical fixture remains synthetic."""
    from sers_core.stark_publication_graph import build_package_graph
    fixture = _fixture(tmp_path)
    output = tmp_path / 'report'
    write_report_manifest(fixture.result, output, assets={'exact_data': (fixture.table,)})
    manifest = json.loads((output / 'summary_manifest.json').read_text(encoding='utf-8'))
    kwargs = dict(fixture.kwargs)
    if execution != 'unavailable':
        kwargs['primary_fit_execution'] = execution
    graph = build_package_graph(manifest, fixture.result, fixture.protocol, **kwargs)
    fits = _nodes(graph, 'fit_run')
    assert fits
    assert all(node.payload['primary_fit_execution'] == execution for node in fits)
    assert all(node.payload['primary_source_attestation'] == attestation for node in fits)
    assert all(node.payload['analysis_code_binding_scope'] == binding_scope for node in fits)
    assert all(node.status == node_status for node in fits)
    assert all(node.status != 'available' for node in _nodes(graph, 'claim')
               if node.payload['claim_type'] in ('experimental', 'mechanistic'))


def _identity_digest(domain, payload):
    return sha256(json.dumps([domain, payload], sort_keys=True, ensure_ascii=False,
                             separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _refresh_binding_identity(binding):
    binding['binding_id'] = _identity_digest('sers-slope-binding-v1',
        {key: value for key, value in binding.items() if key != 'binding_id'})


@pytest.mark.parametrize('mutation', ['binding_id', 'target_id', 'reference_scale', 'full_center_covariance_id'])
def test_stale_or_reassigned_scientific_binding_identity_is_rejected(tmp_path, mutation):
    from sers_core.publication_estimands import SlopeTarget
    fixture = _fixture(tmp_path)
    fixture.kwargs['bindings'] = deepcopy(fixture.kwargs['bindings'])
    binding = fixture.kwargs['bindings'][0]
    if mutation == 'binding_id':
        binding['binding_id'] = 'f' * 64
    elif mutation == 'target_id':
        binding['target']['target_id'] = 'f' * 64
        _refresh_binding_identity(binding)
    elif mutation == 'reference_scale':
        original = SlopeTarget.from_dict(binding['target'])
        binding['target'] = replace(original, reference_scale='SHE',
            unknown_reasons=tuple(reason for reason in original.unknown_reasons
                                  if reason[0] != 'reference_scale')).to_dict()
        _refresh_binding_identity(binding)
    else:
        binding['full_center_covariance_id'] = 'f' * 64
        _refresh_binding_identity(binding)
    with pytest.raises((ValueError, RuntimeError)):
        _write(fixture, tmp_path / 'report')


def test_rehashed_descriptive_map_must_reproduce_missing_covariance_point_estimate(tmp_path):
    fixture = _fixture(tmp_path, covariance_kind='missing')
    fixture.kwargs['bindings'] = deepcopy(fixture.kwargs['bindings'])
    binding = fixture.kwargs['bindings'][0]
    assert binding['estimate'] is None
    original = binding['descriptive_original_center_map']
    binding['descriptive_original_center_map'] = [999.0] * len(original)
    _refresh_binding_identity(binding)
    with pytest.raises((ValueError, RuntimeError), match='[Dd]escriptive|[Ss]lope.*map'):
        _write(fixture, tmp_path / 'report')


@pytest.mark.parametrize('field,replacement', [
    ('center_covariance_source', 'unrelated_covariance_producer'),
    ('center_covariance_method', 'unrelated_covariance_method'),
])
def test_rehashed_covariance_provenance_must_match_actual_final_producer(tmp_path, field, replacement):
    from sers_core.stark_slope_binding import slope_basis_digest
    fixture = _fixture(tmp_path)
    fixture.kwargs['bindings'] = deepcopy(fixture.kwargs['bindings'])
    for binding in fixture.kwargs['bindings']:
        basis = binding['basis']
        basis[field] = replacement
        basis['basis_id'] = slope_basis_digest(basis)
        binding['full_center_covariance_id'] = _identity_digest(
            'sers-collected-center-covariance-v1', {
                'axis_order': basis['center_axis_order'],
                'values': basis['matrix_covariance_cm2'],
                'source': basis['center_covariance_source'],
                'method': basis['center_covariance_method'],
            })
        _refresh_binding_identity(binding)
    with pytest.raises((ValueError, RuntimeError), match='[Ss]ource|[Mm]ethod|provenance'):
        _write(fixture, tmp_path / 'report')


def _source_rows_digest(rows):
    return sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False,
                            separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


@pytest.fixture(scope='module')
def figure_case(tmp_path_factory):
    from dataclasses import asdict
    from sers_core.stark_fit_figures import (
        StarkFigureProfile, build_stark_fit_figures, export_stark_fit_assets,
    )
    from sers_core.stark_inference_figures import build_stark_inference_figures
    from sers_core.stark_publication_run import _context_payload
    root = tmp_path_factory.mktemp('graph-real-figure-exports')
    fixture = _fixture(root)
    for fit in fixture.result.region_results[0].fits:
        fit.x_corrected = fit.x_roi.copy()
        fit.baseline = np.full_like(fit.x_roi, .15)
        fit.y_roi = fit.y_roi - fit.baseline
        fit.y_corrected = fit.y_roi.copy()
        fit.sigma = np.full_like(fit.x_roi, .02)
        fit.fitted_y = fit.y_roi - .005 * np.sin(np.arange(len(fit.x_roi)))
    context = _context_payload(fixture.result, fixture.kwargs['bindings'], [], [],
        {'status': 'not_run'}, [], fixture.kwargs['parsed_basis'], fixture.kwargs['run_id'])
    profile = StarkFigureProfile(width_mm=140, height_mm=110, dpi=50)
    assets = build_stark_fit_figures(fixture.result, profile=profile,
                                    include_atlas=False, panel_ids=('M1', 'M2'))
    assets += build_stark_inference_figures(context, profile=profile, panel_ids=('M3', 'S2'))
    try:
        path = export_stark_fit_assets(assets, root / 'figures', profile=profile)
        exported = json.loads(path.read_text(encoding='utf-8'))
        receipt = {'schema_version': 1, 'style': asdict(profile),
            'figures': [{**entry, 'source_rows': json.loads(json.dumps(asset.source_rows))}
                        for entry, asset in zip(exported['figures'], assets, strict=True)],
            'assets': [{**item, 'path': 'figures/' + item['path']} for item in exported['assets']],
            'manifest_path': 'figures/manifest.json',
            'manifest_sha256': sha256(path.read_bytes()).hexdigest()}
    finally:
        for asset in assets:
            asset.figure.clear()
    return SimpleNamespace(fixture=fixture, directory=root / 'figures', receipt=receipt)


def _write_figure_report(case, output, *, receipt=None, directory=None):
    from sers_core.stark_publication_graph import build_package_graph
    fixture = case.fixture
    figures = case.directory if directory is None else directory
    supplied = case.receipt if receipt is None else receipt
    manifest = write_report_manifest(fixture.result, output,
        assets={'exact_data': (fixture.table,), 'publication_figures': tuple(sorted(figures.iterdir()))},
        provenance_graph=lambda final: build_package_graph(final, fixture.result,
            fixture.protocol, **fixture.kwargs, figure_exports=supplied))
    return load_report_manifest(manifest)


def _rewrite_figure_source(directory, receipt, entry):
    entry['table_sha256'] = _source_rows_digest(entry['source_rows'])
    entry['table_rows'] = len(entry['source_rows'])
    csv_path = directory / (entry['stem'] + '.csv')
    fields = sorted({key for row in entry['source_rows'] for key in row})
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True, ensure_ascii=False,
            separators=(',', ':'), allow_nan=False) if isinstance(value, (list, dict, tuple)) else value
            for key, value in row.items()} for row in entry['source_rows'])
    manifest_path = directory / 'manifest.json'
    exported = json.loads(manifest_path.read_text(encoding='utf-8'))
    index = next(i for i, item in enumerate(exported['figures']) if item['stem'] == entry['stem'])
    exported['figures'][index] = {key: value for key, value in entry.items() if key != 'source_rows'}
    for item in exported['assets']:
        item['sha256'] = sha256((directory / item['path']).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(exported, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')
    receipt['manifest_sha256'] = sha256(manifest_path.read_bytes()).hexdigest()
    receipt['assets'] = [{**item, 'path': 'figures/' + item['path']} for item in exported['assets']]


def test_real_figure_exports_bind_exact_assets_estimates_and_full_covariance(figure_case, tmp_path):
    output = tmp_path / 'report'
    report = _write_figure_report(figure_case, output)
    graph = load_report_manifest(output / 'summary_manifest.json').provenance_graph
    assert graph.graph_id == report.provenance_graph.graph_id
    panels = _nodes(graph, 'figure_panel')
    entries = figure_case.receipt['figures']
    assert len(panels) == len(entries) == 5
    assert {node.payload['panel_label'] for node in panels} == {'M1', 'M2', 'M3', 'S2'}
    final_assets = {asset['path']: asset['sha256'] for asset in report['assets']}
    represented = set()
    for panel in panels:
        entry = next(entry for entry in entries
                     if entry['stem'] == panel.payload['renderer_entry']['stem'])
        assert panel.payload['panel_id'] == f"{entry['panel_id']}:{entry['region_id']}:{entry['stem']}"
        assert panel.payload['source_rows_sha256'] == _source_rows_digest(entry['source_rows'])
        attached = panel.payload['assets']
        assert {Path(asset['path']).name for asset in attached} == {
            entry['stem'] + suffix for suffix in ('.pdf', '.svg', '.png', '.csv', '-caption.txt')}
        for asset in attached:
            assert asset['sha256'] == final_assets[asset['path']]
            assert sha256((output / asset['path']).read_bytes()).hexdigest() == asset['sha256']
            represented.add(asset['path'])
        parents = [graph.by_id[node_id] for node_id in panel.parent_ids]
        assert {node.kind for node in parents} == {'exact_table', 'claim', 'figure_style'}
        table = next(node for node in parents if node.kind == 'exact_table')
        assert table.payload['source_rows_sha256'] == entry['table_sha256']
        assert table.payload['source_row_count'] == len(entry['source_rows'])
        assert tuple(table.payload['estimate_ids']) == tuple(panel.payload['estimate_ids'])
        assert all(node.status != 'available' for node in parents if node.kind == 'claim')
        if entry['panel_id'] in {'M3', 'S2'}:
            ancestors = graph.ancestors(panel.node_id)
            full_cov = [node for node in ancestors
                        if node.kind == 'covariance' and node.payload['basis_kind'] == 'center']
            assert len(full_cov) == 1
            assert len(full_cov[0].payload['ordered_member_ids']) == 24
            assert np.asarray(full_cov[0].payload['values'])[0, 1] != 0
            if entry['panel_id'] == 'M3':
                expected = {row['estimate_id'] for row in entry['source_rows']
                            if row.get('row_kind') == 'spot_slope'}
                actual = {node.payload['estimate_id'] for node in ancestors if node.kind == 'slope_estimate'}
                assert expected == actual
                assert expected <= set(panel.payload['estimate_ids'])
    export_manifest = next(node for node in _nodes(graph, 'exact_table')
                           if node.payload.get('source_table') == 'figure_export_manifest')
    represented.add(export_manifest.payload['asset_path'])
    assert represented == {asset['path'] for asset in report['assets'] if asset['kind'] == 'publication_figures'}
    repeated = [node for node in panels if node.payload['panel_label'] == 'M3']
    assert len(repeated) == 2
    assert len({node.payload['panel_id'] for node in repeated}) == 2
    assert len({node.node_id for node in repeated}) == 2
    assert len({tuple(node.payload['estimate_ids']) for node in repeated}) == 2


@pytest.mark.parametrize('mutation', ['source_rows', 'asset_hash'])
def test_stale_figure_receipt_is_rejected(figure_case, tmp_path, mutation):
    receipt = deepcopy(figure_case.receipt)
    if mutation == 'source_rows':
        entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == 'M3')
        next(row for row in entry['source_rows'] if row['row_kind'] == 'spot_slope')['value'] += .01
    else:
        receipt['assets'][0]['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='[Ff]igure.*(rows|bytes|digest)'):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt)


@pytest.mark.parametrize('mutation,error', [
    ('native_estimate', 'Figure source estimate ID'),
    ('slope_value', 'Figure slope value'),
    ('center_covariance', 'Figure covariance values or axes'),
])
def test_coherently_rehashed_figure_rows_must_match_actual_producer(
        figure_case, tmp_path, mutation, error):
    receipt = deepcopy(figure_case.receipt)
    directory = tmp_path / 'figures'
    shutil.copytree(figure_case.directory, directory)
    panel_id = 'S2' if mutation == 'center_covariance' else 'M3'
    entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == panel_id)
    if mutation == 'center_covariance':
        next(row for row in entry['source_rows']
             if row['row_kind'] == 'center_covariance')['covariance_cm2'] += .01
    else:
        row = next(row for row in entry['source_rows'] if row['row_kind'] == 'spot_slope')
        if mutation == 'native_estimate':
            row['estimate_id'] = 'f' * 64
            row['inference']['estimate_id'] = 'f' * 64
        else:
            row['value'] += .01
    _rewrite_figure_source(directory, receipt, entry)
    with pytest.raises(ValueError, match=error):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt, directory=directory)


def test_report_loader_rejects_changed_final_figure_bytes(figure_case, tmp_path):
    output = tmp_path / 'report'
    report = _write_figure_report(figure_case, output)
    asset = next(asset for asset in report['assets']
                 if asset['kind'] == 'publication_figures' and asset['path'].endswith('.png'))
    path = output / asset['path']
    path.write_bytes(path.read_bytes() + b'tampered')
    with pytest.raises(ValueError):
        load_report_manifest(output / 'summary_manifest.json')


@pytest.mark.parametrize('row_kind', ['raw_native', 'raw_native_roi'])
@pytest.mark.parametrize('field', ['x', 'y', 'native_index', 'point_index'])
def test_rehashed_raw_figure_values_and_indices_match_original_native_record(
        figure_case, tmp_path, row_kind, field):
    receipt = deepcopy(figure_case.receipt)
    directory = tmp_path / 'figures'
    shutil.copytree(figure_case.directory, directory)
    entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == 'M1')
    row = next(row for row in entry['source_rows'] if row['row_kind'] == row_kind)
    row[field] += 1 if field.endswith('index') else .01
    _rewrite_figure_source(directory, receipt, entry)
    with pytest.raises(ValueError, match='[Ff]igure.*(raw|native|index|source)'):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt, directory=directory)


@pytest.mark.parametrize('row_kind', [
    'analysis_signal_native_roi', 'baseline_native', 'model_plus_baseline_analysis_scale',
    'component_plus_baseline_analysis_scale:component-a', 'standardized_residual',
])
def test_rehashed_working_and_fit_figure_values_match_retained_producer(
        figure_case, tmp_path, row_kind):
    receipt = deepcopy(figure_case.receipt)
    directory = tmp_path / 'figures'
    shutil.copytree(figure_case.directory, directory)
    entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == 'M2')
    row = next(row for row in entry['source_rows'] if row['row_kind'] == row_kind)
    row['y'] += .01
    _rewrite_figure_source(directory, receipt, entry)
    with pytest.raises(ValueError, match='Figure primary source'):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt, directory=directory)


@pytest.mark.parametrize('field', ['display_value_cm1', 'standard_error_cm1'])
def test_rehashed_center_display_matches_original_center_covariance_transform(
        figure_case, tmp_path, field):
    receipt = deepcopy(figure_case.receipt)
    directory = tmp_path / 'figures'
    shutil.copytree(figure_case.directory, directory)
    entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == 'M3')
    row = next(row for row in entry['source_rows'] if row['row_kind'] == 'center')
    row[field] += .01
    _rewrite_figure_source(directory, receipt, entry)
    with pytest.raises(ValueError, match='Figure center display'):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt, directory=directory)


def test_rehashed_spot_interval_matches_actual_native_uncertainty(figure_case, tmp_path):
    receipt = deepcopy(figure_case.receipt)
    directory = tmp_path / 'figures'
    shutil.copytree(figure_case.directory, directory)
    entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == 'M3')
    row = next(row for row in entry['source_rows'] if row['row_kind'] == 'spot_slope')
    row['interval'][0] -= .01
    _rewrite_figure_source(directory, receipt, entry)
    with pytest.raises(ValueError, match='Figure.*(interval|inference|uncertainty)'):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt, directory=directory)


@pytest.mark.parametrize('row_kind', ['center', 'spot_slope'])
@pytest.mark.parametrize('field,replacement,error', [
    ('row_identity', None, 'Figure source identity'),
    ('row_kind', None, 'Figure primary row kind'),
    ('row_kind', 'unrecognized_numeric_source', 'Figure primary row kind'),
])
def test_rehashed_primary_figure_row_cannot_bypass_producer_check_by_missing_schema(
        figure_case, tmp_path, row_kind, field, replacement, error):
    receipt = deepcopy(figure_case.receipt)
    directory = tmp_path / 'figures'
    shutil.copytree(figure_case.directory, directory)
    entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == 'M3')
    row = next(row for row in entry['source_rows'] if row['row_kind'] == row_kind)
    if row_kind == 'center':
        row['center_cm1'] += 500
        row['display_value_cm1'] += 500
    else:
        row['value'] += 500
    row[field] = replacement
    _rewrite_figure_source(directory, receipt, entry)
    with pytest.raises(ValueError, match=error):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt, directory=directory)


def test_rehashed_covariance_correlation_matches_full_actual_covariance(figure_case, tmp_path):
    receipt = deepcopy(figure_case.receipt)
    directory = tmp_path / 'figures'
    shutil.copytree(figure_case.directory, directory)
    entry = next(entry for entry in receipt['figures'] if entry['panel_id'] == 'S2')
    row = next(row for row in entry['source_rows'] if row['row_kind'] == 'center_covariance'
               and row['row_index'] != row['column_index'])
    row['correlation'] += .1
    _rewrite_figure_source(directory, receipt, entry)
    with pytest.raises(ValueError, match='Figure covariance values or axes'):
        _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt, directory=directory)


def test_real_hierarchy_figure_retains_primary_ancestry_and_separate_unvalidated_scope(
        figure_case, tmp_path):
    from sers_core.stark_fit_figures import StarkFigureProfile, export_stark_fit_assets
    from sers_core.stark_inference_figures import build_stark_inference_figures
    from sers_core.stark_publication_run import bind_publication_result, _context_payload
    fixture = figure_case.fixture
    kwargs = fixture.kwargs
    bound, bindings, trends, hierarchies = bind_publication_result(fixture.result,
        run_id=kwargs['run_id'],
        raw_hashes={path: item['raw_sha256'] for path, item in kwargs['parsed_basis'].items()},
        metadata={path: ExperimentalMetadata.from_dict(item['experimental_metadata'])
                  for path, item in kwargs['parsed_basis'].items()})
    assert any(item.get('summary') for item in hierarchies)
    context = _context_payload(bound, bindings, trends, hierarchies, {'status': 'not_run'},
                               [], kwargs['parsed_basis'], kwargs['run_id'])
    profile = StarkFigureProfile(**figure_case.receipt['style'])
    assets = build_stark_inference_figures(context, profile=profile, panel_ids=('M3',))
    try:
        path = export_stark_fit_assets(assets, tmp_path / 'figures', profile=profile)
        exported = json.loads(path.read_text(encoding='utf-8'))
        receipt = {'schema_version': 1, 'style': figure_case.receipt['style'],
            'figures': [{**entry, 'source_rows': json.loads(json.dumps(asset.source_rows))}
                        for entry, asset in zip(exported['figures'], assets, strict=True)],
            'assets': [{**item, 'path': 'figures/' + item['path']} for item in exported['assets']],
            'manifest_path': 'figures/manifest.json',
            'manifest_sha256': sha256(path.read_bytes()).hexdigest()}
    finally:
        for asset in assets:
            asset.figure.clear()
    rows = [row for entry in receipt['figures'] for row in entry['source_rows']]
    assert any(row['row_kind'] == 'summary' for row in rows)
    assert any(row['row_kind'] == 'aggregate_weight' for row in rows)
    graph = _write_figure_report(figure_case, tmp_path / 'report', receipt=receipt,
                                directory=tmp_path / 'figures').provenance_graph
    expected_scope = 'mixed_validated_primary_and_unvalidated_hierarchy_receipt'
    for panel in _nodes(graph, 'figure_panel'):
        assert panel.payload['panel_label'] == 'M3'
        assert panel.payload['numerical_producer_scope'] == expected_scope
        parents = [graph.by_id[node_id] for node_id in panel.parent_ids]
        table = next(node for node in parents if node.kind == 'exact_table')
        assert table.payload['numerical_producer_scope'] == expected_scope
        claim = next(node for node in parents if node.kind == 'claim')
        assert claim.status == 'unsupported'
        assert 'separate_hierarchy_numerical_producer_unvalidated' in claim.reason_codes
        assert any(node.kind == 'slope_estimate' for node in graph.ancestors(panel.node_id))
