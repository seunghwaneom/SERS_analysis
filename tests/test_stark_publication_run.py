from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from sers_core.config import AnalysisConfig, acquisition_profile_sha256
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.stark_measured_diagnostics import default_settings
from sers_core.stark_publication_run import (
    FrozenPublicationRun, _json_read, _plain, _raw_unchanged, _validation_evidence,
    analysis_code_snapshot, bind_publication_result, load_frozen_publication_run,
    load_publication_inputs, run_stark_publication, export_stark_publication_result,
)
from sers_core.publication_metadata import ExperimentalMetadata
from tests.test_reporting import _global_reporting_result
from tests.test_analysis import _correlated_slope_fixture


def config_for(result):
    profile = result.plan.acquisition_profile
    return AnalysisConfig('D:/test', profile, acquisition_profile_sha256(profile), 'built_in', profile.profile_id)


def frozen_file(tmp_path):
    result = _global_reporting_result(str(tmp_path / 'source.asc'))
    payload = {'schema_version': 1, 'analysis_plan': analysis_plan_to_dict(result.plan),
        'analysis_config': asdict(config_for(result)), 'measured_diagnostics': default_settings()}
    path = tmp_path / 'protocol.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path, payload


def native_file(tmp_path):
    path = tmp_path / 'A_0V.asc'
    x = np.linspace(10, 20, 31)
    np.savetxt(path, np.c_[x, 2 + np.sin(x)])
    return path


def test_frozen_protocol_roundtrip_and_explicit_diagnostic_binding(tmp_path):
    path, payload = frozen_file(tmp_path)
    frozen = load_frozen_publication_run(path)
    original = frozen.selection_id
    payload['measured_diagnostics']['max_nfev'] += 1
    path.write_text(json.dumps(payload), encoding='utf-8')
    assert load_frozen_publication_run(path).selection_id != original
    del payload['analysis_config']['random_seed']
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='every AnalysisConfig'):
        load_frozen_publication_run(path)


def test_raw_manifest_preserves_native_arrays_and_explicit_unknowns(tmp_path):
    raw = native_file(tmp_path)
    manifest = tmp_path / 'inputs.json'
    digest = sha256(raw.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({str(raw): digest}), encoding='utf-8')
    records, hashes, metadata, basis = load_publication_inputs(manifest)
    assert len(records) == 1
    assert metadata[str(raw)].electrode_id is None
    assert metadata[str(raw)].reference_scale is None
    assert basis[str(raw)]['sample_count'] == 31
    _raw_unchanged(hashes, basis)
    raw.write_text(raw.read_text() + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='changed'):
        _raw_unchanged(hashes, basis)
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        load_publication_inputs(manifest)


def test_duplicate_keys_and_native_aliases_fail_closed(tmp_path):
    raw = native_file(tmp_path)
    manifest = tmp_path / 'inputs.json'
    digest = sha256(raw.read_bytes()).hexdigest()
    manifest.write_text('{"same":1,"same":2}', encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate JSON key'):
        _json_read(manifest)
    manifest.write_text(json.dumps({str(raw): digest, str(raw).replace(chr(92), '/'): digest}), encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate canonical'):
        load_publication_inputs(manifest)


def test_cli_existing_output_rejected_before_reading_inputs(tmp_path):
    output = tmp_path / 'existing'
    output.mkdir()
    with pytest.raises(FileExistsError):
        run_stark_publication('missing', 'missing', output)
    with pytest.raises(FileExistsError):
        export_stark_publication_result(None, None, output)
    assert list(output.iterdir()) == []


def test_source_snapshot_binds_all_numerical_sources(tmp_path):
    root = tmp_path
    core = root / 'sers_core'
    core.mkdir()
    (core / 'a.py').write_text('a=1')
    first = analysis_code_snapshot(root)
    (core / 'a.py').write_text('a=2')
    assert analysis_code_snapshot(root)['analysis_code_digest'] != first['analysis_code_digest']
    (core / 'b.py').write_text('b=1')
    assert set(analysis_code_snapshot(root)['files']) == {'sers_core/a.py', 'sers_core/b.py'}


def test_stale_or_unrelated_validation_never_promotes_scientific_status(tmp_path):
    path, _ = frozen_file(tmp_path)
    frozen = load_frozen_publication_run(path)
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps({'status': 'validated', 'measured_run_binding': {'code': 'old'}}))
    ref = {'path': str(receipt), 'sha256': sha256(receipt.read_bytes()).hexdigest(), 'scope': 'spectrum_interval_final'}
    frozen = replace(frozen, referenced_artifacts=((receipt, ref),))
    with pytest.raises(ValueError, match='Stale validation'):
        _validation_evidence(frozen, {'code': 'new'}, 'characterize')
    receipt.write_text(json.dumps({'status': 'characterization', 'protocol_id': 'synthetic-only'}))
    evidence = _validation_evidence(frozen, {'code': 'new'}, 'characterize')
    assert not evidence[0]['measured_run_validation_supported']
    assert evidence[0]['transfer_status'] == 'not_transferred_to_measured_run'
    with pytest.raises(ValueError, match='complete scientific criteria'):
        _validation_evidence(frozen, {}, 'validate')


@pytest.mark.parametrize('kind', ['valid', 'rank_deficient', 'two_potentials'])
def test_current_primary_binding_retains_covariance_and_failure_scope(kind):
    kwargs = {'voltages': (0., 1.)} if kind == 'two_potentials' else {'covariance_kind': kind}
    fits, provenances, _ = _correlated_slope_fixture(**kwargs)
    result = _global_reporting_result('D:/test/source.asc')
    old = result.region_results[0]
    region = replace(old.region, region_id='region-1')
    choice = replace(old.final_decision.choice, component_count=1)
    decision = replace(old.final_decision, region_id=region.region_id, choice=choice)
    recommendation = replace(old.recommendation, region_id=region.region_id)
    region_result = replace(old, region=region, final_decision=decision, recommendation=recommendation,
        fits=tuple(fits), final_fit_provenance=provenances)
    plan = replace(result.plan, selected_regions=(region,))
    result = replace(result, plan=plan, region_results=(region_result,))
    raw = {fit.filepath: sha256(fit.filepath.encode()).hexdigest() for fit in fits}
    metadata = {fit.filepath: ExperimentalMetadata(observed_potential_v=fit.voltage) for fit in fits}
    bound, bindings, trends, hierarchies = bind_publication_result(result, run_id='test-run', raw_hashes=raw, metadata=metadata)
    assert len(bindings) == 2
    json.dumps(_plain(bound, []), allow_nan=False)
    if kind == 'valid':
        assert all(row.standard_error > 0 for row in bound.region_results[0].spot_slopes)
        assert all(row['summary']['population']['interval_status'] == 'unsupported' for row in hierarchies)
    else:
        assert all(row.interval_95 is None for row in bound.region_results[0].spot_slopes)
        assert all(row['estimate'] is None for row in bindings)
        if kind == 'two_potentials':
            assert all(row['estimate_unavailable_reason'] == 'fewer_than_three_distinct_voltages' for row in bindings)
        else:
            assert all(row['estimate_unavailable_reason'] == 'descriptive_ols_has_no_native_gls_estimator_contract' for row in bindings)


def test_complete_portable_package_report_and_tables(tmp_path):
    from types import SimpleNamespace
    from tests.test_stark_publication_graph import _fixture
    from sers_core.stark_publication_run import _write_package
    from sers_core.reporting import load_report_manifest
    from sers_core.stark_fit_figures import StarkFigureProfile
    from tests.test_stark_preprocessing_evidence import complete_stark_fixture_assessment
    fixture = complete_stark_fixture_assessment(_fixture(tmp_path))
    protocol = fixture.protocol
    protocol.referenced_artifacts = ()
    stage = tmp_path / 'package'
    stage.mkdir()
    inputs = tmp_path / 'input.json'
    inputs.write_text(json.dumps({key: value['raw_sha256'] for key, value in fixture.kwargs['parsed_basis'].items()}))
    manifest = _write_package(stage, protocol, inputs, fixture.result, fixture.kwargs['run_id'],
        'characterize', {'primary_fit_execution': 'provided_current_result_original_producer_source_unavailable'},
        fixture.kwargs['source'], fixture.kwargs['environment'], fixture.kwargs['parsed_basis'],
        fixture.kwargs['bindings'], [], [], [], {'status': 'disabled_by_explicit_settings', 'tables': {}},
        figure_profile=StarkFigureProfile(dpi=50))
    assert manifest['record_count'] == 12
    assert not manifest['scientific_validation_supported']
    for path, digest in manifest['assets'].items():
        assert sha256((stage / path).read_bytes()).hexdigest() == digest
    native = json.loads((stage / 'analysis-result.json').read_text(encoding='utf-8'))
    assert len(native['raw_records']) == 12
    assert len(native['region_results'][0]['final_fit_provenance'][0]['center_covariance']['values']) == 24
    report = load_report_manifest(stage / 'report' / 'summary_manifest.json')
    assert report.provenance_graph.graph_id == manifest['graph_id']
    assert (stage / 'tables' / 'native_spectra.csv').is_file()
    figures = json.loads((stage / 'figures' / 'manifest.json').read_text(encoding='utf-8'))
    assert {'M1', 'M2', 'M3', 'M4'} <= {entry['panel_id'] for entry in figures['figures']}
    assert manifest['figure_count'] == len(figures['figures'])
    for entry in figures['figures']:
        for suffix in ('.pdf', '.svg', '.png', '.csv', '-caption.txt'):
            assert (stage / 'figures' / (entry['stem'] + suffix)).is_file()
        assert entry['metadata']['source_table_content_id'] == entry['table_sha256']
        assert len(entry['metadata']['panel_content_id']) == 64
    linkage = json.loads((stage / 'figure-linkage.json').read_text(encoding='utf-8'))
    panel_nodes = {node.node_id for node in report.provenance_graph.nodes if node.kind == 'figure_panel'}
    assert len(panel_nodes) == manifest['figure_count']
    assert {entry['panel_node_id'] for entry in linkage['panels']} == panel_nodes
    assert linkage['graph_id'] == manifest['graph_id']
    from sers_core.stark_inference_figures import load_stark_figure_package
    loaded = load_stark_figure_package(stage)
    assert len(loaded['slope_bindings']) == 4
    asset = stage / 'figures' / (figures['figures'][0]['stem'] + '-caption.txt')
    original = asset.read_bytes()
    try:
        asset.write_bytes(original + b'tampered')
        with pytest.raises(ValueError, match='artifact mismatch'):
            load_stark_figure_package(stage)
    finally:
        asset.write_bytes(original)


def test_preview_retains_missing_sources_without_fabricated_hashes(tmp_path):
    from sers_core.stark_publication_run import build_stark_publication_context
    result = _global_reporting_result(str(tmp_path / 'source-moved.asc'))
    preview = build_stark_publication_context(result)
    assert preview['source_attestation']['status'] == 'unavailable'
    assert preview['slope_bindings'] == []
    assert all(row['raw_sha256'] is None for row in preview['parsed_native_basis'].values())
    np.testing.assert_array_equal(preview['analysis_result']['raw_records'][0]['wavenumbers'],
                                  result.raw_records[0].wavenumbers)


def test_live_gallery_objects_are_not_required_for_portable_numeric_result(tmp_path):
    from sers_core.types import GalleryBuildResult
    result = _global_reporting_result(str(tmp_path / 'source.asc'))
    result.gallery_result = GalleryBuildResult('complete', {('region-x', 'aggregate-slope-forest'): object()}, (), ())
    payload = _plain(result, [])
    assert payload['gallery_result']['rendered_figure_keys'] == [['region-x', 'aggregate-slope-forest']]
    assert 'figures' not in payload['gallery_result']
    assert payload['raw_records'][0]['intensities'] == result.raw_records[0].intensities.tolist()


def test_export_boolean_cancellation_does_not_create_any_output(tmp_path):
    from concurrent.futures import CancelledError
    output = tmp_path / 'cancelled'
    with pytest.raises(CancelledError):
        export_stark_publication_result(None, None, output, cancel_check=lambda: True)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_frozen_run_verification_rejects_changed_source_and_manifest(tmp_path, monkeypatch):
    import sers_core.stark_publication_run as run
    protocol_path, _ = frozen_file(tmp_path)
    protocol = load_frozen_publication_run(protocol_path)
    input_path = tmp_path / 'inputs.json'
    input_path.write_text('{}')
    source, environment = {'files': {}, 'analysis_code_digest': 'a' * 64}, {'environment_id': 'b' * 64}
    context = {'input_manifest_sha256': sha256(input_path.read_bytes()).hexdigest()}
    monkeypatch.setattr(run, 'analysis_code_snapshot', lambda: source)
    monkeypatch.setattr(run, 'analysis_environment_snapshot', lambda: environment)
    run._verify_frozen_run(protocol, input_path, source, environment, context)
    monkeypatch.setattr(run, 'analysis_code_snapshot', lambda: {**source, 'analysis_code_digest': 'c' * 64})
    with pytest.raises(ValueError, match='source changed'):
        run._verify_frozen_run(protocol, input_path, source, environment, context)
    monkeypatch.setattr(run, 'analysis_code_snapshot', lambda: source)
    input_path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='manifest changed'):
        run._verify_frozen_run(protocol, input_path, source, environment, context)


def test_atomic_new_package_retries_windows_lock_but_never_overwrites(tmp_path, monkeypatch):
    import sers_core.stark_publication_run as run
    stage, output = tmp_path / 'stage', tmp_path / 'output'
    stage.mkdir()
    (stage / 'retained.txt').write_text('retained')
    original = Path.rename
    calls = []
    def locked_once(path, target):
        calls.append((path, target))
        if len(calls) == 1:
            error = PermissionError('transient Windows directory lock')
            error.winerror = 5
            raise error
        return original(path, target)
    monkeypatch.setattr(Path, 'rename', locked_once)
    monkeypatch.setattr(run.time, 'sleep', lambda duration: None)
    run._publish_new_directory(stage, output)
    assert len(calls) == 2
    assert (output / 'retained.txt').read_text() == 'retained'
    second = tmp_path / 'second'
    second.mkdir()
    with pytest.raises(FileExistsError):
        run._publish_new_directory(second, output)
    assert second.exists()
    assert (output / 'retained.txt').read_text() == 'retained'


def test_atomic_commit_cancellation_preserves_staged_data(tmp_path):
    from concurrent.futures import CancelledError
    from sers_core.stark_publication_run import _publish_new_directory
    stage, output = tmp_path / 'stage', tmp_path / 'output'
    stage.mkdir()
    (stage / 'data.json').write_text('{"available":true}')
    with pytest.raises(CancelledError):
        _publish_new_directory(stage, output, cancel_check=lambda: True)
    assert not output.exists()
    assert (stage / 'data.json').is_file()


def test_methods_distinguishes_fresh_primary_fit_from_existing_result(tmp_path):
    from sers_core.stark_publication_run import _methods
    path, _ = frozen_file(tmp_path)
    protocol = load_frozen_publication_run(path)
    result = _global_reporting_result(str(tmp_path / 'source.asc'))
    retained = _methods(protocol, result, [], 'retained-test',
                        'provided_current_result_original_producer_source_unavailable')
    assert 'retained an already-computed primary result' in retained
    assert 'pipeline fitted' not in retained
    assert 'source attests binding, measured diagnostics, serialization, report and export only' in retained
    fresh = _methods(protocol, result, [], 'fresh-test', 'executed_with_frozen_source_checks')
    assert 'public `run_analysis_on_records` pipeline fitted' in fresh
    assert 'under frozen source checks' in fresh


def test_exact_plan_alias_retains_explicit_metadata_before_public_fit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import sers_core.stark_publication_run as run
    import sers_core.pipeline as pipeline
    from sers_core.fitters import LEGACY_FIT_POLICY
    raw = native_file(tmp_path)
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps({str(raw): {'sha256': sha256(raw.read_bytes()).hexdigest(),
        'experimental_metadata': {'electrode_id': 'declared-electrode'}}}))
    declared = str(raw).upper()
    protocol = SimpleNamespace(plan=SimpleNamespace(schema_version=1,
        candidates=SimpleNamespace(record_ids=(declared,))),
        config=None, selection_id='selection', payload={'analysis_config': {}})
    monkeypatch.setattr(run, 'load_frozen_publication_run', lambda path: protocol)
    monkeypatch.setattr(run, '_validation_evidence', lambda *args: [])
    captured = []
    policies = []
    def capture(records, config, plan, **kwargs):
        captured.extend(records)
        policies.append(kwargs['fit_policy'])
        raise RuntimeError('captured public fit inputs')
    monkeypatch.setattr(pipeline, 'run_analysis_on_records', capture)
    with pytest.raises(RuntimeError, match='captured public fit'):
        run_stark_publication('stub protocol', manifest, tmp_path / 'new-output')
    assert captured[0].filepath == declared
    assert captured[0].metadata['publication_metadata']['electrode_id'] == 'declared-electrode'
    assert policies == [LEGACY_FIT_POLICY]
