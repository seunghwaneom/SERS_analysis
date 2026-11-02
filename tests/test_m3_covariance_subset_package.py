"""A mixed-covariance band survives the publication package end to end.

One band can mix SPOTs whose final matrix fit carries center covariance with a
SPOT whose multi-basin fit has none.  The band's hierarchy summary then falls
back to an equal-weight mean without an interval; staged plans add a separate
GLS receipt over the covariance-bearing SPOTs.  These tests write real raw
files, bind the result, write the package with the real writer, load it back,
rebuild M3 from the loaded package and read the provenance graph that the
writer built from the exported M3 source rows.

The spectra and covariances are a synthetic numerical fixture, not
experimental evidence.
"""
from __future__ import annotations

import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.analysis import aggregate_spot_slopes
from sers_core.config import analysis_plan_content_sha256
from sers_core.models import pseudo_voigt
from sers_core.publication_metadata import ExperimentalMetadata
from sers_core.reporting import load_report_manifest
from sers_core.stark_fit_figures import StarkFigureProfile
from sers_core.stark_inference_figures import build_stark_inference_figures, load_stark_figure_package
from sers_core.stark_measured_diagnostics import default_settings, run_measured_diagnostics
from sers_core.stark_publication_run import _plain, _write_package, bind_publication_result
from sers_core.types import VoltageMatrixQCCell, VoltageMatrixRow, VoltageSetMatrix
from tests.test_m3_covariance_subset import _shifted
from tests.test_ss1_fallback_axis_order import _matrix
from tests.test_stark_preprocessing_evidence import complete_stark_fixture_assessment
from tests.test_stark_publication_graph import _fixture

_X = np.linspace(2210.0, 2250.0, 81)  # the graph fixture's native ROI grid
_RUN_ID = 'm3-subset-package'
_PROFILE = StarkFigureProfile(dpi=50, atlas_records_per_page=8)
_SUBSET_LABEL = 'GLS, covariance-available\nSPOTs only (2 of 3)'
_SUBSET_WEIGHTS = 'native_weight_gls_covariance_subset'
_HIERARCHY_SCOPE = 'mixed_validated_primary_and_unvalidated_hierarchy_receipt'
# (SPOT, center covariance of its own matrix, candidate, component, covariance scale)
_MIXED_BAND = (('A', 'valid', 'candidate-a', 'component-a', 1.0),
               ('B', 'missing', 'candidate-a', 'component-a', 1.0),
               ('C', 'valid', 'candidate-a', 'component-a', 4.0))
_COVERED_BAND = (('D', 'valid', 'candidate-b', 'component-b', 1.0),
                 ('E', 'valid', 'candidate-b', 'component-b', 2.0))


def _spot_matrix(root, index, spec, choice_id, template):
    """One SPOT's own matrix fit, relabelled to a plan band and written as real .asc files."""
    spot, kind, candidate, component, scale = spec
    fits, provenance = _matrix(spot, kind)
    fits = _shifted(fits, 0.7 * index)
    rename = {fit.filepath: str(root / f'SPOT {spot}' / fit.filepath.rsplit('/', 1)[-1]) for fit in fits}
    center = provenance.center_covariance
    if center is not None:
        # The scale gives the covered SPOTs unequal slope variances, so GLS weights differ from equal ones.
        center = replace(center, values=center.values * scale, order=tuple(
            replace(entry, record_id=rename[entry.record_id], candidate_id=candidate, component_id=component)
            for entry in center.order))
    provenance = replace(provenance, choice_id=choice_id, center_covariance=center,
                         objective_row_ids=tuple((*row[:3], rename[row[3]]) for row in provenance.objective_row_ids),
                         center_covariance_axis_ids=() if center is None else center.scalar_identity)
    placed, records = [], []
    for fit in fits:
        path = Path(rename[fit.filepath])
        path.parent.mkdir(parents=True, exist_ok=True)
        peak = replace(fit.components[0], center_cm1=2200 + fit.components[0].center_cm1,
                       candidate_id=candidate, component_id=component)
        y = pseudo_voigt(_X, peak.height, peak.center_cm1, peak.sigma_cm1, peak.eta)
        y += 1.0 + np.arange(len(_X)) * 1e-4
        np.savetxt(path, np.column_stack((_X, y)), fmt='%.17g')
        placed.append(replace(fit, filepath=str(path), region_id='region-a', region_bounds_cm1=(2210., 2250.),
                              components=(peak,), x_roi=_X.copy(), y_roi=y.copy(), fitted_y=y.copy()))
        records.append(replace(template, filepath=str(path), voltage=fit.voltage, suffix=len(records),
                               spot_folder=fit.spot_folder, spot_letter=fit.spot_letter,
                               wavenumbers=_X.copy(), intensities=y.copy(), metadata={}))
    by_path = {record.filepath: record for record in records}
    rows = tuple(VoltageMatrixRow(row[0], row[1], float.fromhex(row[2]), row[3], row[3], 'included_global')
                 for row in provenance.objective_row_ids)
    cells = tuple(VoltageMatrixQCCell(provenance.matrix_id, row.spot_id, row.voltage, 'observed', (row.record_id,))
                  for row in rows)
    matrix = VoltageSetMatrix(
        provenance.matrix_id, provenance.matrix_input_sha256, 'region-a', (2210., 2250.), str(root), (candidate,),
        rows, (), cells, 'global_eligible', (), np.tile(_X, (len(rows), 1)),
        np.asarray([by_path[row.record_id].intensities for row in rows]),
        np.ones((len(rows), len(_X))), np.ones((len(rows), len(_X)), dtype=bool))
    return placed, provenance, records, matrix


def _publish(tmp_path, specs):
    """Bind a resolved staged result with one matrix per SPOT and write its package."""
    fixture = complete_stark_fixture_assessment(_fixture(tmp_path))
    base = fixture.result
    region = base.region_results[0]
    choice = region.final_decision.choice
    choice_id = f'{choice.family}_{choice.component_count}'
    fits, provenances, records, matrices = [], [], [], []
    for index, spec in enumerate(specs):
        spot_fits, provenance, spot_records, matrix = _spot_matrix(
            tmp_path / 'raw', index, spec, choice_id, base.records[0])
        fits.extend(spot_fits)
        provenances.append(provenance)
        records.extend(spot_records)
        matrices.append(matrix)
    raw = {record.filepath: sha256(Path(record.filepath).read_bytes()).hexdigest() for record in records}
    metadata = {record.filepath: ExperimentalMetadata(observed_potential_v=record.voltage) for record in records}
    parsed = {record.filepath: {
        'raw_sha256': raw[record.filepath], 'sample_count': len(_X),
        'native_grid_sha256': sha256(np.asarray(record.wavenumbers, dtype='<f8').tobytes()).hexdigest(),
        'native_intensity_sha256': sha256(np.asarray(record.intensities, dtype='<f8').tobytes()).hexdigest(),
        'experimental_metadata': metadata[record.filepath].to_dict()} for record in records}
    candidates = tuple(replace(candidate, observations=tuple(
        replace(observation, record_id=records[0].filepath) for observation in candidate.observations))
        for candidate in base.plan.candidates.candidates)
    plan = replace(base.plan, candidates=replace(base.plan.candidates, candidates=candidates,
                                                 record_ids=tuple(record.filepath for record in records)))
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    region = replace(region, fits=tuple(fits), final_fit_provenance=tuple(provenances),
                     voltage_matrices=tuple(matrices), spot_slopes=(), slope_covariance=None, aggregate_slopes=())
    result = replace(base, records=tuple(records), raw_records=tuple(records), region_results=(region,), plan=plan)
    assert result.plan.schema_version != 1  # staged plan: the receipt applies

    bound, bindings, trends, hierarchies = bind_publication_result(
        result, run_id=_RUN_ID, raw_hashes=raw, metadata=metadata)
    measured = run_measured_diagnostics(bound, {**default_settings(), 'enabled': False}, raw)
    protocol = fixture.protocol
    protocol.referenced_artifacts = ()
    inputs = tmp_path / 'input-sha256.json'
    inputs.write_text(json.dumps(raw), encoding='utf-8')
    stage = tmp_path / 'package'
    stage.mkdir()
    manifest = _write_package(
        stage, protocol, inputs, bound, _RUN_ID, 'characterize',
        {'primary_fit_execution': 'provided_current_result_original_producer_source_unavailable'},
        fixture.kwargs['source'], fixture.kwargs['environment'], parsed, bindings, trends, hierarchies,
        [], measured, figure_profile=_PROFILE)
    return SimpleNamespace(stage=stage, manifest=manifest, bound=bound, hierarchies=hierarchies)


@pytest.fixture(scope='module')
def mixed_band_package(tmp_path_factory):
    return _publish(tmp_path_factory.mktemp('mixed-band-package'), _MIXED_BAND)


def _spots(member_ids):
    return [tuple(row)[5] for row in member_ids]


def _loaded_m3(stage):
    """M3 rebuilt from the loaded package, one entry per band group, keyed by component."""
    package = load_stark_figure_package(stage)
    assets = build_stark_inference_figures(package, panel_ids=('M3',), profile=_PROFILE)
    views = {}
    try:
        for asset in assets:
            legends = [*asset.figure.legends, *(ax.get_legend() for ax in asset.figure.axes)]
            views[asset.metadata['group'][2]] = SimpleNamespace(
                rows=asset.source_rows, caption=asset.caption, table_sha256=asset.table_sha256,
                legend={text.get_text() for legend in legends if legend is not None for text in legend.get_texts()})
    finally:
        for asset in assets:
            asset.figure.clear()
    return package, views


def _exported_m3(stage):
    figures = json.loads((stage / 'figures' / 'manifest.json').read_text(encoding='utf-8'))
    return [entry for entry in figures['figures'] if entry['panel_id'] == 'M3']


def _summaries(rows):
    return [row for row in rows if row['row_kind'] == 'summary']


def test_mixed_band_receipt_survives_the_package_writer_and_loader(mixed_band_package):
    stage, bound = mixed_band_package.stage, mixed_band_package.bound
    written = json.loads((stage / 'hierarchy-summaries.json').read_text(encoding='utf-8'))
    assert written == json.loads(json.dumps(_plain(mixed_band_package.hierarchies, [])))
    (entry,) = written
    group = entry['summary']['native_observed']
    assert _spots(entry['summary']['ordered_member_ids']) == ['A', 'B', 'C']
    assert group['aggregate_kind'] == 'equal_observed_fallback' and group['interval'] is None
    subset = entry['covariance_subset']
    assert subset['scope'] == 'covariance_bearing_spots'
    assert _spots(subset['ordered_member_ids']) == ['A', 'C']
    assert _spots(subset['omitted_member_ids']) == ['B']
    assert subset['omitted_reasons'] == ['correlated_center_covariance_unavailable']

    # The receipt is the observed-aggregate GLS of the covariance SPOTs alone,
    # computed here from the bound slopes and joint slope covariance.
    region = bound.region_results[0]
    by_spot = {row.spot_id: row for row in region.spot_slopes}
    assert by_spot['B'].status == 'slope_ci_unavailable' and by_spot['B'].slope is not None
    (reference,) = aggregate_spot_slopes([by_spot['A'], by_spot['C']], region.slope_covariance)
    assert reference.method == 'correlated_gls_spot_slopes'
    native = subset['native_observed']
    np.testing.assert_allclose(native['mean'], reference.mean_slope, rtol=1e-12)
    np.testing.assert_allclose(native['interval'], reference.interval_95, rtol=1e-12)
    # Separate matrices are independent, so GLS weights are inverse slope variances.
    precision = np.asarray([by_spot[spot].standard_error ** -2 for spot in ('A', 'C')])
    np.testing.assert_allclose(native['weights'], precision / precision.sum(), rtol=1e-9)
    np.testing.assert_allclose(native['weights'], [.8, .2], rtol=1e-9)

    package, views = _loaded_m3(stage)
    assert package['hierarchy_summaries'] == written
    (view,) = views.values()
    summaries = _summaries(view.rows)
    assert [row['label'] for row in summaries] == [
        'Equal fallback\n(group covariance incomplete)', 'Equal observed', 'Population target', _SUBSET_LABEL]
    row = summaries[3]
    assert row['value'] == native['mean'] and row['interval'] == native['interval']
    assert row['interval_label'] == '95% conditional plug-in, subset only'
    assert row['observed_spot_count'] == 2 and row['covariance_id'] == subset['covariance_id']
    assert _spots(row['ordered_member_ids']) == ['A', 'C'] and _spots(row['omitted_member_ids']) == ['B']
    assert summaries[0]['interval'] is None and summaries[0]['observed_spot_count'] == 3
    weights = [(item['member_id'][5], item['weight']) for item in view.rows
               if item['row_kind'] == 'aggregate_weight' and item['summary_kind'] == _SUBSET_WEIGHTS]
    assert weights == list(zip(('A', 'C'), native['weights']))
    assert 'GLS weights, covariance-available SPOTs only' in view.legend
    assert 'leaves out B' in view.caption and 'not an interval for the whole group' in view.caption

    # The loaded package reproduces the writer's exported M3 rows exactly.
    (exported,) = _exported_m3(stage)
    assert exported['table_sha256'] == view.table_sha256
    with (stage / 'figures' / (exported['stem'] + '.csv')).open(encoding='utf-8', newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    (csv_subset,) = [item for item in csv_rows if item['label'] == _SUBSET_LABEL]
    assert json.loads(csv_subset['omitted_reasons']) == ['correlated_center_covariance_unavailable']
    assert sum(item['summary_kind'] == _SUBSET_WEIGHTS for item in csv_rows) == 2
    caption = (stage / 'figures' / (exported['stem'] + '-caption.txt')).read_text(encoding='utf-8')
    assert 'leaves out B' in ' '.join(caption.split())


def test_package_graph_binds_the_mixed_band_m3_to_every_spot_estimate(mixed_band_package):
    stage = mixed_band_package.stage
    graph = load_report_manifest(stage / 'report' / 'summary_manifest.json').provenance_graph
    assert graph.graph_id == mixed_band_package.manifest['graph_id']
    (exported,) = _exported_m3(stage)
    (panel,) = [node for node in graph.nodes if node.kind == 'figure_panel' and node.payload['panel_label'] == 'M3']
    assert panel.payload['source_rows_sha256'] == exported['table_sha256']
    assert panel.payload['numerical_producer_scope'] == _HIERARCHY_SCOPE
    parents = [graph.by_id[node_id] for node_id in panel.parent_ids]
    table = next(node for node in parents if node.kind == 'exact_table')
    assert table.payload['source_row_count'] == exported['table_rows']
    assert table.payload['numerical_producer_scope'] == _HIERARCHY_SCOPE
    claim = next(node for node in parents if node.kind == 'claim')
    assert claim.status == 'unsupported'
    assert 'separate_hierarchy_numerical_producer_unvalidated' in claim.reason_codes
    # The panel the graph accepted is the one that carries the covariance-SPOT row.
    assert 'leaves out B' in ' '.join(claim.payload['statement'].split())
    _package, views = _loaded_m3(stage)
    (view,) = views.values()
    assert panel.payload['source_rows_sha256'] == view.table_sha256
    assert _SUBSET_LABEL in [row['label'] for row in _summaries(view.rows)]
    # The graph binds summary-row members to slope nodes only (the whole-group rows already
    # reach A, B and C); the subset's numbers are checked by the M3 renderer, not the graph.
    slopes = {node.payload['row_identity'][5]: node for node in graph.ancestors(panel.node_id)
              if node.kind == 'slope_estimate'}
    assert set(slopes) == {'A', 'B', 'C'}
    assert slopes['B'].payload['identity_kind'] == 'descriptive_graph_identity'
    assert {slopes[spot].payload['identity_kind'] for spot in 'AC'} == {'native_estimate_identity'}
    linkage = json.loads((stage / 'figure-linkage.json').read_text(encoding='utf-8'))
    assert panel.node_id in {item['panel_node_id'] for item in linkage['panels']}


def test_only_the_mixed_group_of_a_region_carries_the_subset(tmp_path):
    published = _publish(tmp_path, _COVERED_BAND + _MIXED_BAND)
    stage = published.stage
    written = json.loads((stage / 'hierarchy-summaries.json').read_text(encoding='utf-8'))
    by_members = {tuple(_spots(entry['summary']['ordered_member_ids'])): entry for entry in written}
    assert set(by_members) == {('A', 'B', 'C'), ('D', 'E')}
    mixed, covered = by_members[('A', 'B', 'C')], by_members[('D', 'E')]
    # A group whose SPOTs all carry slope covariance keeps exactly its previous entry.
    assert set(covered) == {'region_id', 'input', 'summary'}
    assert covered['summary']['native_observed']['aggregate_kind'] == 'native_weight_gls'
    assert covered['summary']['native_observed']['interval'] is not None
    assert _spots(mixed['covariance_subset']['ordered_member_ids']) == ['A', 'C']
    with (stage / 'tables' / 'hierarchy_summaries.csv').open(encoding='utf-8', newline='') as handle:
        table = list(csv.DictReader(handle))
    assert [bool(row['covariance_subset']) for row in table] == ['covariance_subset' in entry for entry in written]

    _package, views = _loaded_m3(stage)
    assert set(views) == {'component-a', 'component-b'}
    mixed_view, covered_view = views['component-a'], views['component-b']
    assert [row['label'] for row in _summaries(mixed_view.rows)] == [
        'Equal fallback\n(group covariance incomplete)', 'Equal observed', 'Population target', _SUBSET_LABEL]
    assert [row['label'] for row in _summaries(covered_view.rows)] == [
        'Native GLS', 'Equal observed', 'Population target']
    assert not [row for row in covered_view.rows if row.get('summary_kind') == _SUBSET_WEIGHTS]
    assert not [row for row in _summaries(covered_view.rows) if 'summary_scope' in row]
    assert 'covariance-available' not in covered_view.caption
    assert 'GLS weights, covariance-available SPOTs only' not in covered_view.legend
    assert 'leaves out B' in mixed_view.caption

    # The writer's graph accepted both groups' exported M3 rows.
    graph = load_report_manifest(stage / 'report' / 'summary_manifest.json').provenance_graph
    panels = {node.payload['source_rows_sha256']: node for node in graph.nodes
              if node.kind == 'figure_panel' and node.payload['panel_label'] == 'M3'}
    assert set(panels) == {entry['table_sha256'] for entry in _exported_m3(stage)} == {
        mixed_view.table_sha256, covered_view.table_sha256}
    assert {node.payload['numerical_producer_scope'] for node in panels.values()} == {_HIERARCHY_SCOPE}
