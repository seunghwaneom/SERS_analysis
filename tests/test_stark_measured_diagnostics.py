from concurrent.futures import CancelledError
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from sers_core.models import pseudo_voigt
from sers_core.stark_measured_diagnostics import default_settings, run_measured_diagnostics, validate_settings
from sers_core.types import SpectralRecord, VoltageMatrixQCCell, VoltageMatrixRow
from tests.test_reporting import _global_reporting_result


def measured_result():
    result = _global_reporting_result('D:/measured/source.asc')
    region = result.region_results[0]
    matrix = region.voltage_matrices[0]
    potentials = (-.5, -.25, 0., 0., .25, .5)
    records, rows, fits = [], [], []
    x = np.linspace(2205, 2255, 101)
    candidates = result.plan.candidates.candidates
    template = region.fits[0]
    for i, voltage in enumerate(potentials):
        path = f'D:/measured/record-{i}.asc'
        native_x = x + .01 * np.sin(np.arange(len(x)) + i)
        y = 2 + .005 * (native_x - 2230)
        for j, candidate in enumerate(candidates):
            y = y + pseudo_voigt(native_x, 20 - j*5, candidate.center_cm1 + 1.2*voltage, 2., .3)
        y = y + .005 * np.sin(np.arange(len(x))*1.7+i)
        records.append(SpectralRecord(path, None, voltage, i, 'spot-a', 'a', native_x, y))
        rows.append(VoltageMatrixRow(matrix.matrix_id, 'spot-a', voltage, f'record-{i}', path, 'included_global'))
        fits.append(replace(template, filepath=path, voltage=voltage, success=True,
            components=tuple(replace(component, candidate_id=candidate.candidate_id,
                center_cm1=candidate.center_cm1 + 1.2*voltage, sigma_cm1=2.)
                for component, candidate in zip(template.components, candidates))))
    qc = tuple(VoltageMatrixQCCell(matrix.matrix_id, 'spot-a', value,
        'duplicate_replicate' if potentials.count(value)>1 else 'observed',
        tuple(row.record_id for row in rows if row.voltage == value)) for value in dict.fromkeys(potentials))
    arrays = np.tile([1., 2.], (len(rows), 1))
    matrix = replace(matrix, rows=tuple(rows), qc_cells=qc, x=arrays, y=arrays,
        sigma=np.ones_like(arrays), active_mask=np.ones_like(arrays, dtype=bool))
    region = replace(region, fits=tuple(fits), voltage_matrices=(matrix,),
        spot_slopes=(), aggregate_slopes=(), slope_covariance=None, final_fit_provenance=())
    result = replace(result, raw_records=tuple(records), records=tuple(records), region_results=(region,))
    hashes = {row.record_id: hashlib.sha256(record.intensities.tobytes()).hexdigest()
        for row, record in zip(rows, records)}
    return result, hashes


def small_settings(**changes):
    settings = default_settings()
    settings.update(shape_scopes=['matrix_shared'], baseline_degrees=[1],
        roi_fractional_changes=[0.0], max_nfev=150, **changes)
    return settings


def test_actual_native_fit_full_lovo_preserves_repeated_potentials_and_source():
    result, hashes = measured_result()
    before = [(record.wavenumbers.copy(), record.intensities.copy()) for record in result.raw_records]
    settings = small_settings()
    payload = run_measured_diagnostics(result, settings, hashes)
    json.dumps(payload, allow_nan=False)
    assert not payload['failures']
    receipt = payload['matrices'][0]
    assert receipt['fits'][0]['fit_success'], receipt['fits'][0]['failure_reasons']
    assert len(receipt['refits']) == 5
    zero = next(row for row in receipt['refits'] if row['removed_record_ids'] == ['record-2', 'record-3'])
    assert zero['retained_matrix_record_ids'] == ['record-0', 'record-1', 'record-4', 'record-5']
    assert zero['fit_success'], zero['failure_reasons']
    for slope in payload['tables']['slopes']:
        assert slope['slope_cm1_v'] == pytest.approx(1.2, abs=.003)
        assert slope['linear_trend_adequacy'] == 'not_assessed'
    assert len(payload['tables']['lovo']) == 20
    assert {row['scope'] for row in payload['tables']['lovo']} == {'conditional_centers', 'full_pipeline_refit'}
    for record, (x, y) in zip(result.raw_records, before):
        np.testing.assert_array_equal(record.wavenumbers, x)
        np.testing.assert_array_equal(record.intensities, y)
    assert settings == small_settings()


def test_variant_objectives_and_failed_numerical_results_remain_visible():
    result, hashes = measured_result()
    settings = default_settings()
    settings.update(full_lovo=False, max_nfev=1)
    payload = run_measured_diagnostics(result, settings, hashes)
    rows = payload['tables']['variants']
    assert len(rows) == 7
    assert any(not row['fit_success'] for row in rows)
    assert all(row.get('slope_cm1_v') is None for row in payload['tables']['slopes'])
    assert all(row['status'] == 'incomparable' for row in payload['matrices'][0]['information_criteria'])
    assert not payload['scientific_validation_supported']


def test_roi_comparison_and_projection_decomposition_use_actual_fits():
    result, hashes = measured_result()
    settings = default_settings()
    settings.update(full_lovo=False, max_nfev=150)
    payload = run_measured_diagnostics(result, settings, hashes)
    receipt = payload['matrices'][0]
    assert len(receipt['fits']) == 7
    roi = [row for row in receipt['information_criteria'] if 'roi_0.05' in row['variant_id'] or 'roi_-0.05' in row['variant_id']]
    assert len(roi) == 2 and all(row['status'] == 'incomparable' for row in roi)
    assert any(row['status'] == 'available' for row in receipt['sensitivity'])
    for row in receipt['sensitivity']:
        if row['status'] == 'available':
            assert row['delta_slope'] == pytest.approx(row['center_at_reference_weights'] + row['weight_at_comparison_centers'])


def test_explicit_configuration_hash_inputs_and_cancel_boundaries():
    result, hashes = measured_result()
    settings = small_settings(full_lovo=False)
    with pytest.raises(ValueError, match='exactly'):
        validate_settings({})
    assert validate_settings(settings) == settings
    with pytest.raises(ValueError, match='exactly'):
        run_measured_diagnostics(result, {}, hashes)
    with pytest.raises(CancelledError):
        run_measured_diagnostics(result, settings, hashes, cancel_check=lambda: True)
    missing = run_measured_diagnostics(result, settings, {})
    assert missing['status'] == 'unavailable'
    assert 'KeyError' in missing['failures'][0]['reason']
    disabled = run_measured_diagnostics(result, {**settings, 'enabled':False}, hashes)
    assert disabled['status'] == 'disabled_by_explicit_settings'


def test_lovo_refits_keep_other_spots_in_original_shape_sharing_scope():
    result, hashes = measured_result()
    region = result.region_results[0]
    matrix = region.voltage_matrices[0]
    records, rows, fits = list(result.raw_records), list(matrix.rows), list(region.fits)
    for i in (0, 2, 5):
        original = records[i]
        path, record_id = f'D:/measured/spot-b-{i}.asc', f'b-{i}'
        record = replace(original, filepath=path, spot_folder='spot-b', spot_letter='b',
            intensities=original.intensities * 1.1)
        records.append(record)
        rows.append(VoltageMatrixRow(matrix.matrix_id, 'spot-b', original.voltage, record_id, path, 'included_global'))
        fits.append(replace(region.fits[i], filepath=path, spot_folder='spot-b', spot_letter='b'))
        hashes[record_id] = hashlib.sha256(record.intensities.tobytes()).hexdigest()
    rows.sort(key=lambda row:(row.voltage, row.canonical_filepath, row.record_id))
    qc = (*matrix.qc_cells, *(VoltageMatrixQCCell(matrix.matrix_id, 'spot-b', rows_value.voltage,
        'observed', (rows_value.record_id,)) for rows_value in rows if rows_value.spot_id == 'spot-b'))
    arrays = np.tile([1., 2.], (len(rows), 1))
    matrix = replace(matrix, rows=tuple(rows), qc_cells=qc, x=arrays, y=arrays,
        sigma=np.ones_like(arrays), active_mask=np.ones_like(arrays,dtype=bool))
    region = replace(region, fits=tuple(fits), voltage_matrices=(matrix,))
    result = replace(result, raw_records=tuple(records), records=tuple(records), region_results=(region,))
    payload = run_measured_diagnostics(result, small_settings(), hashes)
    refits = payload['matrices'][0]['refits']
    assert len(refits) == 8
    for refit in refits:
        expected = {row.record_id for row in rows if row.spot_id != refit['spot_id']}
        assert expected <= set(refit['retained_matrix_record_ids'])
        assert not set(refit['removed_record_ids']) & set(refit['retained_matrix_record_ids'])
    assert all(row['unavailable_reason'] == 'product_policy_requires_three_distinct_potentials'
        for row in payload['tables']['lovo'] if row['spot_id'] == 'spot-b')


def path_alias_result():
    result, original_hashes = measured_result()
    region = result.region_results[0]
    matrix = region.voltage_matrices[0]
    aliases = {row.record_id: row.canonical_filepath.replace('/', '\\').upper() for row in matrix.rows}
    hash_sources = {row.canonical_filepath: original_hashes[row.record_id] for row in matrix.rows}
    rows = tuple(replace(row, record_id=aliases[row.record_id]) for row in matrix.rows)
    qc = tuple(replace(cell, record_ids=tuple(aliases[r] for r in cell.record_ids)) for cell in matrix.qc_cells)
    matrix = replace(matrix, rows=rows, qc_cells=qc)
    return replace(result, region_results=(replace(region, voltage_matrices=(matrix,)),)), hash_sources


def test_windows_hash_aliases_keep_exact_matrix_record_ids_and_source_keys():
    result, hashes = path_alias_result()
    payload = run_measured_diagnostics(result, small_settings(full_lovo=False), hashes)
    assert payload['status'] == 'characterized', payload['failures']
    declaration = payload['matrices'][0]['declaration']
    rows = result.region_results[0].voltage_matrices[0].rows
    assert declaration['record_order'] == [row.record_id for row in rows]
    assert declaration['raw_hash_source_keys'] == {row.record_id:row.canonical_filepath for row in rows}
    assert declaration['raw_sha256_by_record'] == {row.record_id:hashes[row.canonical_filepath] for row in rows}
    assert payload['matrices'][0]['fits'][0]['fit_success']


def test_hash_alias_collisions_reject_even_identical_digests_and_opaque_ids_stay_exact():
    result, hashes = path_alias_result()
    original = next(iter(hashes))
    duplicate = {**hashes, original.replace('/', '\\').upper(): hashes[original]}
    with pytest.raises(ValueError, match='Ambiguous duplicate'):
        run_measured_diagnostics(result, small_settings(full_lovo=False), duplicate)
    opaque, hashes = measured_result()
    hashes['Record-0'] = hashes.pop('record-0')
    missing = run_measured_diagnostics(opaque, small_settings(full_lovo=False), hashes)
    assert missing['status'] == 'unavailable'
    assert 'record-0' in missing['failures'][0]['reason']


def test_path_record_ids_cannot_attach_another_raw_file_hash():
    result, hashes = path_alias_result()
    region = result.region_results[0]
    matrix = region.voltage_matrices[0]
    original = matrix.rows[0].record_id
    unrelated = 'D:/measured/unrelated.asc'
    rows = (replace(matrix.rows[0], record_id=unrelated), *matrix.rows[1:])
    qc = tuple(replace(cell, record_ids=tuple(unrelated if r == original else r for r in cell.record_ids))
        for cell in matrix.qc_cells)
    result = replace(result, region_results=(replace(region, voltage_matrices=(replace(matrix, rows=rows, qc_cells=qc),)),))
    hashes[unrelated] = next(iter(hashes.values()))
    payload = run_measured_diagnostics(result, small_settings(full_lovo=False), hashes)
    assert payload['status'] == 'unavailable'
    assert 'Path record ID and raw filepath disagree' in payload['failures'][0]['reason']


def test_hash_index_normalizes_absolute_windows_paths_only():
    from sers_core.stark_measured_diagnostics import _indexed_hashes, _record_key
    unc = chr(92)*2 + 'server/share/a.asc'.replace('/', chr(92))
    assert _record_key(unc) == _record_key('//SERVER/share/a.asc')
    assert _record_key('D:/measured/a.asc') == _record_key('d:/measured/a.asc'.replace('/', chr(92)))
    for value in ('record-A', 'relative/a.asc', '/single/root', 'D:relative'):
        assert _record_key(value) == ('opaque_id', value)
    with pytest.raises(ValueError, match='Ambiguous duplicate'):
        _indexed_hashes({unc: 'a'*64, '//SERVER/share/a.asc': 'a'*64})
