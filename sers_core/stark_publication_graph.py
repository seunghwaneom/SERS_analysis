"""Build a report DAG from retained numerical producers and exact source bytes."""
from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import asdict, replace
from hashlib import sha256
from io import StringIO
import json
import math
import ntpath
from pathlib import Path

import numpy as np

from ._covariance_math import covariance_bilinear
from .publication_provenance import (
    ProvenanceGraph, ProvenanceNode, analysis_node, byte_source, canonical_json_bytes,
)


def _hash(value):
    return sha256(canonical_json_bytes(value)).hexdigest()


def _canonical(path):
    return ntpath.normcase(ntpath.normpath(str(path)))


def _finite(value):
    return isinstance(value, (float, int, np.floating, np.integer)) and not isinstance(value, bool) and math.isfinite(value)


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _unique(values):
    return tuple(dict.fromkeys(values))


def _lookup_unique(items, key, name):
    result = {}
    for item in items:
        identity = key(item)
        if identity in result:
            raise ValueError(f'Duplicate {name} identity in publication graph.')
        result[identity] = item
    return result


def _state(available, reason):
    return {} if available else {'status': 'unavailable', 'reason_codes': (reason,)}


class _Builder:
    def __init__(self, manifest, result, protocol, run_id, source, environment, parsed_basis, bindings, primary_fit_execution):
        self.nodes = []
        self.primary_fit_execution = primary_fit_execution
        self.primary_attested = primary_fit_execution == 'executed_with_frozen_source_checks'
        self.manifest, self.result, self.run_id = manifest, result, run_id
        self.bindings = _lookup_unique(bindings, lambda item: tuple(item['row_identity']), 'slope binding')
        self.raw, self.grids, self.centers, self.slopes, self.aggregates, self.uncertainties = {}, {}, {}, {}, [], []
        raw_records = _lookup_unique(result.raw_records, lambda item: _canonical(item.filepath), 'raw source')
        working = _lookup_unique(result.records, lambda item: _canonical(item.filepath), 'working source')
        parsed = _lookup_unique(parsed_basis.items(), lambda item: _canonical(item[0]), 'parsed source')
        report_sources = _lookup_unique(manifest['records'], lambda item: item['source_id'], 'report source')
        if set(raw_records) != set(working) or set(raw_records) != set(parsed):
            raise ValueError('Raw, working and parsed input memberships differ.')
        # Keep each original center-axis ID, including its exact spelling.
        axis_ids = {}
        for binding in bindings:
            for axis in binding['basis']['center_axis_order']:
                canonical = _canonical(axis[3])
                if canonical in axis_ids and axis_ids[canonical] != axis[3]:
                    raise ValueError('One raw source has conflicting center-axis aliases.')
                axis_ids[canonical] = axis[3]
        if not set(axis_ids) <= set(raw_records):
            raise ValueError('A fitted center axis has no original raw source.')
        declarations = []
        self.metadata = {}
        for canonical, record in raw_records.items():
            evidence = parsed[canonical][1]
            raw_bytes = Path(record.filepath).read_bytes()
            x = np.asarray(record.wavenumbers, dtype='<f8')
            y = np.asarray(record.intensities, dtype='<f8')
            expected = {'raw_sha256': sha256(raw_bytes).hexdigest(), 'sample_count': len(x),
                        'native_grid_sha256': sha256(x.tobytes()).hexdigest(),
                        'native_intensity_sha256': sha256(y.tobytes()).hexdigest()}
            if any(evidence.get(key) != value for key, value in expected.items()):
                raise ValueError('Raw bytes or parsed native arrays differ from frozen input evidence.')
            source_id = sha256(str(working[canonical].filepath).encode('utf-8')).hexdigest()
            if source_id not in report_sources or report_sources[source_id]['source_content']['sha256'] != expected['raw_sha256']:
                raise ValueError('Raw source bytes differ from the exact report input.')
            record_id = axis_ids.get(canonical, str(record.filepath))
            raw = self.add(byte_source('raw_spectrum', raw_bytes, attributes={'record_id': record_id, 'source_id': source_id}))
            grid = self.add(byte_source('native_grid', x.tobytes(), attributes={
                'record_id': record_id, 'sample_count': len(x), 'array_encoding': 'float64 little endian, original parsed order',
                'native_intensity_sha256': expected['native_intensity_sha256']}, parent_ids=(raw.node_id,)))
            self.raw[record_id], self.grids[record_id] = raw, grid
            self.metadata[record_id] = evidence.get('experimental_metadata')
            declarations.append({'record_id': record_id, 'raw_sha256': expected['raw_sha256'],
                                 'experimental_metadata': evidence.get('experimental_metadata')})
        if len(report_sources) != len(self.raw):
            raise ValueError('The graph must bind every report input exactly once.')
        self.experiment = self.add(byte_source('experiment', canonical_json_bytes(declarations), attributes={
            'records': declarations, 'independent_unit_count': None, 'independence_status': 'unconfirmed'}))
        protocol_bytes = protocol.source_path.read_bytes()
        if getattr(protocol, 'source_sha256', sha256(protocol_bytes).hexdigest()) != sha256(protocol_bytes).hexdigest():
            raise ValueError('Frozen protocol bytes changed before graph construction.')
        self.protocol = self.add(byte_source('frozen_protocol', protocol_bytes, text_document=True))
        code = self.add(byte_source('analysis_code', canonical_json_bytes(source)))
        solver = self.add(byte_source('solver_settings', canonical_json_bytes(protocol.payload['analysis_config'])))
        environment_node = self.add(byte_source('environment', canonical_json_bytes(environment)))
        self.analysis_inputs = (self.experiment, self.protocol, code, solver, environment_node)
        self.preprocessing = None
        self.preprocessing_tables = None
        if any('endpoint_leveling' in record.metadata for record in result.records):
            self.bind_preprocessing(protocol)

    def bind_preprocessing(self, protocol):
        from .pipeline import _prepare_staged_working_records
        from .preprocess import full_range_preprocessing_provenance
        from .stark_preprocessing_evidence import array_sha256, preprocessing_source_tables
        from .stark_publication_run import _plain as portable_value
        config = getattr(protocol, 'config', None)
        if config is None:
            raise ValueError('Audited preprocessing requires the actual frozen configuration.')
        frozen_payload = json.loads(protocol.source_path.read_text(encoding='utf-8-sig'))
        frozen_config = _plain(frozen_payload['analysis_config'])
        config_encodings = (_plain(asdict(config)), portable_value(config, []))
        if (_plain(protocol.payload) != _plain(frozen_payload)
                or not any(encoded == frozen_config for encoded in config_encodings)):
            raise ValueError('Preprocessing replay configuration differs from frozen protocol bytes.')
        replayed = _prepare_staged_working_records(list(self.result.raw_records), config,
            config.acquisition_profile, cancel_check=None)
        retained = {_canonical(record.filepath): record for record in self.result.records}
        stages = []
        raw_ids = {_canonical(identity): identity for identity in self.raw}
        for record in replayed:
            actual = retained[_canonical(record.filepath)]
            if not (np.array_equal(record.wavenumbers, actual.wavenumbers)
                    and np.array_equal(record.intensities, actual.intensities)):
                raise ValueError('Preprocessing replay differs from the retained working native arrays.')
            keys = ('despike', 'endpoint_leveling', 'normalization',
                    'background_match_method', 'background_match_peak_intervals')
            if any(_plain(record.metadata.get(key)) != _plain(actual.metadata.get(key)) for key in keys):
                raise ValueError('Retained preprocessing audit differs from frozen-configuration replay.')
            stages.append({'record_id': raw_ids[_canonical(record.filepath)],
                'working_sample_count': len(record.wavenumbers),
                'working_grid_sha256': array_sha256(record.wavenumbers),
                'working_intensity_sha256': array_sha256(record.intensities),
                'audits': {key: _plain(record.metadata.get(key)) for key in keys}})
        self.preprocessing_tables = preprocessing_source_tables(self.result)
        parents = tuple(self.raw.values()) + tuple(self.grids.values()) + self.analysis_inputs
        self.preprocessing = self.add(analysis_node('preprocessing_run', {
            'record_ids': tuple(self.raw), 'run_id': self.run_id,
            'settings': full_range_preprocessing_provenance(config),
            'ordered_record_evidence': stages,
            'array_encoding': 'float64 little endian; sorted full native grid',
            'verification': 'exact deterministic full-batch replay against retained working arrays',
            'verification_scope': 'internal_consistency',
            'baseline_context_scope': 'retained fit arrays separately checked; baseline not re-estimated',
            'primary_source_attestation': 'unchanged_by_preprocessing_replay',
        }, parents))

    def add(self, node):
        existing = next((item for item in self.nodes if item.node_id == node.node_id), None)
        if existing is not None:
            if existing.to_dict() != node.to_dict():
                raise ValueError('Conflicting state for an identical graph artifact.')
            return existing
        self.nodes.append(node)
        return node

    def fit_source_payload(self):
        return {'primary_fit_execution': self.primary_fit_execution,
                'primary_source_attestation': 'verified' if self.primary_attested else 'unavailable',
                'analysis_code_binding_scope': 'primary_fit_and_export' if self.primary_attested else
                    'binding_export_only_original_fit_code_unavailable'}

    def fit_state(self, fit_available):
        if not fit_available:
            return _state(False, 'final_fit_not_successful')
        if not self.primary_attested:
            return {'status': 'unsupported', 'reason_codes': ('original_primary_source_unavailable',)}
        return {}

    def region(self, region, report_region):
        region_id = region.region.region_id
        region_hash = _hash(report_region)
        row_map = {tuple(row.identity): row for row in region.spot_slopes}
        selected = [binding for key, binding in self.bindings.items() if key[0] == region_id]
        if set(row_map) != {tuple(binding['row_identity']) for binding in selected}:
            raise ValueError('Publication bindings must exactly match final spot slope rows.')
        producers = {(item.matrix_id, item.choice_id): item for item in region.final_fit_provenance}
        by_matrix = {}
        for binding in selected:
            row = tuple(binding['row_identity'])
            by_matrix.setdefault((row[1], row[2]), []).append(binding)
        for key, group in by_matrix.items():
            if key not in producers:
                raise ValueError('A bound center basis has no actual final fit producer.')
            producer = producers[key]
            basis = group[0]['basis']
            axes = tuple(tuple(axis) for axis in basis['center_axis_order'])
            shared_fields = ('center_axis_order', 'original_centers_cm1', 'identity_valid_mask',
                             'matrix_covariance_cm2', 'matrix_input_sha256', 'assessment_input_sha256',
                             'center_covariance_source', 'center_covariance_method')
            if any(any(_plain(binding['basis'][field]) != _plain(basis[field]) for field in shared_fields) for binding in group):
                raise ValueError('Rows from one fitted matrix disagree on their complete center basis.')
            producer_axes = tuple(producer.center_covariance_axis_ids)
            if not producer_axes and producer.center_covariance is None:
                producer_axes = tuple(
                    (producer.matrix_id, (fit.spot_letter or fit.spot_folder).strip(),
                     float(np.float64(fit.voltage)).hex(), fit.filepath, component.candidate_id, component.component_id)
                    for fit in region.fits
                    if fit.success and fit.region_id == region_id and fit.fit_strategy == 'global_voltage_set'
                    and fit.global_fit_id == producer.matrix_id and fit.is_voltage_applied and np.isfinite(fit.voltage)
                    for component in fit.components if component.candidate_id)
            if producer_axes != axes:
                raise ValueError('Bound center axes differ from the actual final fit producer.')
            if (basis['matrix_input_sha256'] != producer.matrix_input_sha256 or
                    basis['assessment_input_sha256'] != producer.assessment_input_sha256):
                raise ValueError('Bound center input hashes differ from the actual final fit producer.')
            if (basis['center_covariance_source'] != producer.covariance_source or
                    basis['center_covariance_method'] != producer.covariance_method):
                raise ValueError('Bound covariance source or method differs from the actual final fit producer.')
            actual_covariance = producer.center_covariance
            values = basis['matrix_covariance_cm2']
            if (values is None) != (actual_covariance is None) or (values is not None and
                    not np.array_equal(np.asarray(values), actual_covariance.values)):
                raise ValueError('Bound full center covariance differs from the actual final fit producer.')
            for axis, center in zip(axes, basis['original_centers_cm1'], strict=True):
                matches = [component.center_cm1 for fit in region.fits
                           if _canonical(fit.filepath) == _canonical(axis[3])
                           for component in fit.components
                           if component.candidate_id == axis[4] and component.component_id == axis[5]]
                if len(matches) != 1 or (_plain(matches[0]) != center):
                    raise ValueError('Bound original center differs from the actual fitted component.')
            record_ids = _unique(axis[3] for axis in axes)
            fit_parents = tuple(self.raw[record] for record in record_ids) + tuple(self.grids[record] for record in record_ids) + self.analysis_inputs
            if self.preprocessing is not None:
                fit_parents += (self.preprocessing,)
            fit = self.add(analysis_node('fit_run', {
                **self.fit_source_payload(), 'run_id': self.run_id, 'record_ids': record_ids, 'center_axis_order': axes,
                'report_region_sha256': region_hash, 'region_id': region_id, 'matrix_id': key[0],
                'selected_choice_id': key[1], 'matrix_input_sha256': producer.matrix_input_sha256,
                'assessment_input_sha256': producer.assessment_input_sha256,
                'fit_status': producer.fit_status, 'used_all_active_native_points': producer.used_all_active_native_points,
            }, fit_parents, **self.fit_state(producer.fit_status == 'fit_success')))
            reason = 'full_center_covariance_unavailable'
            covariance = self.add(ProvenanceNode('covariance', {
                'basis_kind': 'center', 'ordered_member_ids': axes, 'values': values,
                'source': producer.covariance_source, 'method': producer.covariance_method,
                'unavailable_reason': reason if values is None else None,
            }, (fit.node_id,), **_state(values is not None, reason)))
            for binding in group:
                self.bound_row(binding, row_map[tuple(binding['row_identity'])], fit, covariance)
        # A no-slope result still binds the exact report region and its actual inputs.
        if not by_matrix:
            records = tuple(self.raw)
            parents = tuple(self.raw.values()) + tuple(self.grids.values()) + self.analysis_inputs
            if self.preprocessing is not None:
                parents += (self.preprocessing,)
            self.add(analysis_node('fit_run', {**self.fit_source_payload(), 'run_id': self.run_id, 'record_ids': records,
                'region_id': region_id, 'report_region_sha256': region_hash,
                'basis_availability': 'no_bound_slope_center_basis',
                'fit_count': len(region.fits), 'successful_fit_count': sum(bool(fit.success) for fit in region.fits)},
                parents, **self.fit_state(any(fit.success for fit in region.fits))))
        if region.slope_covariance is not None:
            covariance = region.slope_covariance
            order = tuple(entry.identity for entry in covariance.order)
            if any(row not in self.centers for row in order):
                raise ValueError('Joint slope covariance has an unbound center row.')
            expected = np.zeros_like(covariance.values)
            for i, left in enumerate(order):
                left_basis = self.bindings[left]['basis']
                for j, right in enumerate(order):
                    if left[1:3] != right[1:3]:
                        continue
                    right_basis = self.bindings[right]['basis']
                    matrix = left_basis['matrix_covariance_cm2']
                    if matrix is None or left_basis['full_slope_map'] is None or right_basis['full_slope_map'] is None:
                        raise ValueError('Joint slope covariance has no actual full center-map producer.')
                    expected[i, j] = covariance_bilinear(
                        left_basis['full_slope_map'], matrix, right_basis['full_slope_map'])
            if not np.allclose(covariance.values, expected, rtol=1e-10, atol=1e-14):
                raise ValueError('Joint slope covariance differs from the full original center-map propagation.')
            self.add(ProvenanceNode('covariance', {'basis_kind': 'slope', 'ordered_member_ids': order,
                'values': covariance.values.tolist(), 'source': covariance.source,
                'interval_type': covariance.interval_type}, tuple(self.centers[row].node_id for row in order)))
        for aggregate in region.aggregate_slopes:
            self.aggregate(aggregate)

    def bound_row(self, binding, row, fit, covariance):
        from .publication_estimands import SlopeEstimateIdentity
        from .publication_metadata import ExperimentalMetadata
        from .stark_slope_binding import bind_slope_results, slope_basis_digest
        basis = binding['basis']
        if basis.get('basis_id') != slope_basis_digest(basis):
            raise ValueError('Bound center basis digest differs from its retained producer.')
        axes = tuple(tuple(axis) for axis in basis['center_axis_order'])
        indices = tuple(basis['member_axis_indices'])
        identity = tuple(binding['row_identity'])
        records = _unique(axes[index][3] for index in indices)
        if binding['ordered_full_raw_sha256s'] != [self.raw[axis[3]].payload['raw_sha256'] for axis in axes]:
            raise ValueError('Slope binding raw hashes differ from original raw bytes.')
        if binding['experimental_metadata'] != [self.metadata[record] for record in records]:
            raise ValueError('Slope metadata differ from the original raw-bound declaration.')
        # Replay the public immutable binding contract from verified producer inputs.
        # This checks all nested identities, target metadata and realized maps together.
        source_keys = binding['ordered_full_raw_source_keys']
        if len(source_keys) != len(axes) or any(
                _canonical(key) != _canonical(axis[3]) for key, axis in zip(source_keys, axes, strict=True)):
            raise ValueError('Slope binding source keys differ from its original raw records.')
        replay = bind_slope_results((row,), {row.identity: basis}, run_id=self.run_id,
            raw_sha256_by_record={key: self.raw[axis[3]].payload['raw_sha256']
                                  for key, axis in zip(source_keys, axes, strict=True)},
            metadata_by_record={record: ExperimentalMetadata.from_dict(self.metadata[record]) for record in records})
        if _plain(binding) != _plain(replay.bindings[0]):
            raise ValueError('Slope binding identity, target or slope map differs from its retained producer inputs.')
        values = [basis['original_centers_cm1'][index] for index in indices]
        identity_mask = [basis['identity_valid_mask'][index] for index in indices]
        center_payload = {'estimate_id': _hash({'kind': 'original_fitted_centers', 'run_id': self.run_id,
                           'row_identity': identity, 'basis_id': basis['basis_id']}),
            'record_ids': records, 'component_id': identity[4], 'center_definition': 'component_model_maximum',
            'row_identity': identity, 'member_axis_indices': indices, 'values': values,
            'identity_valid_mask': identity_mask, 'basis_id': basis['basis_id']}
        center = self.add(ProvenanceNode('center_estimate', center_payload, (fit.node_id, covariance.node_id),
            **_state(all(_finite(value) for value in values) and all(identity_mask), 'fitted_center_or_identity_unavailable')))
        self.centers[identity] = center
        native = binding.get('estimate')
        if native is not None:
            native_estimate = SlopeEstimateIdentity.from_dict(native)
            if native_estimate.run_id != self.run_id or native_estimate.row_identity != identity:
                raise ValueError('Native estimate is bound to another run or slope row.')
            if tuple(native_estimate.record_sha256s) != tuple(self.raw[record].payload['raw_sha256'] for record in records):
                raise ValueError('Native estimate raw identities differ from its actual original centers.')
            if tuple(native_estimate.estimator.target.design.record_ids) != records:
                raise ValueError('Native estimate design differs from its actual original center order.')
            linear_map = np.asarray(native_estimate.linear_map)
            if not np.isclose(linear_map @ np.asarray(values), row.slope, rtol=1e-11, atol=1e-10):
                raise ValueError('Native slope map does not reproduce the actual primary slope.')
            if covariance.payload['values'] is None or row.standard_error is None:
                raise ValueError('Native weighted estimate has no actual covariance interval.')
            local = np.asarray(covariance.payload['values'])[np.ix_(indices, indices)]
            if not np.isclose(covariance_bilinear(linear_map, local, linear_map), row.standard_error ** 2, rtol=1e-9, atol=1e-14):
                raise ValueError('Native slope map covariance differs from the actual primary uncertainty.')
            estimate_id = native_estimate.estimate_id
        else:
            descriptive_map = binding.get('descriptive_original_center_map')
            if _finite(row.slope):
                linear_map = np.asarray(descriptive_map, dtype=float)
                if (linear_map.shape != (len(values),) or not np.isfinite(linear_map).all() or
                        not np.isclose(linear_map @ np.asarray(values), row.slope, rtol=1e-11, atol=1e-10)):
                    raise ValueError('Descriptive slope map does not reproduce the actual primary slope.')
            estimate_id = _hash({'kind': 'descriptive_graph_identity', 'run_id': self.run_id,
                'row_identity': identity, 'basis_id': basis['basis_id'], 'value': row.slope,
                'binding_id': binding['binding_id'], 'method': row.method, 'source_status': row.status,
                'target': binding['target'], 'member_axis_indices': indices,
                'record_sha256s': [self.raw[record].payload['raw_sha256'] for record in records],
                'descriptive_original_center_map': descriptive_map})
        slope = self.add(ProvenanceNode('slope_estimate', {
            'estimate_id': estimate_id, 'record_ids': records, 'component_id': identity[4],
            'center_definition': 'component_model_maximum', 'row_identity': identity,
            'member_axis_indices': indices, 'value': row.slope, 'method': row.method,
            'source_status': row.status, 'native_estimate_identity': native,
            'identity_kind': 'native_estimate_identity' if native else 'descriptive_graph_identity',
            'target': binding['target'], 'primary_center_map': basis.get('full_slope_map'),
            'descriptive_original_center_map': binding.get('descriptive_original_center_map'),
        }, (center.node_id, covariance.node_id, self.protocol.node_id),
            **_state(_finite(row.slope), row.uncertainty_unavailable_reason or 'slope_unavailable')))
        self.slopes[identity] = slope
        self.uncertainty(slope, row.interval_95, row.interval_type, row.uncertainty_unavailable_reason, covariance)

    def uncertainty(self, estimate, interval, interval_type, reason, covariance=None):
        available = interval is not None
        reason = reason or 'conditional_interval_unavailable'
        parents = (estimate.node_id, self.protocol.node_id) + (() if covariance is None else (covariance.node_id,))
        self.uncertainties.append(self.add(ProvenanceNode('uncertainty', {
            'estimate_id': estimate.payload['estimate_id'], 'interval': interval,
            'interval_level': .95 if available else None, 'interval_type': interval_type,
            'uncertainty_kind': 'conditional_plugin', 'interval_validated': False,
            'unavailable_reason': None if available else reason,
        }, parents, **_state(available, reason))))

    def aggregate(self, result):
        original = result.aggregation
        if original is None or not original.ordered_member_ids:
            return
        rows = tuple(original.ordered_member_ids)
        if any(row not in self.slopes for row in rows):
            raise ValueError('Observed aggregate has an unbound slope row.')
        slopes = tuple(self.slopes[row] for row in rows)
        estimate_ids = tuple(node.payload['estimate_id'] for node in slopes)
        if original.ordered_estimate_ids and original.ordered_estimate_ids != estimate_ids:
            raise ValueError('Observed aggregate differs from actual bound native estimate identities.')
        aggregation = original if original.ordered_estimate_ids else replace(original, ordered_estimate_ids=estimate_ids)
        covariance = None
        if original.effective_covariance is not None:
            covariance = self.add(ProvenanceNode('covariance', {'basis_kind': 'slope',
                'ordered_member_ids': rows, 'values': original.effective_covariance,
                'source': original.covariance_source, 'source_covariance_id': original.source_covariance_id,
                'purpose': 'actual_effective_observed_aggregate_covariance'},
                tuple(self.centers[row].node_id for row in rows)))
        payload = {'estimate_id': _hash({'run_id': self.run_id, 'aggregation': aggregation.to_dict(),
                   'mean': result.mean_slope}), 'aggregation': aggregation.to_dict(),
            'original_aggregation': original.to_dict(), 'mean': result.mean_slope,
            'standard_error': result.standard_error, 'method': result.method, 'source_status': result.status,
            'graph_identity_binding_added': not bool(original.ordered_estimate_ids)}
        parents = tuple(node.node_id for node in slopes) + (() if covariance is None else (covariance.node_id,))
        node = self.add(ProvenanceNode('aggregate_summary', payload, parents))
        self.aggregates.append(node)
        self.uncertainty(node, result.interval_95, result.interval_type, result.uncertainty_unavailable_reason, covariance)

    def primary_figure_sources(self, rows, region_id, panel_id):
        """Replay source tables from retained arrays; never rerun a numerical fit."""
        if panel_id == 'P0':
            from .stark_preprocessing_evidence import preprocessing_panel_rows, preprocessing_source_tables
            tables = self.preprocessing_tables or preprocessing_source_tables(self.result)
            if _plain(rows) != _plain(preprocessing_panel_rows(tables, region_id)):
                raise ValueError('P0 preprocessing source rows differ from replayed and retained native evidence.')
            return
        raw_kinds = {'raw_native', 'raw_native_roi'}
        primary_panel = panel_id in {'M1', 'M2', 'M2-shape'} or panel_id.startswith('S1')
        if not primary_panel and not any(row.get('row_kind') in raw_kinds for row in rows):
            return
        from .stark_fit_figures import stark_fit_source_tables
        regions = [region for region in self.result.region_results if region.region.region_id == region_id]
        if len(regions) != 1:
            raise ValueError('Figure primary source region is unavailable or ambiguous.')
        region = regions[0]
        raw = {_canonical(record.filepath): record for record in self.result.raw_records}
        lookup = None
        if primary_panel:
            if not hasattr(self, '_figure_source_tables'):
                self._figure_source_tables = {}
            if region_id not in self._figure_source_tables:
                tables = stark_fit_source_tables(self.result, region_id=region_id)
                self._figure_source_tables[region_id] = {
                    (row['row_kind'], _canonical(row['record_id']), row.get('fit_id'),
                     row.get('point_index'), row.get('component_id'), row.get('quantity')): row
                    for table in tables.values() for row in table}
            lookup = self._figure_source_tables[region_id]
        for row in rows:
            kind = row.get('row_kind')
            if kind in raw_kinds:
                record = raw.get(_canonical(row.get('record_id')))
                if record is None:
                    raise ValueError('Figure raw source record is unavailable.')
                x, y = np.asarray(record.wavenumbers), np.asarray(record.intensities)
                index, point = row.get('native_index'), row.get('point_index')
                indices = np.arange(len(x)) if kind == 'raw_native' else np.flatnonzero(
                    (x >= region.region.bounds_cm1[0]) & (x <= region.region.bounds_cm1[1]))
                if (type(index) is not int or type(point) is not int or point < 0 or point >= len(indices)
                        or index != int(indices[point]) or row.get('x') != _plain(x[index])
                        or row.get('y') != _plain(y[index])):
                    raise ValueError('Figure raw source values or indices differ from the actual native arrays.')
            elif lookup is not None and kind != 'observed_count':
                expected_kind = 'residual_corrected' if kind == 'unstandardized_residual' else kind
                key = (expected_kind, _canonical(row.get('record_id')), row.get('fit_id'),
                       row.get('point_index'), row.get('component_id'), row.get('quantity'))
                expected = lookup.get(key)
                if expected is None or any(_plain(row.get(field)) != _plain(value)
                        for field, value in expected.items() if field not in {'region_id', 'row_kind'}):
                    raise ValueError('Figure primary source differs from the actual retained source table.')
            elif lookup is not None and kind == 'observed_count':
                actual = [record.filepath for record in raw.values()
                    if (record.spot_folder or record.spot_letter or 'unknown') == row.get('observed_spot_label')
                    and (None if record.metadata.get('is_voltage_applied') is False else _plain(record.voltage)) == row.get('potential_v')]
                supplied = row.get('record_ids', ())
                if (type(row.get('count')) is not int or row['count'] != len(actual)
                        or sorted(_canonical(value) for value in supplied) != sorted(_canonical(value) for value in actual)):
                    raise ValueError('Figure primary source count differs from the actual observed records.')

    def figure_sources(self, rows, region_id, panel_id):
        self.primary_figure_sources(rows, region_id, panel_id)
        raw_by_path = {_canonical(record): record for record in self.raw}
        records, estimates, covariance_sources = [], [], {}
        primary = {'center', 'spot_slope', 'summary', 'aggregate_weight', 'center_covariance'}

        def raw_record(value):
            if value is None:
                return
            canonical = _canonical(value)
            if canonical not in raw_by_path:
                raise ValueError('Figure source record has no actual package raw spectrum.')
            records.append(raw_by_path[canonical])

        def member(identity, *, slope=False):
            if (not isinstance(identity, (list, tuple)) or len(identity) != 6
                    or not all(isinstance(value, str) and value for value in identity)):
                raise ValueError('Figure source identity must contain six actual producer fields.')
            identity = tuple(identity)
            if identity not in self.centers or identity[0] != region_id:
                raise ValueError('Figure source identity has no actual primary estimate in its region.')
            node = self.slopes[identity] if slope else self.centers[identity]
            estimates.append(node)
            records.extend(node.payload['record_ids'])
            return identity

        allowed = {'M3': {'center', 'spot_slope', 'summary', 'aggregate_weight'},
                   'S2': {'center_covariance', 'covariance_status'}}
        for row in rows:
            kind = row.get('row_kind')
            if panel_id in allowed and kind not in allowed[panel_id]:
                raise ValueError('Figure primary row kind is missing or unsupported for its panel.')
            if kind in {'center', 'spot_slope'} and row.get('row_identity') is None:
                raise ValueError('Figure source identity is required for a primary center or slope row.')
            if kind == 'summary' and (not isinstance(row.get('source'), Mapping)
                    or not isinstance(row.get('ordered_member_ids'), (list, tuple))
                    or not row['ordered_member_ids'] or 'value' not in row or 'interval' not in row):
                raise ValueError('Figure source identity and separate hierarchy receipt are required for a summary.')
            if kind == 'aggregate_weight' and (not _finite(row.get('weight')) or not row.get('summary_kind')):
                raise ValueError('Figure source identity and declared hierarchy coefficient are required for a weight.')
            if kind == 'covariance_status' and (set(row) != {'row_kind', 'status', 'reason'}
                    or row.get('status') != 'unavailable' or not row.get('reason')):
                raise ValueError('Figure primary row kind requires an explicit unavailable covariance receipt.')
            if panel_id != 'S4':
                for key, value in row.items():
                    if key.endswith('record_id') and value is not None:
                        raw_record(value)
                    elif key.endswith('record_ids') and isinstance(value, (list, tuple)):
                        for record in value:
                            raw_record(record)
            identity = row.get('row_identity')
            if kind in primary and identity is not None:
                identity = member(identity, slope=kind == 'spot_slope')
                binding = self.bindings[identity]
                native_id = (binding.get('estimate') or {}).get('estimate_id')
                if row.get('estimate_id') != native_id:
                    raise ValueError('Figure source estimate ID differs from its actual native slope binding.')
                if kind == 'spot_slope':
                    node = self.slopes[identity]
                    if _plain(row.get('value')) != node.payload['value']:
                        raise ValueError('Figure slope value differs from its actual primary estimate.')
                    if row.get('target_id') != binding['target']['target_id']:
                        raise ValueError('Figure slope target differs from its actual bound target.')
                    original = next(item for region in self.result.region_results
                                    for item in region.spot_slopes if item.identity == identity)
                    actual = {'interval': original.interval_95, 'status': original.status,
                        'method': original.method, 'observed_voltage_count': original.voltage_count,
                        'uncertainty_unavailable_reason': original.uncertainty_unavailable_reason,
                        'inference': {} if original.inference is None else asdict(original.inference)}
                    if any(_plain(row.get(key)) != _plain(value) for key, value in actual.items()):
                        raise ValueError('Figure slope interval or inference differs from its actual primary estimate.')
                if kind == 'center':
                    basis = binding['basis']
                    axis = tuple(row['axis_id'])
                    axes = tuple(tuple(value) for value in basis['center_axis_order'])
                    if axis not in axes or axes.index(axis) != row['axis_index']:
                        raise ValueError('Figure center axis differs from its original fitted basis.')
                    if row.get('center_cm1') != basis['original_centers_cm1'][axes.index(axis)]:
                        raise ValueError('Figure center value differs from its actual original fitted center.')
                    if row.get('covariance_id') != binding['full_center_covariance_id']:
                        raise ValueError('Figure center covariance identity differs from its actual producer.')
                    from .stark_inference_figures import reference_center_table
                    if not hasattr(self, '_figure_center_tables'):
                        self._figure_center_tables = {}
                    reference_key = (identity, row.get('reference_record_id'))
                    if reference_key not in self._figure_center_tables:
                        self._figure_center_tables[reference_key] = {item['axis_index']: item for item in
                            reference_center_table(binding, row.get('reference_record_id'))['rows']}
                    expected = self._figure_center_tables[reference_key].get(row['axis_index'])
                    if expected is None or any(_plain(row.get(key)) != _plain(value)
                            for key, value in expected.items() if key != 'reference_unavailable_reason'):
                        raise ValueError('Figure center display differs from its actual full-basis transformation.')
            if kind == 'summary':
                for identity in row.get('ordered_member_ids', ()):
                    member(identity, slope=True)
            if kind == 'aggregate_weight':
                member(row['member_id'], slope=True)
            if kind == 'center_covariance':
                covariance_id = row.get('covariance_id')
                if covariance_id not in covariance_sources:
                    matches = [binding for identity, binding in self.bindings.items()
                               if identity[0] == region_id and binding['full_center_covariance_id'] == covariance_id]
                    if not matches:
                        raise ValueError('Figure covariance has no actual bound full matrix.')
                    basis = matches[0]['basis']
                    covariance_sources[covariance_id] = (tuple(tuple(value) for value in basis['center_axis_order']),
                        np.asarray(basis['matrix_covariance_cm2'], dtype=float))
                    for binding in matches:
                        member(binding['row_identity'])
                axes, matrix = covariance_sources[covariance_id]
                i, j = row['row_index'], row['column_index']
                if type(i) is not int or type(j) is not int or not (0 <= i < len(axes) and 0 <= j < len(axes)):
                    raise ValueError('Figure covariance values or axes require original nonnegative indices.')
                denominator = float(np.sqrt(max(matrix[i, i], 0)) * np.sqrt(max(matrix[j, j], 0)))
                correlation = None if denominator <= 0 else float(matrix[i, j] / denominator)
                if (axes[i] != tuple(row['row_axis_id']) or axes[j] != tuple(row['column_axis_id']) or
                        matrix[i, j] != row['covariance_cm2'] or row.get('correlation') != correlation or
                        row.get('unavailable_reason') != (None if correlation is not None else 'zero_marginal_variance')):
                    raise ValueError('Figure covariance values or axes differ from the full original matrix.')
            if panel_id.startswith(('M2', 'S1')) and row.get('record_id') is not None:
                record = raw_by_path[_canonical(row['record_id'])]
                for identity, center in self.centers.items():
                    if (identity[0] == region_id and record in center.payload['record_ids'] and
                            (row.get('component_id') is None or identity[4] == row['component_id'])):
                        estimates.append(center)
        record_scope = 'actual_source_row_records'
        if not records:
            records = list(self.raw)
            record_scope = 'package_context_only_no_measurement_evidence'
        return _unique(records), tuple({node.node_id: node for node in estimates}.values()), record_scope

    def figures(self, receipt):
        report_assets = [asset for asset in self.manifest['assets'] if asset.get('kind') == 'publication_figures']
        if receipt is None:
            if report_assets:
                raise ValueError('Exported figures require their actual renderer receipt.')
            return ProvenanceGraph(tuple(self.nodes))
        if receipt.get('schema_version') != 1:
            raise ValueError('Unsupported figure export receipt schema.')
        exported = _lookup_unique(receipt['assets'], lambda asset: Path(asset['path']).name, 'figure export asset')
        copied = _lookup_unique(report_assets, lambda asset: Path(asset['path']).name, 'copied figure asset')
        manifest_name = Path(receipt['manifest_path']).name
        if set(copied) != set(exported) | {manifest_name}:
            raise ValueError('Figure export and final report asset memberships differ.')
        for name, asset in exported.items():
            if copied[name]['sha256'] != asset['sha256']:
                raise ValueError('Figure export bytes differ from the final report asset.')
        entries = receipt['figures']
        _lookup_unique(entries, lambda entry: entry['stem'], 'figure panel stem')
        original = {'schema_version': 1, 'type': 'stark_fit_figure_export',
            'figures': [{key: value for key, value in entry.items() if key != 'source_rows'} for entry in entries],
            'assets': [{'path': Path(asset['path']).name, 'sha256': asset['sha256']} for asset in receipt['assets']]}
        manifest_hash = receipt['manifest_sha256']
        manifest_hashes = {sha256(canonical_json_bytes(original) + newline).hexdigest()
                           for newline in (bytes((10,)), bytes((13, 10)))}
        if manifest_hash not in manifest_hashes or copied[manifest_name]['sha256'] != manifest_hash:
            raise ValueError('Figure receipt differs from its exact exported manifest bytes.')
        style_data = receipt.get('style', {})
        represented, claims = set(), []
        for entry in entries:
            stem = entry['stem']
            rows = entry['source_rows']
            if len(rows) != entry['table_rows'] or _hash(rows) != entry['table_sha256']:
                raise ValueError('Figure source rows differ from their renderer table digest.')
            metadata = entry.get('metadata', {})
            if metadata.get('source_table_content_id', entry['table_sha256']) != entry['table_sha256']:
                raise ValueError('Figure source table identity differs from its exact rows.')
            if metadata.get('run_id', self.run_id) != self.run_id:
                raise ValueError('Figure export belongs to a different analysis run.')
            panel_content = _hash({'panel_id': entry['panel_id'], 'region_id': entry['region_id'],
                'source_table_content_id': entry['table_sha256'], 'style': style_data, 'choice': metadata.get('choice')})
            if metadata.get('panel_content_id', panel_content) != panel_content:
                raise ValueError('Figure panel content identity differs from its renderer inputs.')
            names = [name for name in exported if name.startswith(stem + '.') or name == stem + '-caption.txt']
            expected_names = {stem + suffix for suffix in ('.pdf', '.svg', '.png', '.csv', '-caption.txt')}
            if set(names) != expected_names:
                raise ValueError('Figure panel requires its exact PDF, SVG, PNG, CSV and caption assets.')
            table_name = stem + '.csv'
            buffer = StringIO(newline='')
            writer = csv.DictWriter(buffer, fieldnames=sorted({key for row in rows for key in row}))
            writer.writeheader()
            writer.writerows({key: canonical_json_bytes(value).decode('utf-8') if isinstance(value, (list, dict, tuple)) else value
                              for key, value in row.items()} for row in rows)
            if sha256(buffer.getvalue().encode('utf-8')).hexdigest() != exported[table_name]['sha256']:
                raise ValueError('Figure source rows differ from their exact exported CSV bytes.')
            caption_text = entry['caption'] + chr(10)
            caption_hashes = {sha256(value.encode('utf-8')).hexdigest() for value in
                              (caption_text, caption_text.replace(chr(10), chr(13) + chr(10)))}
            if exported[stem + '-caption.txt']['sha256'] not in caption_hashes:
                raise ValueError('Figure caption differs from its exact exported bytes.')
            self.figure_panel(entry, rows, names, copied, style_data, claims)
            represented.update(names)
        if represented != set(exported):
            raise ValueError('Figure export contains assets without an actual panel receipt.')
        self.add(ProvenanceNode('exact_table', {'record_ids': tuple(self.raw), 'estimate_ids': (),
            'asset_path': copied[manifest_name]['path'], 'table_sha256': manifest_hash,
            'source_table': 'figure_export_manifest', 'record_binding': 'package_context_only_no_measurement_evidence'},
            tuple(node.node_id for node in self.raw.values())))
        graph = ProvenanceGraph(tuple(self.nodes))
        updates = {}
        for claim, scope_reason in claims:
            reasons = graph.claim_support_reasons(claim.node_id)
            if not self.primary_attested:
                reasons = _unique((*reasons, 'original_primary_source_unavailable'))
            if scope_reason:
                reasons = _unique((*reasons, scope_reason))
            updates[claim.node_id] = replace(claim, status='unsupported' if reasons else 'available', reason_codes=reasons)
        self.nodes = [updates.get(node.node_id, node) for node in self.nodes]
        return ProvenanceGraph(tuple(self.nodes))

    def figure_panel(self, entry, rows, names, copied, style_data, claims):
        records, estimates, record_scope = self.figure_sources(rows, entry['region_id'], entry['panel_id'])
        estimate_ids = _unique(node.payload['estimate_id'] for node in estimates)
        uncertainty = tuple(node for node in self.uncertainties if node.payload['estimate_id'] in estimate_ids)
        parents = tuple(self.raw[record] for record in records) + estimates + uncertainty
        if entry['panel_id'] == 'P0':
            if self.preprocessing is not None:
                parents += (self.preprocessing,)
            context_records = {row['record_id'] for row in rows
                               if row.get('row_kind') == 'preprocessing_baseline_context'}
            parents += tuple(node for node in self.nodes if node.kind == 'fit_run'
                and node.payload.get('region_id') == entry['region_id']
                and context_records.intersection(node.payload['record_ids']))
        table_asset = copied[entry['stem'] + '.csv']
        secondary = entry['panel_id'] in {'M4', 'S3', 'S4'} or entry['panel_id'].startswith('M2-challenger')
        hierarchy_receipt = any(row.get('row_kind') in {'summary', 'aggregate_weight'} for row in rows)
        producer_scope = ('mixed_validated_primary_and_unvalidated_hierarchy_receipt' if hierarchy_receipt else
            'separate_diagnostic_receipt_with_primary_parents_only_when_explicit' if secondary else
            'actual_retained_primary_estimates_and_source_records')
        if entry['panel_id'] == 'P0':
            producer_scope = 'replayed_full_range_preprocessing_and_retained_baseline_context'
        table = self.add(ProvenanceNode('exact_table', {'record_ids': records, 'estimate_ids': estimate_ids,
            'asset_path': table_asset['path'], 'table_sha256': table_asset['sha256'],
            'source_table': entry['stem'], 'source_rows_sha256': entry['table_sha256'],
            'source_row_count': len(rows), 'record_binding': record_scope,
            'numerical_producer_scope': producer_scope}, tuple(node.node_id for node in parents)))
        style = self.add(byte_source('figure_style', canonical_json_bytes({
            'profile': style_data, 'physical_size_mm': entry['physical_size_mm']})))
        claim = self.add(ProvenanceNode('claim', {'claim_type': 'empirical',
            'statement': entry['caption'], 'source_table': entry['stem'],
            'population_inference_supported': False}, (table.node_id,),
            status='unsupported', reason_codes=('support_evaluation_pending',)))
        scope_reason = ('separate_hierarchy_numerical_producer_unvalidated' if hierarchy_receipt else
                        'separate_diagnostic_numerical_producer_not_bound_as_primary' if secondary else None)
        if record_scope != 'actual_source_row_records':
            scope_reason = 'package_context_does_not_establish_measurement_evidence'
        claims.append((claim, scope_reason))
        panel_id = f"{entry['panel_id']}:{entry['region_id']}:{entry['stem']}"
        self.add(ProvenanceNode('figure_panel', {'panel_id': panel_id,
            'panel_label': entry['panel_id'], 'region_id': entry['region_id'],
            'record_ids': records, 'estimate_ids': estimate_ids,
            'source_rows_sha256': entry['table_sha256'],
            'renderer_entry': {key: value for key, value in entry.items() if key != 'source_rows'},
            'record_binding': record_scope, 'numerical_producer_scope': producer_scope,
            'assets': [{'path': copied[name]['path'], 'sha256': copied[name]['sha256']} for name in names]},
            (table.node_id, claim.node_id, style.node_id)))

    def tables(self):
        raw_parents = tuple(self.raw.values())
        all_centers = tuple(self.centers.values())
        all_slopes = tuple(self.slopes.values())
        empirical_claims = []
        for asset in self.manifest['assets']:
            if asset.get('kind') in {'analysis_report', 'publication_figures'}:
                continue
            name = Path(asset['path']).stem
            if name.startswith('preprocessing_'):
                estimates, uncertainties = (), ()
            elif name in {'native_spectra', 'acquisition_metadata', 'coverage_availability'} or name.startswith('measured_'):
                estimates, uncertainties = (), ()
            elif name == 'aggregate_slopes' or name == 'hierarchy_summaries':
                estimates = all_slopes + tuple(self.aggregates)
                ids = {item.payload['estimate_id'] for item in estimates}
                uncertainties = tuple(item for item in self.uncertainties if item.payload['estimate_id'] in ids)
            elif name in {'spot_slopes', 'trend_diagnostics'}:
                estimates = all_centers + all_slopes
                ids = {item.payload['estimate_id'] for item in all_slopes}
                uncertainties = tuple(item for item in self.uncertainties if item.payload['estimate_id'] in ids)
            else:
                estimates, uncertainties = all_centers, ()
            parents = raw_parents + estimates + uncertainties
            if name.startswith('preprocessing_'):
                from .stark_preprocessing_evidence import preprocessing_source_tables
                source_tables = self.preprocessing_tables or preprocessing_source_tables(self.result)
                expected_rows = _plain(source_tables.get(name))
                if expected_rows is None:
                    raise ValueError('Unknown preprocessing source table.')
                buffer = StringIO(newline='')
                fields = list(dict.fromkeys(key for row in expected_rows for key in row))
                writer = csv.DictWriter(buffer, fieldnames=fields)
                if fields:
                    import json
                    writer.writeheader()
                    writer.writerows({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                        if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()}
                        for row in expected_rows)
                if sha256(buffer.getvalue().encode('utf-8')).hexdigest() != asset['sha256']:
                    raise ValueError('Exact preprocessing table differs from replayed and retained source values.')
                if self.preprocessing is not None:
                    parents += (self.preprocessing,)
                if name == 'preprocessing_baseline_context':
                    contexts = {(row['region_id'], row['record_id']) for row in expected_rows}
                    parents += tuple(node for node in self.nodes if node.kind == 'fit_run' and any(
                        (node.payload.get('region_id'), record) in contexts for record in node.payload['record_ids']))
            table = self.add(ProvenanceNode('exact_table', {
                'record_ids': tuple(self.raw), 'estimate_ids': _unique(item.payload['estimate_id'] for item in estimates + uncertainties),
                'table_sha256': asset['sha256'], 'asset_path': asset['path'], 'source_table': name,
                'table_binding': 'exact_export_bytes',
                'numerical_producer_scope': ('separate_measured_diagnostic_receipt; raw_ancestry_only' if name.startswith('measured_')
                    else 'availability_receipts_not_transferred_to_measured_validation' if name == 'coverage_availability'
                    else 'replayed_preprocessing_and_retained_baseline_context' if name.startswith('preprocessing_')
                    else 'retained_primary_analysis'),
            }, tuple(item.node_id for item in parents)))
            if estimates:
                empirical_claims.append(self.add(ProvenanceNode('claim', {
                    'claim_type': 'empirical', 'statement': 'The exact table reports these retained conditional fitted quantities.',
                    'source_table': name, 'population_inference_supported': False,
                }, (table.node_id,), status='unsupported', reason_codes=('support_evaluation_pending',))))
                self.add(ProvenanceNode('claim', {
                    'claim_type': 'experimental', 'statement': 'Population Stark inference has not been established by this package.',
                    'source_table': name, 'independent_unit_count': None,
                }, (table.node_id, self.experiment.node_id), status='unsupported',
                    reason_codes=('independent_experimental_units_unconfirmed', 'measured_population_interval_not_validated')))
        graph = ProvenanceGraph(tuple(self.nodes))
        updates = {}
        for claim in empirical_claims:
            reasons = graph.claim_support_reasons(claim.node_id)
            if not self.primary_attested:
                reasons = _unique((*reasons, 'original_primary_source_unavailable'))
            updates[claim.node_id] = replace(claim, status='unsupported' if reasons else 'available', reason_codes=reasons)
        self.nodes = [updates.get(node.node_id, node) for node in self.nodes]
        return ProvenanceGraph(tuple(self.nodes))


def build_package_graph(report_manifest, result, protocol, *, run_id, source, environment, parsed_basis, bindings, tables=None, primary_fit_execution='unavailable', figure_exports=None):
    """Bind an immutable final report to exact raw bytes and retained fit estimates.

    ``tables`` is accepted for the package caller's table inventory. Authoritative
    managed paths and byte hashes always come from the finalized report callback.
    No fitting, uncertainty calibration or experimental validation occurs here.
    """
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError('Publication graph requires the actual run identity.')
    builder = _Builder(report_manifest, result, protocol, run_id, source, environment, parsed_basis, bindings, primary_fit_execution)
    regions = _lookup_unique(report_manifest['regions'], lambda item: item['region']['region_id'], 'report region')
    if set(regions) != {item.region.region_id for item in result.region_results}:
        raise ValueError('Final result regions differ from the exact report regions.')
    for region in result.region_results:
        builder.region(region, regions[region.region.region_id])
    builder.tables()
    return builder.figures(figure_exports)
