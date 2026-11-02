from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import time
from typing import Callable
from uuid import uuid4

import numpy as np

from .config import AnalysisConfig, acquisition_profile_sha256
from .io import load_spectral_record
from .publication_metadata import ExperimentalMetadata, parse_experimental_metadata
from .scenarios import _profile_from_dict, analysis_plan_from_dict, analysis_plan_to_dict
from .types import AnalysisResult, GalleryBuildResult, ResolvedAnalysisPlan


RUN_SCHEMA = 'sers-stark-publication-run/v1'
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_ROOT = Path(__file__).resolve().parents[1]


def _digest(value: object) -> str:
    return sha256(_json_bytes(value)).hexdigest()


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _json_read(path: Path) -> dict:
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=pairs,
                       parse_constant=lambda value: (_ for _ in ()).throw(
                           ValueError(f'Non-finite JSON constant: {value}')))
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object: {path}')
    return value


def _plain(value: object, nonfinite: list[str], location: str = '$') -> object:
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), nonfinite, location)
    if isinstance(value, np.generic):
        return _plain(value.item(), nonfinite, location)
    if hasattr(value, 'to_dict') and callable(value.to_dict):
        return _plain(value.to_dict(), nonfinite, location)
    if isinstance(value, GalleryBuildResult):
        return _plain({'status': value.status, 'ordered_manifest': value.ordered_manifest,
                       'omissions': value.omissions, 'rendered_figure_keys': list(value.figures),
                       'figure_representation': 'rendered objects require separate figure assets'},
                      nonfinite, location)
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name), nonfinite, f'{location}.{field.name}')
                for field in fields(value)}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f'Non-string JSON key at {location}')
        return {key: _plain(item, nonfinite, f'{location}.{key}') for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        if type(value).__name__ == '_FrozenJsonObject':
            return _plain(dict(value), nonfinite, location)
        return [_plain(item, nonfinite, f'{location}[{index}]') for index, item in enumerate(value)]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        nonfinite.append(location)
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'Unsupported portable value at {location}: {type(value).__name__}')


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(_json_bytes(value) + b'\n')


def _reference(value: object, base: Path) -> tuple[Path, dict]:
    if not isinstance(value, Mapping) or set(value) - {'path', 'sha256', 'scope'} or not {'path', 'sha256'} <= set(value):
        raise ValueError('Artifact references require path and sha256, with optional scope.')
    if not isinstance(value['path'], str) or not value['path'] or not isinstance(value['sha256'], str) or not _SHA.fullmatch(value['sha256']):
        raise ValueError('Artifact references require a path and full SHA256.')
    path = Path(value['path'])
    path = path if path.is_absolute() else base / path
    path = path.resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest() != value['sha256']:
        raise ValueError(f'Artifact SHA256 mismatch: {path}')
    return path, dict(value)


@dataclass(frozen=True)
class FrozenPublicationRun:
    payload: dict
    config: AnalysisConfig
    plan: ResolvedAnalysisPlan
    source_path: Path
    source_sha256: str
    validation_protocol: object | None
    referenced_artifacts: tuple[tuple[Path, dict], ...]

    @property
    def selection_id(self) -> str:
        return _digest({'analysis_config': self.payload['analysis_config'],
                        'analysis_plan': self.payload['analysis_plan'],
                        'measured_diagnostics': self.payload['measured_diagnostics'],
                        'sampling_assumptions': self.payload.get('sampling_assumptions')})


def load_frozen_publication_run(path: str | Path) -> FrozenPublicationRun:
    source = Path(path).resolve(strict=True)
    payload = _json_read(source)
    required = {'schema_version', 'analysis_config', 'analysis_plan', 'measured_diagnostics'}
    optional = {'description', 'selection_basis', 'unknown_metadata', 'validation_protocol',
                'validation_receipts', 'sampling_assumptions'}
    if not required <= set(payload) or set(payload) - required - optional or payload['schema_version'] != 1:
        raise ValueError('Unsupported frozen publication run schema.')
    from .stark_measured_diagnostics import validate_settings
    validate_settings(payload['measured_diagnostics'])
    if payload.get('sampling_assumptions') is not None:
        from .stark_hierarchy import SamplingAssumptions
        assumptions = payload['sampling_assumptions']
        if not isinstance(assumptions, dict) or set(assumptions) != {field.name for field in fields(SamplingAssumptions)}:
            raise ValueError('Sampling assumptions must explicitly contain every declared field.')
        SamplingAssumptions(**assumptions)
    config_data = payload['analysis_config']
    if not isinstance(config_data, dict) or set(config_data) != {field.name for field in fields(AnalysisConfig)}:
        raise ValueError('Frozen analysis_config must explicitly contain every AnalysisConfig field.')
    config_values = dict(config_data)
    profile_payload = json.loads(json.dumps(config_values['acquisition_profile']))
    # dataclasses.asdict represents the immutable baseline parameter pairs as a list.
    parameters = profile_payload.get('discovery', {}).get('baseline', {}).get('parameters')
    if isinstance(parameters, list):
        if any(not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str)
               for pair in parameters) or len({pair[0] for pair in parameters}) != len(parameters):
            raise ValueError('Frozen baseline parameters contain malformed or duplicate entries.')
        profile_payload['discovery']['baseline']['parameters'] = dict(parameters)
    config_values['acquisition_profile'] = _profile_from_dict(profile_payload)
    config_values['group_kinds'] = tuple(config_values['group_kinds'])
    config = AnalysisConfig(**config_values)
    plan = analysis_plan_from_dict(payload['analysis_plan'])
    if not isinstance(plan, ResolvedAnalysisPlan):
        raise ValueError('Frozen publication analysis requires a currently resolved analysis plan.')
    if analysis_plan_to_dict(plan) != payload['analysis_plan']:
        raise ValueError('Frozen plan changed during loading; freeze a fresh current assessment.')
    if acquisition_profile_sha256(plan.acquisition_profile) != config.acquisition_profile_sha256:
        raise ValueError('Frozen analysis plan and config use different acquisition profiles.')
    artifacts = []
    validation_protocol = None
    if payload.get('validation_protocol') is not None:
        from .stark_validation_protocol import load_stark_protocol
        reference = _reference(payload['validation_protocol'], source.parent)
        artifacts.append(reference)
        validation_protocol = load_stark_protocol(reference[0])
    receipts = payload.get('validation_receipts', [])
    if not isinstance(receipts, list):
        raise ValueError('validation_receipts must be a list of exact artifact references.')
    for item in receipts:
        reference = _reference(item, source.parent)
        if reference[1].get('scope') not in {'development', 'spectrum_interval_final', 'hierarchy_final'}:
            raise ValueError('Validation receipt requires its explicit development or final scope.')
        artifacts.append(reference)
    return FrozenPublicationRun(payload, config, plan, source, sha256(source.read_bytes()).hexdigest(),
                                validation_protocol, tuple(artifacts))


def load_publication_inputs(path: str | Path) -> tuple[list, dict, dict, dict]:
    source = Path(path).resolve(strict=True)
    manifest = _json_read(source)
    if not manifest:
        raise ValueError('Input manifest cannot be empty.')
    records, raw_hashes, metadata, parsed_basis = [], {}, {}, {}
    canonical_paths = set()
    for original_path, entry in manifest.items():
        raw_path = Path(original_path)
        if not raw_path.is_absolute():
            raise ValueError('Raw input manifest paths must be absolute.')
        raw_path = raw_path.resolve(strict=True)
        canonical = os.path.normcase(str(raw_path))
        if canonical in canonical_paths:
            raise ValueError('Duplicate canonical raw path in input manifest.')
        canonical_paths.add(canonical)
        explicit_metadata = None
        if isinstance(entry, str):
            expected = entry
        elif isinstance(entry, dict) and set(entry) <= {'sha256', 'experimental_metadata'} and 'sha256' in entry:
            expected, explicit_metadata = entry['sha256'], entry.get('experimental_metadata')
        else:
            raise ValueError('Input entry must be a SHA256 or sha256/experimental_metadata object.')
        if not isinstance(expected, str) or not _SHA.fullmatch(expected):
            raise ValueError('Input SHA256 must be a full lowercase digest.')
        actual = sha256(raw_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Raw input SHA256 mismatch: {raw_path}')
        record = load_spectral_record(str(raw_path))
        declaration = parse_experimental_metadata(explicit_metadata, observed_potential_v=record.voltage)
        record.metadata['publication_metadata'] = declaration.to_dict()
        records.append(record)
        raw_hashes[record.filepath] = actual
        metadata[record.filepath] = declaration
        x = np.asarray(record.wavenumbers, dtype='<f8')
        y = np.asarray(record.intensities, dtype='<f8')
        parsed_basis[record.filepath] = {
            'manifest_path': original_path, 'raw_sha256': actual, 'sample_count': len(x),
            'native_grid_sha256': sha256(x.tobytes()).hexdigest(),
            'native_intensity_sha256': sha256(y.tobytes()).hexdigest(),
            'array_encoding': 'float64 little endian, original parsed order',
            'observed_potential_v': record.voltage, 'experimental_metadata': declaration.to_dict(),
        }
    return records, raw_hashes, metadata, parsed_basis


def analysis_code_snapshot(root: Path = _ROOT) -> dict:
    paths = sorted((root / 'sers_core').rglob('*.py'))
    paths += [path for path in (root / 'SERS data analysis local.py',
                               root / 'scripts' / 'run_stark_publication_validation.py') if path.is_file()]
    files = {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest() for path in paths}
    return {'files': files, 'analysis_code_digest': _digest(files),
            'scope': 'all sers_core Python sources and public CLI entry points'}


def analysis_environment_snapshot() -> dict:
    versions = {}
    for name in ('numpy', 'scipy', 'pandas', 'matplotlib', 'scikit-learn', 'ipywidgets'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    environment = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
                   'machine': platform.machine(), 'packages': versions,
                   'thread_environment': {key: os.environ.get(key) for key in
                                          ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}}
    return {**environment, 'environment_id': _digest(environment)}


def _raw_unchanged(raw_hashes: dict, parsed_basis: dict) -> None:
    for path, expected in raw_hashes.items():
        if sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Raw source changed during analysis: {path}')
        record = load_spectral_record(path)
        basis = parsed_basis[path]
        for values, key in ((record.wavenumbers, 'native_grid_sha256'),
                            (record.intensities, 'native_intensity_sha256')):
            if sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest() != basis[key]:
                raise ValueError(f'Parsed native array changed during analysis: {path}')


def bind_publication_result(result: AnalysisResult, *, run_id: str, raw_hashes: dict,
                            metadata: dict, sampling_assumptions=None) -> tuple[AnalysisResult, list, list, list]:
    from .analysis import aggregate_spot_slopes, compute_correlated_slope_inference
    from .stark_slope_binding import bind_slope_results
    from .stark_trend_diagnostics import TrendInput, diagnose_trend
    from .stark_hierarchy import HierarchySlopeInput, summarize_hierarchy

    regions, bindings, trends, hierarchies = [], [], [], []
    # Schema-1 plans run the frozen legacy policy, which keeps archived id order.
    location_free_order = result.plan is None or result.plan.schema_version != 1
    for region in result.region_results:
        bases = {}
        choice = region.final_decision.choice
        slopes, covariance, _ = compute_correlated_slope_inference(
            region.region.region_id, f'{choice.family}_{choice.component_count}',
            region.fits, region.final_fit_provenance, basis_collector=bases,
            location_free_order=location_free_order)
        batch = bind_slope_results(slopes, bases, run_id=run_id,
                                   raw_sha256_by_record=raw_hashes, metadata_by_record=metadata)
        aggregates = tuple(row for group in batch.compatible_groups
                           for row in aggregate_spot_slopes(
                               group, covariance, location_free_order=location_free_order))
        regions.append(replace(region, spot_slopes=batch.spot_slopes,
                               slope_covariance=covariance, aggregate_slopes=aggregates))
        bindings.extend(batch.bindings)
        by_identity = {tuple(item['row_identity']): item for item in batch.bindings}
        for binding in batch.bindings:
            basis = binding['basis']
            indices = np.asarray(basis['member_axis_indices'], dtype=int)
            axes = basis['center_axis_order']
            record_ids = tuple(axes[index][3] for index in indices)
            centers = tuple(basis['original_centers_cm1'][index] for index in indices)
            mask = tuple(basis['identity_valid_mask'][index] for index in indices)
            if any(center is None for center in centers):
                trends.append({'row_identity': binding['row_identity'], 'status': 'unavailable',
                               'reason': 'nonfinite_fitted_center'})
                continue
            source_covariance = basis['matrix_covariance_cm2']
            local_covariance = None if source_covariance is None else np.asarray(source_covariance)[np.ix_(indices, indices)]
            series = TrendInput(record_ids, tuple(float.fromhex(axes[index][2]) for index in indices),
                                centers, local_covariance, 'component_model_maximum', mask,
                                None if local_covariance is None else basis['center_covariance_source'])
            trends.append({'row_identity': binding['row_identity'],
                           'basis_relation': 'direct_ordered_center_gls_diagnostic; primary_repeat_voltage_map_retained_in_binding',
                           'diagnostics': diagnose_trend(series).to_dict()})
        for group in batch.compatible_groups:
            included = tuple(row for row in group if row.status in {'slope_included', 'slope_ci_unavailable'} and row.slope is not None)
            if not included:
                hierarchies.append({'region_id': region.region.region_id, 'status': 'unavailable',
                                    'reason': 'no_included_spot_slopes',
                                    'ordered_member_ids': [list(row.identity) for row in group]})
                continue
            cov = None
            if covariance is not None:
                covariance_order = [entry.identity for entry in covariance.order]
                if all(row.identity in covariance_order for row in included):
                    selected = [covariance_order.index(row.identity) for row in included]
                    cov = np.asarray(covariance.values)[np.ix_(selected, selected)]
            declarations, constituent_hashes = [], []
            for row in included:
                binding = by_identity[row.identity]
                member_metadata = [ExperimentalMetadata.from_dict(item) for item in binding['experimental_metadata']]
                first = member_metadata[0]
                membership_fields = ('experiment_id', 'electrode_id', 'batch_id', 'spot_id')
                shared = {field: getattr(first, field) if all(getattr(item, field) == getattr(first, field)
                                                            for item in member_metadata) else None
                          for field in membership_fields}
                declarations.append(ExperimentalMetadata(**shared))
                basis = binding['basis']
                constituent_hashes.append(tuple(dict.fromkeys(binding['ordered_full_raw_sha256s'][index]
                    for index in basis['member_axis_indices'])))
            data = HierarchySlopeInput(tuple(row.identity for row in included), tuple(row.slope for row in included),
                                       cov, tuple(declarations), tuple(constituent_hashes),
                                       tuple(row.inference.target_id if row.inference else None for row in included),
                                       None if cov is None else covariance.source,
                                       None if cov is None else 'correlated_spot_covariance_gls/v1')
            entry = {'region_id': region.region.region_id, 'input': data.to_dict(),
                     'summary': summarize_hierarchy(data, assumptions=sampling_assumptions)}
            # The frozen legacy policy keeps its archived hierarchy receipts.
            subset = None if cov is not None or not location_free_order else covariance_subset_summary(
                included, covariance, declarations, constituent_hashes)
            if subset is not None:
                entry['covariance_subset'] = subset
            hierarchies.append(entry)
    return replace(result, region_results=tuple(regions)), bindings, trends, hierarchies


def covariance_subset_summary(included, covariance, declarations, constituent_hashes) -> dict | None:
    """Native GLS over the SPOTs that carry slope covariance, beside a group that lacks it.

    A multi-basin fit can leave some SPOTs of one band without a usable center
    covariance, or a matrix's joint slope block can be unusable.  The group
    summary then falls back to an equal-weight mean with no interval.  The
    SPOTs that do carry slope covariance still support their own conditional
    GLS interval, so it is kept as a separate, labelled receipt that names each
    omitted SPOT and why it was left out.  Which SPOTs carry covariance is a fit
    outcome, so the interval is conditional on that selection and is never an
    interval for the whole group.  Nothing is returned when fewer than two SPOTs
    carry covariance or when their GLS cannot be formed; this receipt is
    optional and never stops the publication run.
    """
    from .stark_hierarchy import HierarchySlopeInput, _observed_summary

    if covariance is None:
        return None
    position = {entry.identity: index for index, entry in enumerate(covariance.order)}
    covered = [index for index, row in enumerate(included) if row.identity in position]
    if len(covered) < 2 or len(covered) == len(included):
        return None
    selected = [position[included[index].identity] for index in covered]
    try:
        data = HierarchySlopeInput(
            tuple(included[index].identity for index in covered),
            tuple(included[index].slope for index in covered),
            np.asarray(covariance.values)[np.ix_(selected, selected)],
            tuple(declarations[index] for index in covered),
            tuple(constituent_hashes[index] for index in covered),
            tuple(included[index].inference.target_id if included[index].inference else None
                  for index in covered),
            covariance.source, 'correlated_spot_covariance_gls/v1')
    except ValueError:
        return None
    summary = _observed_summary(np.asarray(data.slopes), np.asarray(data.covariance), 'native_weight_gls')
    if summary['aggregate_kind'] != 'native_weight_gls':
        return None
    omitted = [row for index, row in enumerate(included) if index not in covered]
    # A row with its own interval sits outside the slope covariance only when
    # its matrix's joint slope block was unusable; the others have no usable
    # center covariance for their slope (absent or numerically unusable).
    reasons = ['joint_slope_covariance_unusable' if row.status == 'slope_included'
               else row.uncertainty_unavailable_reason or 'slope_covariance_unavailable'
               for row in omitted]
    return {'scope': 'covariance_bearing_spots', 'input': data.to_dict(),
            'ordered_member_ids': [list(row) for row in data.ordered_member_ids],
            'omitted_member_ids': [list(row.identity) for row in omitted], 'omitted_reasons': reasons,
            'covariance_id': data.covariance_id,
            'native_observed': {**summary, 'aggregate_target': 'covariance_bearing_observed_spot_slopes',
                                'conditioning': 'supplied_slope_covariance_block_of_covariance_available_spots'}}


def _validation_evidence(protocol: FrozenPublicationRun, context: dict, mode: str) -> list[dict]:
    evidence = []
    for path, reference in protocol.referenced_artifacts:
        if 'scope' not in reference:
            continue
        receipt = _json_read(path)
        binding = receipt.get('measured_run_binding')
        matching = binding == context
        if binding is not None and not matching:
            raise ValueError('Stale validation receipt: measured run binding differs from current inputs/code/solver/environment.')
        # Existing receipts validate declared synthetic generators, not measured population claims.
        approved = False
        evidence.append({'path': str(path), 'sha256': reference['sha256'], 'scope': reference['scope'],
                         'status': receipt.get('status', 'unspecified'),
                         'measured_run_validation_supported': approved,
                         'transfer_status': 'matching' if matching else 'not_transferred_to_measured_run',
                         'reason': 'measured_validation_adapter_unavailable' if matching else 'target_generator_analysis_binding_not_established',
                         'receipt': receipt})
    if mode == 'validate':
        if protocol.validation_protocol is None or protocol.validation_protocol.unset_criteria:
            raise ValueError('Validate mode requires a frozen validation protocol with complete scientific criteria.')
        if not any(item['measured_run_validation_supported'] for item in evidence):
            raise ValueError('Validate mode unavailable: no supported exact measured-run validation adapter and receipt.')
    return evidence


def _write_tables(directory: Path, tables: Mapping[str, object]) -> list[dict]:
    directory.mkdir()
    entries = []
    for name, rows_value in tables.items():
        if not re.fullmatch('[a-z0-9_]+', name):
            raise ValueError('Invalid exact table name.')
        rows = list(rows_value)
        columns = list(dict.fromkeys(key for row in rows for key in row))
        path = directory / f'{name}.csv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            if columns:
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                                     if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})
        entries.append({'path': f'tables/{path.name}', 'sha256': sha256(path.read_bytes()).hexdigest(),
                        'row_count': len(rows), 'columns': columns})
    return entries


def _methods(protocol: FrozenPublicationRun, result: AnalysisResult, evidence: list, run_id: str, execution: str) -> str:
    choices = ', '.join(f'{region.region.region_id}: {region.final_decision.choice.family} '
                        f'({region.final_decision.choice.component_count} components)' for region in result.region_results)
    primary_execution = (
        'The public `run_analysis_on_records` pipeline fitted the supplied measured spectra '
        'on their original native wavenumber grids under frozen source checks.'
        if execution == 'executed_with_frozen_source_checks' else
        'The package retained an already-computed primary result. Raw record membership, '
        'native arrays and byte hashes were checked against the frozen input manifest. '
        'The original primary fit-time source and environment are not attested by this export; '
        'the recorded source attests binding, measured diagnostics, serialization, report and export only.')
    return f'''# Methods and interpretation limits

Run `{run_id}` used the frozen configuration and resolved selected regions.
Selection basis: {protocol.payload.get('selection_basis', 'declared in the frozen analysis plan')}.
Selected models: {choices}.
Primary fit execution provenance: {execution}. For a provided current result, the original fit-time source/environment attestation is unavailable; source digests then identify binding, diagnostics and export only.

{primary_execution} Original byte hashes and parsed grid/intensity hashes were checked before and after package computation. Exact preprocessing, working signal scale, baseline, model choices, bounds, random seed, solver limits, final fit provenance, components and full ordered covariance are retained. Original raw intensity and analysis-scale fit curves are distinguished. Center denotes the fitted component model maximum, not a chemical assignment. Shared shape parameters are model constraints and do not demonstrate physical shape stability.

Preprocessing order is: (1) sort the original full native grid, (2) remove audited isolated severe spikes, (3) estimate the endpoint slope from robust supports at both ends of that complete raw range and subtract the affine tilt without intensity rescaling, (4) apply the frozen normalization/background-matching choice, (5) estimate the selected regional baseline and fit. Frozen enabled/disabled settings and exact per-record audits determine which stages ran. P0 displays deterministic stress examples with repaired-sample marks and endpoint-support bands before normalization; its A/B axes retain original intensity units and C uses the separately labeled working scale. The preprocessing_audit, preprocessing_native and preprocessing_baseline_context CSV tables cover every observed record and every available retained context. Missing stage audits stay unavailable. Deterministic replay from original raw arrays validates stage evidence; rendering performs no spectral solver refit.

The primary slope is the existing native-weight linear projection of fitted centers on the observed potential design. Repeated potential cells use the recorded collapse map before correlated GLS. The realized map, native precision, mask, ordered centers, raw inputs and target/estimate identities are retained. A projection under curvature is not automatically a local derivative. No undeclared reference potential or fixed truth weight was created. Direct ordered-center trend diagnostics are separately labeled. The measured challenger ledger identifies actual full spectral LOVO refits and retains failures; conditional influence does not imply refitting.

Available primary intervals are local linear conditional 95% intervals propagated from fitted center covariance. They condition on selected preprocessing/baseline/model/region and plug-in covariance. They exclude uncertainty in spike identification and replacement, full-range endpoint estimation, normalization/background matching, and baseline estimation; they do not propagate full preprocessing-estimation uncertainty. They are not experimental population intervals. Native observed summaries retain actual GLS weights, including negative weights, full covariance and between-spot spread. Equal-weight observed and unsupported population summaries remain separate. Folder labels and spectrum counts do not establish independent electrode counts.

Experimental metadata is used only when explicitly supplied. Unknown reference electrode, iR convention, design, electrode membership, sampling, calibration and acquisition time remain unknown. No electrode population inference, electric-field conversion, mechanistic assignment or causal potential attribution follows from characterization. Calibration drift confounded with potential remains unresolved.

Synthetic development and held-out receipts retain exact hashes and original scope. Their criteria and target/configuration binding are not transferred without matching evidence. Measured-run validation supported: {any(item['measured_run_validation_supported'] for item in evidence)}. Missing criteria characterize performance and do not define a scientific pass.

Nonfinite diagnostic scalars become JSON null with original field paths in `nonfinite-fields.json`. Missing intervals are never zero-width intervals. Arrays are portable JSON/CSV, with no pickle loading. Source, solver and environment digests bind this run.
'''


@dataclass(frozen=True)
class PublicationPackage:
    output_dir: Path
    run_id: str
    manifest: dict
    result: AnalysisResult
    context: dict


def run_stark_publication(protocol_path: str | Path, input_manifest_path: str | Path,
                          output_dir: str | Path, *, mode: str = 'characterize',
                          progress_callback: Callable[[str, int, int], None] | None = None,
                          cancel_check: Callable[[], bool] | None = None) -> PublicationPackage:
    if mode not in {'characterize', 'validate'}:
        raise ValueError('Mode must be characterize or validate.')
    output = Path(output_dir).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f'Output already exists; choose a new immutable package path: {output}')
    protocol = load_frozen_publication_run(protocol_path)
    input_path = Path(input_manifest_path).resolve(strict=True)
    records, raw_hashes, metadata, parsed_basis = load_publication_inputs(input_path)
    plan_paths = tuple(protocol.plan.candidates.record_ids)
    if set(os.path.normcase(str(Path(path).resolve())) for path in plan_paths) != set(
            os.path.normcase(path) for path in raw_hashes):
        raise ValueError('Frozen analysis plan and input manifest have different raw record membership.')
    order = {os.path.normcase(str(Path(path).resolve())): index for index, path in enumerate(plan_paths)}
    records.sort(key=lambda record: order[os.path.normcase(record.filepath)])
    # The public plan binds the exact original record spelling and acquisition digest.
    exact_records = []
    for record, declared in zip(records, plan_paths, strict=True):
        if record.filepath != declared:
            declaration = record.metadata['publication_metadata']
            record = load_spectral_record(declared)
            record.metadata['publication_metadata'] = declaration
        exact_records.append(record)
    records = exact_records
    source = analysis_code_snapshot()
    environment = analysis_environment_snapshot()
    solver_settings_id = _digest(protocol.payload['analysis_config'])
    context = {'analysis_selection_id': protocol.selection_id,
               'input_manifest_sha256': sha256(input_path.read_bytes()).hexdigest(),
               'parsed_basis_id': _digest(parsed_basis), 'analysis_code_digest': source['analysis_code_digest'],
               'solver_settings_id': solver_settings_id, 'environment_id': environment['environment_id'],
               'primary_fit_execution': 'executed_with_frozen_source_checks'}
    validation = _validation_evidence(protocol, context, mode)
    _check_cancel(cancel_check)
    from .fitters import LEGACY_FIT_POLICY, STAGED_FIT_POLICY
    from .pipeline import run_analysis_on_records
    result = run_analysis_on_records(records, protocol.config, protocol.plan,
                                     progress_callback=progress_callback, cancel_check=cancel_check,
                                     fit_policy=(LEGACY_FIT_POLICY if protocol.plan.schema_version == 1
                                                 else STAGED_FIT_POLICY))
    if result.plan is None or result.draft is not None:
        raise ValueError('Public analysis returned an unresolved draft; freeze a fresh assessment.')
    return _publish_result(output, protocol, input_path, result, mode, raw_hashes, metadata,
                           parsed_basis, source, environment, context, validation,
                           progress_callback, cancel_check)


def _publish_result(output, protocol, input_path, result, mode, raw_hashes, metadata,
                    parsed_basis, source, environment, context, validation,
                    progress_callback, cancel_check):
    run_id = f'stark-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}-{uuid4().hex[:12]}'
    from .stark_hierarchy import SamplingAssumptions
    assumptions = protocol.payload.get('sampling_assumptions')
    result, bindings, trends, hierarchies = bind_publication_result(
        result, run_id=run_id, raw_hashes=raw_hashes, metadata=metadata,
        sampling_assumptions=None if assumptions is None else SamplingAssumptions(**assumptions))
    from .stark_measured_diagnostics import run_measured_diagnostics
    measured = run_measured_diagnostics(result, protocol.payload['measured_diagnostics'], raw_hashes,
                                        progress_callback=None if progress_callback is None else
                                            lambda message: progress_callback(message, 0, 1),
                                        cancel_check=cancel_check)
    _raw_unchanged(raw_hashes, parsed_basis)
    if analysis_code_snapshot() != source:
        raise ValueError('Numerical source changed during analysis; rerun after source freeze.')
    if sha256(protocol.source_path.read_bytes()).hexdigest() != protocol.source_sha256:
        raise ValueError('Frozen run protocol changed during analysis.')
    publication_context = _context_payload(result, bindings, trends, hierarchies, measured,
                                           validation, parsed_basis, run_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.staging-', dir=output.parent))
    try:
        manifest = _write_package(stage, protocol, input_path, result, run_id, mode, context, source,
                                  environment, parsed_basis, bindings, trends, hierarchies, validation, measured,
                                  cancel_check=cancel_check, progress_callback=progress_callback)
        _check_cancel(cancel_check)
        _raw_unchanged(raw_hashes, parsed_basis)
        _verify_frozen_run(protocol, input_path, source, environment, context)
        if output.exists():
            raise FileExistsError('Output appeared during analysis; immutable package was not overwritten.')
        _publish_new_directory(stage, output, cancel_check=cancel_check)
    except BaseException as error:
        if stage.is_dir():
            try:
                _write_json(stage / 'incomplete-package.json', {'status': 'not_published',
                            'error_type': type(error).__name__, 'reason': str(error), 'run_id': run_id})
            except OSError:
                pass  # Preserve the original failure if the filesystem cannot record it.
        raise
    return PublicationPackage(output, run_id, manifest, result, publication_context)


def _write_package(stage, protocol, input_path, result, run_id, mode, context, source,
                   environment, parsed_basis, bindings, trends, hierarchies, validation, measured,
                   *, cancel_check=None, progress_callback=None, figure_profile=None):
    from .reporting import write_report_manifest
    from .stark_fit_figures import stark_fit_source_tables
    nonfinite = []
    result_payload = _plain(result, nonfinite)
    payloads = {'analysis-result': result_payload, 'slope-bindings': bindings,
                'trend-diagnostics': trends, 'hierarchy-summaries': hierarchies,
                'coverage-evidence': validation, 'measured-diagnostics': measured,
                'parsed-native-basis': parsed_basis, 'analysis-code': source,
                'environment': environment, 'solver-settings': protocol.payload['analysis_config']}
    for name, value in payloads.items():
        _check_cancel(cancel_check)
        _write_json(stage / f'{name}.json', _plain(value, nonfinite, name))
    (stage / 'frozen-run-protocol.json').write_bytes(protocol.source_path.read_bytes())
    (stage / 'input-manifest.json').write_bytes(input_path.read_bytes())
    source_dir = stage / 'source-code'
    for relative, expected_sha in source.get('files', {}).items():
        original = _ROOT / relative
        content = original.read_bytes()
        if sha256(content).hexdigest() != expected_sha:
            raise ValueError('Source file changed before reproducibility copy.')
        destination = source_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    references_dir = stage / 'referenced-evidence'
    references_dir.mkdir()
    for index, (path, reference) in enumerate(protocol.referenced_artifacts):
        (references_dir / f'{index:03d}-{path.name}').write_bytes(path.read_bytes())
    tables = stark_fit_source_tables(result)
    tables.update({'spot_slopes': [item for region in result_payload['region_results'] for item in region['spot_slopes']],
                   'aggregate_slopes': [item for region in result_payload['region_results'] for item in region['aggregate_slopes']],
                   'trend_diagnostics': _plain(trends, nonfinite),
                   'coverage_availability': [{key: value for key, value in item.items() if key != 'receipt'} for item in validation],
                   'hierarchy_summaries': _plain(hierarchies, nonfinite)})
    tables.update({f'measured_{key}': value for key, value in measured.get('tables', {}).items()})
    table_entries = _write_tables(stage / 'tables', _plain(tables, nonfinite, 'tables'))
    (stage / 'Methods.md').write_text(_methods(protocol, result, validation, run_id, context['primary_fit_execution']), encoding='utf-8')
    reproduction = {'argv': [sys.executable, '-X', 'utf8', str(_ROOT / 'scripts/run_stark_publication_validation.py'),
                            '--protocol', str(protocol.source_path), '--input-manifest', str(input_path),
                            '--output-dir', '<NEW_NONEXISTENT_OUTPUT_DIRECTORY>', '--mode', mode],
                    'source_verification': source, 'input_context': context,
                    'warning': 'Choose a new output path. Timing/run identity fields change; compare exact numerical tables and ordered inputs.'}
    _write_json(stage / 'reproduction.json', reproduction)
    figure_context = _context_payload(result, bindings, trends, hierarchies, measured,
                                      validation, parsed_basis, run_id)
    figure_exports = _write_figures(stage, result, figure_context, profile=figure_profile,
                                    cancel_check=cancel_check, progress_callback=progress_callback)
    from .stark_publication_graph import build_package_graph
    report = write_report_manifest(result, stage / 'report', cancel_check=cancel_check,
        assets={'exact_data': [stage / entry['path'] for entry in table_entries],
                'publication_figures': sorted((stage / 'figures').iterdir())},
        provenance_graph=lambda manifest: build_package_graph(manifest, result, protocol,
            run_id=run_id, source=source, environment=environment, parsed_basis=parsed_basis,
            bindings=bindings, tables=table_entries,
            primary_fit_execution=context['primary_fit_execution'], figure_exports=figure_exports))
    _write_json(stage / 'provenance-graph.json', report['provenance']['graph'])
    from .publication_provenance import ProvenanceGraph
    graph = ProvenanceGraph.from_dict(report['provenance']['graph'])
    (stage / 'provenance-graph.mmd').write_text(graph.to_mermaid(), encoding='utf-8')
    _write_json(stage / 'figure-linkage.json', {'graph_id': graph.graph_id, 'panels': [
        {'panel_node_id': node.node_id, 'parent_node_ids': list(node.parent_ids),
         'panel_id': node.payload['panel_id'],
         'panel_content_id': node.payload['renderer_entry']['metadata']['panel_content_id'],
         'source_table_content_id': node.payload['source_rows_sha256']}
        for node in graph.nodes if node.kind == 'figure_panel']})
    _write_json(stage / 'nonfinite-fields.json', {'fields': list(dict.fromkeys(nonfinite)),
                                               'representation': 'null, not zero or omitted row'})
    assets = {path.relative_to(stage).as_posix(): sha256(path.read_bytes()).hexdigest()
              for path in sorted(stage.rglob('*')) if path.is_file()}
    manifest = {'schema_version': RUN_SCHEMA, 'run_id': run_id, 'mode': mode,
        
                'status': 'characterized' if mode == 'characterize' else 'validated',
                'input_context': context, 'protocol_sha256': protocol.source_sha256,
                'raw_preservation': 'original bytes and parsed native arrays verified before and after analysis',
                'record_count': len(result.raw_records), 'independent_electrode_count': None,
                'tables': table_entries, 'assets': assets, 'graph_id': graph.graph_id,
                'figure_stage': 'P0_M1_to_M4_and_available_SI_exported_with_exact_sources',
                'figure_count': len(figure_exports['figures']),
                'figure_manifest': figure_exports['manifest_path'],
                'scientific_validation_supported': any(item['measured_run_validation_supported'] for item in validation)}
    manifest['package_content_id'] = _digest(manifest)
    _write_json(stage / 'package-manifest.json', manifest)
    return manifest


def _write_figures(stage, result, context, *, profile=None, cancel_check=None, progress_callback=None):
    from .stark_fit_figures import (StarkFigureProfile, build_stark_fit_figures,
                                   export_stark_fit_assets)
    from .stark_inference_figures import build_stark_inference_figures
    from .plotting import MATPLOTLIB_LOCK
    profile = profile or StarkFigureProfile()
    style = _plain(profile, [])
    _check_cancel(cancel_check)
    if progress_callback is not None:
        progress_callback('Rendering publication figures from exact saved numerical results', 0, 1)
    assets = ()
    try:
        assets = build_stark_fit_figures(result, profile=profile)
        _check_cancel(cancel_check)
        assets += build_stark_inference_figures(context, profile=profile)
        linked = tuple(replace(asset, metadata={**asset.metadata, 'run_id': context['run_id'],
            'source_table_content_id': asset.table_sha256,
            'panel_content_id': _digest({'panel_id': asset.panel_id, 'region_id': asset.region_id,
                'source_table_content_id': asset.table_sha256, 'style': style,
                'choice': asset.metadata.get('choice')}),
            'graph_linkage': 'actual graph node IDs are resolved after final byte export'}) for asset in assets)
        _check_cancel(cancel_check)
        exported = export_stark_fit_assets(linked, stage / 'figures', profile=profile,
            cancel_check=cancel_check, progress_callback=progress_callback)
        _check_cancel(cancel_check)
        receipt = _json_read(exported)
        entries = [{**entry, 'source_rows': _plain(asset.source_rows, [])}
                   for entry, asset in zip(receipt['figures'], linked, strict=True)]
        return {'schema_version': 1, 'figures': entries, 'style': style,
            'assets': [{**entry, 'path': f"figures/{entry['path']}"} for entry in receipt['assets']],
            'manifest_path': 'figures/manifest.json',
            'manifest_sha256': sha256(exported.read_bytes()).hexdigest()}
    finally:
        with MATPLOTLIB_LOCK:
            for asset in assets:
                asset.figure.clear()


def _context_payload(result, bindings, trends, hierarchies, measured, validation, parsed_basis, run_id):
    nonfinite = []
    payload = _plain({'schema_version': RUN_SCHEMA, 'run_id': run_id,
        'analysis_result': result, 'slope_bindings': bindings, 'trend_diagnostics': trends,
        'hierarchy_summaries': hierarchies, 'measured_diagnostics': measured,
        'coverage_evidence': validation, 'parsed_native_basis': parsed_basis}, nonfinite)
    payload['nonfinite_fields'] = nonfinite
    return payload


def _current_result_inputs(result):
    raw_hashes, metadata, basis = {}, {}, {}
    if not isinstance(result, AnalysisResult) or result.plan is None or result.draft is not None:
        raise ValueError('Publication requires a completed resolved AnalysisResult.')
    canonical_paths = set()
    for record in result.raw_records:
        path = Path(record.filepath).resolve(strict=True)
        if os.path.normcase(str(path)) in canonical_paths:
            raise ValueError('Current result contains duplicate canonical raw sources.')
        canonical_paths.add(os.path.normcase(str(path)))
        current = load_spectral_record(str(path))
        if not (np.array_equal(current.wavenumbers, record.wavenumbers)
                and np.array_equal(current.intensities, record.intensities)):
            raise ValueError(f'Current result native arrays differ from raw source: {path}')
        digest = sha256(path.read_bytes()).hexdigest()
        declaration = parse_experimental_metadata(record.metadata.get('publication_metadata'),
                                                   observed_potential_v=record.voltage)
        raw_hashes[record.filepath] = digest
        metadata[record.filepath] = declaration
        basis[record.filepath] = {'manifest_path': str(path), 'raw_sha256': digest,
            'sample_count': len(record.wavenumbers),
            'native_grid_sha256': sha256(np.asarray(record.wavenumbers, dtype='<f8').tobytes()).hexdigest(),
            'native_intensity_sha256': sha256(np.asarray(record.intensities, dtype='<f8').tobytes()).hexdigest(),
            'array_encoding': 'float64 little endian, original parsed order',
            'observed_potential_v': record.voltage, 'experimental_metadata': declaration.to_dict()}
    return raw_hashes, metadata, basis


def build_stark_publication_context(result: AnalysisResult, *, run_id: str | None = None) -> dict:
    """Preview retained numerical results; byte-bound estimates require verified sources."""
    if not isinstance(result, AnalysisResult) or result.plan is None or result.draft is not None:
        raise ValueError('Publication requires a completed resolved AnalysisResult.')
    measured = {'status': 'not_run',
                'reason': 'full_spectral_sensitivity_is_computed_during_export',
                'scientific_validation_supported': False}
    try:
        raw_hashes, metadata, basis = _current_result_inputs(result)
    except (OSError, ValueError) as error:
        basis = {record.filepath: {
            'raw_sha256': None, 'sample_count': len(record.wavenumbers),
            'native_grid_sha256': sha256(np.asarray(record.wavenumbers, dtype='<f8').tobytes()).hexdigest(),
            'native_intensity_sha256': sha256(np.asarray(record.intensities, dtype='<f8').tobytes()).hexdigest(),
            'array_encoding': 'float64 little endian, retained parsed order',
            'observed_potential_v': record.voltage,
            'source_attestation': 'unavailable', 'source_unavailable_reason': str(error)}
            for record in result.raw_records}
        run_id = run_id or 'preview-unverified-' + _digest(basis)[:24]
        payload = _context_payload(result, [], [], [], measured, [], basis, run_id)
        payload['source_attestation'] = {'status': 'unavailable', 'reason': str(error),
            'scope': 'retained numerical arrays; no newly bound raw-byte estimate identity'}
        return payload
    run_id = run_id or 'preview-' + _digest({'plan': analysis_plan_to_dict(result.plan),
                                            'raw_sha256': raw_hashes})[:24]
    bound, bindings, trends, hierarchies = bind_publication_result(
        result, run_id=run_id, raw_hashes=raw_hashes, metadata=metadata)
    payload = _context_payload(bound, bindings, trends, hierarchies, measured, [], basis, run_id)
    payload['source_attestation'] = {'status': 'current_raw_bytes_verified',
                                   'original_fit_source_attestation': 'unavailable'}
    return payload


@dataclass(frozen=True)
class FrozenPublicationPaths:
    protocol_path: Path
    input_manifest_path: Path


def freeze_publication_run(result: AnalysisResult, config: AnalysisConfig,
                           new_input_dir: str | Path, *, measured_diagnostics: dict | None = None
                           ) -> FrozenPublicationPaths:
    """Freeze an existing result's actual plan/configuration and current raw bytes."""
    from .stark_measured_diagnostics import default_settings, validate_settings
    directory = Path(new_input_dir).resolve(strict=False)
    if directory.exists():
        raise FileExistsError('Frozen input directory must be new.')
    raw_hashes, metadata, _ = _current_result_inputs(result)
    settings = validate_settings(default_settings() if measured_diagnostics is None else measured_diagnostics)
    config_payload = _plain(config, [])
    payload = {'schema_version': 1, 'analysis_config': config_payload,
        'analysis_plan': analysis_plan_to_dict(result.plan), 'measured_diagnostics': settings,
        'selection_basis': 'current completed interactive selection; exploratory analysis',
        'unknown_metadata': 'Only explicitly supplied experimental metadata is used.',
        'validation_receipts': []}
    directory.mkdir(parents=True, exist_ok=False)
    protocol_path, input_path = directory / 'frozen-protocol.json', directory / 'input-sha256.json'
    _write_json(protocol_path, payload)
    _write_json(input_path, {str(Path(path).resolve()): {'sha256': digest,
        'experimental_metadata': metadata[path].to_dict()} for path, digest in raw_hashes.items()})
    load_frozen_publication_run(protocol_path)
    return FrozenPublicationPaths(protocol_path, input_path)


def _verify_frozen_run(protocol, input_path, source, environment, context):
    if analysis_code_snapshot() != source:
        raise ValueError('Numerical source changed during analysis/export; rerun after source freeze.')
    if analysis_environment_snapshot() != environment:
        raise ValueError('Numerical environment changed during analysis/export.')
    if sha256(protocol.source_path.read_bytes()).hexdigest() != protocol.source_sha256:
        raise ValueError('Frozen run protocol changed during analysis/export.')
    if sha256(input_path.read_bytes()).hexdigest() != context['input_manifest_sha256']:
        raise ValueError('Input manifest changed during analysis/export.')
    for path, reference in protocol.referenced_artifacts:
        if sha256(path.read_bytes()).hexdigest() != reference['sha256']:
            raise ValueError('Frozen referenced evidence changed during analysis/export.')


def export_stark_publication_result(result: AnalysisResult, config: AnalysisConfig,
        output_dir: str | Path, *, protocol_path: str | Path | None = None,
        input_manifest_path: str | Path | None = None, mode: str = 'characterize',
        progress_callback=None, cancel_check=None) -> PublicationPackage:
    """Export current primary fits; run declared sensitivity refits in a new package."""
    output = Path(output_dir).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if mode not in {'characterize', 'validate'}:
        raise ValueError('Mode must be characterize or validate.')
    if (protocol_path is None) != (input_manifest_path is None):
        raise ValueError('Supply both frozen protocol and input manifest, or neither.')
    _check_cancel(cancel_check)
    if protocol_path is None:
        frozen = freeze_publication_run(result, config,
            output.parent / f'.{output.name}.inputs-{uuid4().hex[:12]}')
        protocol_path, input_manifest_path = frozen.protocol_path, frozen.input_manifest_path
    protocol = load_frozen_publication_run(protocol_path)
    if _plain(config, []) != protocol.payload['analysis_config']:
        raise ValueError('Current result configuration differs from the frozen configuration.')
    if result.plan is None or analysis_plan_to_dict(result.plan) != protocol.payload['analysis_plan']:
        raise ValueError('Current result plan differs from the frozen resolved plan.')
    input_path = Path(input_manifest_path).resolve(strict=True)
    records, raw_hashes, metadata, parsed_basis = load_publication_inputs(input_path)
    key = lambda path: os.path.normcase(str(Path(path).resolve()))
    actual = {key(record.filepath): record for record in result.raw_records}
    if set(actual) != {key(record.filepath) for record in records}:
        raise ValueError('Current result and frozen raw manifest membership differ.')
    for record in records:
        previous = actual[key(record.filepath)]
        if not (np.array_equal(previous.wavenumbers, record.wavenumbers)
                and np.array_equal(previous.intensities, record.intensities)):
            raise ValueError('Current result raw native arrays differ from frozen inputs.')
    source, environment = analysis_code_snapshot(), analysis_environment_snapshot()
    context = {'analysis_selection_id': protocol.selection_id,
        'input_manifest_sha256': sha256(input_path.read_bytes()).hexdigest(),
        'parsed_basis_id': _digest(parsed_basis), 'analysis_code_digest': source['analysis_code_digest'],
        'solver_settings_id': _digest(protocol.payload['analysis_config']),
        'environment_id': environment['environment_id'],
        'primary_fit_execution': 'provided_current_result_original_producer_source_unavailable'}
    validation = _validation_evidence(protocol, context, mode)
    return _publish_result(output, protocol, input_path, result, mode, raw_hashes, metadata,
        parsed_basis, source, environment, context, validation, progress_callback, cancel_check)


def _check_cancel(cancel_check):
    if cancel_check is not None and cancel_check():
        raise CancelledError('Publication export cancelled.')


def _publish_new_directory(stage: Path, output: Path, *, cancel_check=None) -> None:
    """Commit a new package; retry only brief Windows directory sharing failures."""
    for attempt in range(6):
        _check_cancel(cancel_check)
        if output.exists():
            raise FileExistsError('Immutable output appeared before publication.')
        try:
            stage.rename(output)
            return
        except OSError as error:
            if (os.name != 'nt' or getattr(error, 'winerror', None) not in {5, 32, 33}
                    or attempt == 5 or not stage.is_dir() or output.exists()):
                raise
            time.sleep(0.05 * 2 ** attempt)
