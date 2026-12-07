from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import asdict
import hashlib
import json
import ntpath
import os

import numpy as np

from .stark_spectral_benchmark import (
    NativeSpectrum, SpectralVariant, compare_information_criteria, fit_spectral_variants,
)
from .stark_trend_diagnostics import TrendInput, decompose_projection_change, diagnose_trend
from .types import AnalysisResult


PRODUCER_ID = 'measured_native_spectral_sensitivity/v1'


def default_settings() -> dict:
    return dict(schema='sers-measured-diagnostics-settings/v1', enabled=True,
        initialization_rule='selected_plan_candidates_then_primary_component_median',
        shape_scopes=['matrix_shared', 'voltage_linear', 'record_free'],
        baseline_degrees=[1, 0, 2], roi_fractional_changes=[0.0, -0.05, 0.05],
        loss='linear', noise_model='gaussian_iid_estimated', max_nfev=300,
        fit_tolerance=1e-8, covariance_condition_limit=1e10, full_lovo=True,
        reference_variant='matrix_shared_baseline_1_roi_0')


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_settings(value: dict) -> dict:
    template = default_settings()
    if not isinstance(value, dict) or set(value) != set(template):
        raise ValueError('Explicit measured settings must contain exactly the template fields.')
    settings = json.loads(json.dumps(value, allow_nan=False))
    for key in ('schema', 'initialization_rule', 'reference_variant'):
        if settings[key] != template[key]:
            raise ValueError(f'Unsupported measured setting: {key}.')
    if any(type(settings[key]) is not bool for key in ('enabled', 'full_lovo')):
        raise ValueError('enabled and full_lovo must be booleans.')
    for key, allowed, required in (
        ('shape_scopes', {'matrix_shared', 'voltage_linear', 'record_free'}, 'matrix_shared'),
        ('baseline_degrees', {0, 1, 2}, 1),
    ):
        values = settings[key]
        if not isinstance(values, list) or required not in values or len(set(values)) != len(values) or any(v not in allowed for v in values):
            raise ValueError(f'Invalid explicit {key}.')
    if any(type(v) is not int for v in settings['baseline_degrees']):
        raise ValueError('Baseline degrees must be integers.')
    changes = settings['roi_fractional_changes']
    if (not isinstance(changes, list) or 0 not in changes or len(set(changes)) != len(changes)
            or any(type(v) not in (int, float) or not -0.45 < v < 1 for v in changes)):
        raise ValueError('ROI changes require unique finite fractions including zero.')
    if settings['noise_model'] not in ('gaussian_iid_estimated', 'first_difference_mad_plugin'):
        raise ValueError('Measured diagnostics do not invent known noise standard deviations.')
    SpectralVariant('check', ('component',), (0.5,), ((0.0, 1.0),),
        loss=settings['loss'], noise_model=settings['noise_model'], max_nfev=settings['max_nfev'],
        fit_tolerance=settings['fit_tolerance'], covariance_condition_limit=settings['covariance_condition_limit'])
    return settings


def _path(value: str) -> str:
    return os.path.normcase(os.path.abspath(value))


def _record_key(record_id: str) -> tuple[str, str]:
    if not isinstance(record_id, str) or not record_id:
        raise ValueError('Raw hash record IDs must be nonempty strings.')
    # Only absolute Windows paths have aliases; opaque IDs remain exact.
    if ntpath.isabs(record_id) and ntpath.splitdrive(record_id)[0]:
        return ('windows_path', ntpath.normcase(ntpath.normpath(record_id)))
    return ('opaque_id', record_id)


def _indexed_hashes(values: dict) -> dict:
    if not isinstance(values, dict):
        raise TypeError('Raw SHA256 values require a record-ID mapping.')
    indexed = {}
    for record_id, digest in values.items():
        key = _record_key(record_id)
        if key in indexed:
            raise ValueError(f'Ambiguous duplicate raw hash record aliases: {indexed[key][0]!r}, {record_id!r}.')
        indexed[key] = (record_id, digest)
    return indexed


def _declarations(region, matrix, candidates: dict, settings: dict) -> tuple[tuple[SpectralVariant, ...], dict]:
    paths = {_path(row.canonical_filepath) for row in matrix.rows}
    choice = region.final_decision.choice
    if choice.family not in ('pseudo_voigt', 'asymmetric_pseudo_voigt'):
        raise ValueError('Measured diagnostic challengers support PV/APV primary models only.')
    fits = tuple(fit for fit in region.fits if _path(fit.filepath) in paths
        and fit.model_family == choice.family and len(fit.components) == choice.component_count)
    components = {}
    for fit in fits:
        for component in fit.components:
            components.setdefault(component.component_id, []).append(component)
    if len(components) != choice.component_count:
        raise ValueError('Selected primary component initialization is unavailable or inconsistent.')
    entries = []
    for component_id, values in components.items():
        candidate_ids = {component.candidate_id for component in values}
        if len(candidate_ids) != 1:
            raise ValueError('Selected primary component candidate identity is inconsistent.')
        candidate_id = next(iter(candidate_ids))
        candidate = candidates.get(candidate_id)
        seed = candidate.center_cm1 if candidate is not None else float(np.median([v.center_cm1 for v in values]))
        entries.append((float(seed), component_id, candidate_id,
            'selected_plan_candidate' if candidate is not None else 'primary_component_median'))
    entries.sort()
    lo, hi = region.region.bounds_cm1
    seeds = tuple(item[0] for item in entries)
    edges = (lo, *((a + b) / 2 for a, b in zip(seeds, seeds[1:])), hi)
    bounds = tuple(zip(edges[:-1], edges[1:]))
    sigma_bounds = ((hi-lo) / 1000, (hi-lo) / 2)
    sigmas = [v.sigma_cm1 for values in components.values() for v in values if np.isfinite(v.sigma_cm1) and v.sigma_cm1 > 0]
    if not sigmas:
        raise ValueError('Selected primary positive width initialization is unavailable.')
    sigma = float(np.clip(np.median(sigmas), sigma_bounds[0] * 2, sigma_bounds[1] * .9))
    dimensions = [('matrix_shared', 1, 0.0)]
    dimensions += [(scope, 1, 0.0) for scope in settings['shape_scopes'] if scope != 'matrix_shared']
    dimensions += [('matrix_shared', degree, 0.0) for degree in settings['baseline_degrees'] if degree != 1]
    dimensions += [('matrix_shared', 1, change) for change in settings['roi_fractional_changes'] if change != 0]
    variants = tuple(SpectralVariant(
        f'{scope}_baseline_{degree}_roi_{change:g}', tuple(v[1] for v in entries), seeds, bounds,
        (lo-change*(hi-lo), hi+change*(hi-lo)), sigma, sigma_bounds,
        family=choice.family, shape_scope=scope, baseline_degree=degree,
        noise_model=settings['noise_model'], loss=settings['loss'], max_nfev=settings['max_nfev'],
        fit_tolerance=settings['fit_tolerance'], covariance_condition_limit=settings['covariance_condition_limit'],
    ) for scope, degree, change in dimensions)
    return variants, dict(initialization_rule=settings['initialization_rule'],
        components=[dict(center_seed_cm1=v[0], component_id=v[1], candidate_id=v[2], seed_source=v[3]) for v in entries],
        width_source='median_selected_primary_component_sigma',
        center_bounds_rule='midpoint_partition_of_selected_original_ROI',
        sigma_bounds_rule='selected_ROI_span_times_0.001_and_0.5',
        roi_change_rule='each_boundary_outwards_by_fraction_of_original_ROI_width',
        response_scale='original_raw_intensities', primary_information_criteria='incomparable_not_recomputed_on_same_objective',
        interpretation='development_exploratory_sensitivity_conditional_on_selected_primary_initialization')


def _trend(fit, record_ids: tuple[str, ...], component_id: str) -> TrendInput:
    if not fit.fit_success:
        raise ValueError('Spectral fit failed: ' + ';'.join(fit.failure_reasons))
    indices = [fit.record_ids.index(record_id) for record_id in record_ids]
    component = fit.variant.component_ids.index(component_id)
    axes = [fit.center_order.index((record_id, component_id)) for record_id in record_ids]
    covariance = None if fit.center_covariance is None else fit.center_covariance[np.ix_(axes, axes)]
    return TrendInput(record_ids, tuple(fit.potentials_v[i] for i in indices),
        tuple(float(fit.centers_cm1[i, component]) for i in indices), covariance,
        'component_model_maximum', covariance_source=None if covariance is None else
        f'native_spectral_challenger/v1:{fit.variant.configuration_id}:{fit.input_id}')

def run_measured_diagnostics(result: AnalysisResult, settings: dict,
        raw_sha256_by_record: dict, progress_callback=None, cancel_check=None) -> dict:
    if not isinstance(result, AnalysisResult) or result.plan is None:
        raise TypeError('Measured diagnostics require a resolved AnalysisResult.')
    settings = validate_settings(settings)
    output = dict(schema='sers-measured-diagnostics/v1', producer_id=PRODUCER_ID,
        settings=settings, settings_id=_digest(settings), mode='characterization',
        scientific_validation_supported=False, target_population='observed_measurements',
        potential_effect_attribution='unresolved', matrices=[], failures=[],
        tables={key: [] for key in ('variants', 'centers', 'shapes', 'residuals', 'slopes', 'maps', 'lovo', 'sensitivity')})
    if not settings['enabled']:
        output['status'] = 'disabled_by_explicit_settings'
        return output
    hash_index = _indexed_hashes(raw_sha256_by_record)
    raw = {_path(record.filepath): record for record in result.raw_records}
    if len(raw) != len(result.raw_records):
        raise ValueError('Raw record filepaths must be unique.')
    candidates = {item.candidate_id: item for item in result.plan.candidates.candidates}

    def checkpoint(message):
        if cancel_check is not None and cancel_check():
            raise CancelledError('Measured diagnostics cancelled.')
        if progress_callback is not None:
            progress_callback(message)

    for region in result.region_results:
        if not region.voltage_matrices:
            output['failures'].append(dict(region_id=region.region.region_id, reason='voltage_matrix_unavailable'))
        for matrix in region.voltage_matrices:
            checkpoint(f'Measured sensitivity: {region.region.region_id} / {matrix.matrix_id[:12]}')
            context = dict(region_id=region.region.region_id, matrix_id=matrix.matrix_id)
            rows = tuple(row for row in matrix.rows if row.row_status == 'included_global')
            try:
                variants, declaration = _declarations(region, matrix, candidates, settings)
                spectra = tuple(NativeSpectrum(row.record_id, row.voltage,
                    raw[_path(row.canonical_filepath)].wavenumbers,
                    raw[_path(row.canonical_filepath)].intensities) for row in rows)
                if not spectra:
                    raise ValueError('No eligible observed raw spectra in this matrix.')
                if any(float(raw[_path(row.canonical_filepath)].voltage) != float(row.voltage) for row in rows):
                    raise ValueError('Raw and matrix potentials disagree.')
                record_keys = [_record_key(row.record_id) for row in rows]
                if len(set(record_keys)) != len(record_keys):
                    raise ValueError('Ambiguous duplicate matrix record aliases.')
                for row, key in zip(rows, record_keys):
                    if key[0] == 'windows_path' and key != _record_key(row.canonical_filepath):
                        raise ValueError('Path record ID and raw filepath disagree.')
                sources = {row.record_id: hash_index[key] for row, key in zip(rows, record_keys)}
                hashes = {record_id: source[1] for record_id, source in sources.items()}
                if any(not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in hashes.values()):
                    raise ValueError('Every measured raw record requires its exact lowercase SHA256.')
            except (ValueError, KeyError) as exc:
                output['failures'].append(dict(**context, reason=f'declaration_failed:{type(exc).__name__}:{exc}'))
                continue
            declaration.update(variants=[asdict(v) for v in variants], raw_sha256_by_record=hashes,
                raw_hash_source_keys={record_id: source[0] for record_id, source in sources.items()},
                record_order=[row.record_id for row in rows],
                native_grid_sha256_by_record={s.record_id: hashlib.sha256(np.asarray(s.x, dtype='<f8').tobytes()).hexdigest() for s in spectra},
                excluded_rows=[dict(record_id=row.record_id, status=row.row_status) for row in matrix.rows if row not in rows])
            declaration_id = _digest(declaration)
            receipt = dict(**context, declaration=declaration, declaration_id=declaration_id,
                fits=[], trends=[], refits=[], information_criteria=[], sensitivity=[])
            output['matrices'].append(receipt)
            fitted = {}
            for variant in variants:
                checkpoint(f'Measured challenger: {variant.variant_id}')
                fit = fit_spectral_variants(spectra, (variant,))[0]
                fitted[variant.variant_id] = fit
                receipt['fits'].append(fit.summary())
                variant_context = dict(**context, variant_id=variant.variant_id,
                    configuration_id=variant.configuration_id, input_id=fit.input_id, declaration_id=declaration_id)
                output['tables']['variants'].append(dict(**variant_context, fit_success=fit.fit_success,
                    failure_reasons=';'.join(fit.failure_reasons), shape_scope=variant.shape_scope,
                    baseline_degree=variant.baseline_degree, roi_lower_cm1=variant.roi_bounds_cm1[0],
                    roi_upper_cm1=variant.roi_bounds_cm1[1], likelihood_status=fit.likelihood_status,
                    likelihood_unavailable_reasons=';'.join(fit.likelihood_unavailable_reasons),
                    aic=fit.aic, bic=fit.bic, n_observations=fit.n_observations))
                for shape in fit.shapes:
                    output['tables']['shapes'].append(dict(**variant_context, fit_success=fit.fit_success, **shape))
                for spectral_row in fit.records:
                    output['tables']['residuals'].append(dict(**variant_context, fit_success=fit.fit_success, record_id=spectral_row.record_id,
                        native_point_count=len(spectral_row.x), rmse=float(np.sqrt(np.mean(spectral_row.residual**2))),
                        standardized_rmse=float(np.sqrt(np.mean(spectral_row.standardized_residual**2)))))
                if fit.centers_cm1.shape == (len(rows), len(variant.component_ids)):
                    for i, row in enumerate(rows):
                        for j, component in enumerate(variant.component_ids):
                            output['tables']['centers'].append(dict(**variant_context, record_id=row.record_id,
                                raw_sha256=hashes[row.record_id], spot_id=row.spot_id, potential_v=row.voltage,
                                component_id=component, center_cm1=float(fit.centers_cm1[i, j]), fit_success=fit.fit_success))
            reference = fitted[settings['reference_variant']]
            for fit in fitted.values():
                try:
                    comparison = compare_information_criteria((reference, fit))
                    receipt['information_criteria'].append(dict(variant_id=fit.variant.variant_id,
                        status='comparable', values=list(comparison)))
                except ValueError as exc:
                    receipt['information_criteria'].append(dict(variant_id=fit.variant.variant_id,
                        status='incomparable', reason=str(exc)))
            _diagnose_spots(rows, spectra, fitted, reference, receipt, output, context,
                hashes, settings, checkpoint)
    output['status'] = 'characterized' if output['matrices'] else 'unavailable'
    output['diagnostics_id'] = _digest(output)
    return output


def _diagnose_spots(rows, spectra, fitted, reference, receipt, output, context, hashes, settings, checkpoint):
    refit_cache = {}
    for spot_id in dict.fromkeys(row.spot_id for row in rows):
        spot_ids = tuple(row.record_id for row in rows if row.spot_id == spot_id)
        for component in reference.variant.component_ids:
            reference_series = None
            if reference.fit_success:
                reference_series = _trend(reference, spot_ids, component)
            for variant_id, fit in fitted.items():
                identity = dict(**context, variant_id=variant_id, spot_id=spot_id, component_id=component,
                    configuration_id=fit.variant.configuration_id, input_id=fit.input_id)
                if not fit.fit_success:
                    reason = 'spectral_fit_failed:' + ';'.join(fit.failure_reasons)
                    receipt['trends'].append(dict(**identity, status='unavailable', reason=reason))
                    output['tables']['slopes'].append(dict(**identity, status='unavailable', unavailable_reason=reason))
                    continue
                series = _trend(fit, spot_ids, component)

                def refit(retained_ids):
                    removed = set(spot_ids) - set(retained_ids)
                    retained_matrix = tuple(spectrum for spectrum in spectra if spectrum.record_id not in removed)
                    key = tuple(spectrum.record_id for spectrum in retained_matrix)
                    if key not in refit_cache:
                        checkpoint(f'Full native refit: {spot_id}, remove {len(removed)} records')
                        refitted = fit_spectral_variants(retained_matrix, (reference.variant,))[0]
                        refit_cache[key] = refitted
                        receipt['refits'].append(dict(spot_id=spot_id,
                            removed_record_ids=[record for record in spot_ids if record in removed],
                            retained_spot_record_ids=list(retained_ids), retained_matrix_record_ids=list(key),
                            scope='entire_original_sharing_matrix_except_omitted_spot_potential',
                            raw_sha256_by_record={record: hashes[record] for record in key}, **refitted.summary()))
                    return _trend(refit_cache[key], retained_ids, component)

                full_refit = refit if settings['full_lovo'] and variant_id == settings['reference_variant'] else None
                diagnostics = diagnose_trend(series, refit=full_refit)
                payload = diagnostics.to_dict()
                binding = dict(**identity, declaration_id=receipt['declaration_id'],
                    settings_id=output['settings_id'], raw_sha256_by_record={record: hashes[record] for record in spot_ids},
                    projection=diagnostics.native.to_dict())
                diagnostic_id = _digest(binding)
                receipt['trends'].append(dict(**identity, status='available', measured_diagnostic_id=diagnostic_id,
                    raw_binding=binding, diagnostics=payload))
                projection = diagnostics.native
                output['tables']['slopes'].append(dict(**identity,
                    status='available' if projection.slope_cm1_v is not None else 'unavailable',
                    measured_diagnostic_id=diagnostic_id, projection_id=projection.projection_id,
                    estimator_kind=projection.estimator_kind, slope_cm1_v=projection.slope_cm1_v,
                    standard_error_cm1_v=projection.standard_error_cm1_v, uncertainty_kind=projection.uncertainty_kind,
                    unavailable_reason=projection.unavailable_reason, uncertainty_unavailable_reason=projection.uncertainty_unavailable_reason,
                    residual_q=projection.residual_q, residual_df=projection.residual_df,
                    residual_p_value=projection.residual_p_value, rmse_cm1=projection.rmse_cm1,
                    linear_trend_adequacy=diagnostics.linear_trend_adequacy,
                    potential_effect_attribution=diagnostics.potential_effect_attribution))
                for index, coefficient in enumerate(projection.linear_map):
                    output['tables']['maps'].append(dict(**identity, measured_diagnostic_id=diagnostic_id,
                        projection_id=projection.projection_id, record_id=spot_ids[index], order_index=index,
                        raw_sha256=hashes[spot_ids[index]], potential_v=series.potentials_v[index],
                        center_cm1=series.centers_cm1[index], linear_coefficient=coefficient,
                        residual_cm1=projection.residuals_cm1[index]))
                for item in (*diagnostics.conditional_lovo, *diagnostics.full_pipeline_lovo):
                    output['tables']['lovo'].append(dict(**identity, scope=item.scope,
                        removed_potential_v=item.removed_potential_v,
                        removed_record_ids=list(item.removed_record_ids), retained_record_ids=list(item.retained_record_ids),
                        slope_cm1_v=None if item.projection is None else item.projection.slope_cm1_v,
                        projection_id=None if item.projection is None else item.projection.projection_id,
                        delta_slope_cm1_v=item.delta_slope_cm1_v, unavailable_reason=item.unavailable_reason))
                if variant_id == settings['reference_variant']:
                    continue
                try:
                    if reference_series is None:
                        raise ValueError('Reference spectral fit unavailable.')
                    sensitivity = decompose_projection_change(reference_series, series,
                        reference_variant_id=settings['reference_variant'], comparison_variant_id=variant_id).to_dict()
                    receipt['sensitivity'].append(dict(**identity, status='available', **sensitivity))
                    output['tables']['sensitivity'].append(dict(**identity, status='available', **sensitivity))
                except ValueError as exc:
                    unavailable = dict(**identity, status='unavailable', reason=str(exc))
                    receipt['sensitivity'].append(unavailable)
                    output['tables']['sensitivity'].append(unavailable)
