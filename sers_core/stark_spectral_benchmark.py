from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np
from scipy.optimize import brentq, least_squares

from .models import _pseudo_voigt_value_and_jacobian

PRODUCER_ID = 'native_spectral_challenger/v1'


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _array_hash(value: np.ndarray) -> str:
    array = np.asarray(value, dtype='<f8')
    return hashlib.sha256(array.tobytes()).hexdigest()


def _readonly(value: object) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class NativeSpectrum:
    record_id: str
    potential_v: float
    x: np.ndarray
    y: np.ndarray
    baseline: np.ndarray | None = None
    noise_std: np.ndarray | float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError('record_id must be nonempty.')
        if not math.isfinite(self.potential_v):
            raise ValueError('potential_v must be finite.')
        x, y = _readonly(self.x), _readonly(self.y)
        if x.ndim != 1 or len(x) < 3 or y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Native x/y require matching finite vectors with at least three points.')
        if np.any(np.diff(x) <= 0):
            raise ValueError('Native x must be strictly increasing; do not silently sort or resample.')
        object.__setattr__(self, 'x', x)
        object.__setattr__(self, 'y', y)
        if self.baseline is not None:
            values = _readonly(self.baseline)
            if values.shape != x.shape or not np.isfinite(values).all():
                raise ValueError('Provided baseline must match the native observations.')
            object.__setattr__(self, 'baseline', values)
        if self.noise_std is not None:
            values = _readonly(np.broadcast_to(self.noise_std, x.shape))
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError('Known noise standard deviations must be finite and positive.')
            object.__setattr__(self, 'noise_std', values)


@dataclass(frozen=True, slots=True)
class SpectralVariant:
    variant_id: str
    component_ids: tuple[str, ...]
    center_seeds_cm1: tuple[float, ...]
    center_bounds_cm1: tuple[tuple[float, float], ...]
    roi_bounds_cm1: tuple[float, float] | None = None
    initial_sigma_cm1: float = 5.0
    sigma_bounds_cm1: tuple[float, float] = (0.1, 100.0)
    family: str = 'pseudo_voigt'
    shape_scope: str = 'matrix_shared'
    baseline_degree: int = 1
    noise_model: str = 'gaussian_iid_estimated'
    loss: str = 'linear'
    fixed_eta: float | None = None
    max_nfev: int = 1500
    fit_tolerance: float = 1e-9
    covariance_condition_limit: float = 1e10

    def __post_init__(self) -> None:
        for name in ('component_ids', 'center_seeds_cm1', 'center_bounds_cm1'):
            value = tuple(getattr(self, name))
            if name == 'center_bounds_cm1':
                value = tuple(tuple(item) for item in value)
            object.__setattr__(self, name, value)
        if not isinstance(self.variant_id, str) or not self.variant_id.strip():
            raise ValueError('variant_id must be nonempty.')
        if not self.component_ids or len(set(self.component_ids)) != len(self.component_ids) or any(not isinstance(v, str) or not v for v in self.component_ids):
            raise ValueError('Frozen component IDs must be nonempty and unique.')
        if not len(self.component_ids) == len(self.center_seeds_cm1) == len(self.center_bounds_cm1):
            raise ValueError('Frozen components, seeds and bounds must have the same count.')
        for seed, bounds in zip(self.center_seeds_cm1, self.center_bounds_cm1, strict=True):
            if len(bounds) != 2 or not all(math.isfinite(v) for v in (*bounds, seed)) or not bounds[0] < seed < bounds[1]:
                raise ValueError('Each center seed must lie strictly inside finite bounds.')
        if any(left[1] > right[0] for left, right in zip(self.center_bounds_cm1, self.center_bounds_cm1[1:])):
            raise ValueError('Ordered component identity requires non-overlapping center bounds.')
        for name in ('sigma_bounds_cm1', 'roi_bounds_cm1'):
            value = getattr(self, name)
            if value is not None:
                value = tuple(value)
                if len(value) != 2 or not all(math.isfinite(v) for v in value) or value[0] >= value[1]:
                    raise ValueError(f'{name} requires increasing finite bounds.')
                object.__setattr__(self, name, value)
        if not 0 < self.sigma_bounds_cm1[0] < self.initial_sigma_cm1 < self.sigma_bounds_cm1[1]:
            raise ValueError('Initial sigma must lie strictly inside positive bounds.')
        if self.family not in ('pseudo_voigt', 'asymmetric_pseudo_voigt'):
            raise ValueError('Unsupported frozen family.')
        if self.shape_scope not in ('matrix_shared', 'voltage_linear', 'record_free'):
            raise ValueError('Unsupported shape scope.')
        if type(self.baseline_degree) is not int or self.baseline_degree not in (-1, 0, 1, 2):
            raise ValueError('Joint nuisance baseline degree must be -1, 0, 1 or 2.')
        if self.noise_model not in ('gaussian_iid_estimated', 'gaussian_known', 'first_difference_mad_plugin'):
            raise ValueError('Unsupported noise model.')
        if self.loss not in ('linear', 'soft_l1'):
            raise ValueError('Unsupported loss.')
        if self.fixed_eta is not None and not 0 <= self.fixed_eta <= 1:
            raise ValueError('Fixed eta must lie in [0,1].')
        if type(self.max_nfev) is not int or self.max_nfev < 1 or not 1e-14 < self.fit_tolerance < 1 or not math.isfinite(self.covariance_condition_limit) or self.covariance_condition_limit <= 1:
            raise ValueError('Invalid numerical solver limits.')

    @property
    def configuration_id(self) -> str:
        return _digest({'producer': PRODUCER_ID, 'configuration': asdict(self)})


@dataclass(frozen=True, slots=True)
class SpectralRecordFit:
    record_id: str
    potential_v: float
    native_indices: np.ndarray
    x: np.ndarray
    y: np.ndarray
    model: np.ndarray
    baseline: np.ndarray
    components: np.ndarray
    residual: np.ndarray
    standardized_residual: np.ndarray


@dataclass(frozen=True, slots=True)
class SpectralFit:
    variant: SpectralVariant
    record_ids: tuple[str, ...]
    potentials_v: tuple[float, ...]
    input_id: str
    observation_id: str
    fit_success: bool
    optimizer_converged: bool
    failure_reasons: tuple[str, ...]
    covariance_unavailable_reasons: tuple[str, ...]
    records: tuple[SpectralRecordFit, ...]
    centers_cm1: np.ndarray
    center_order: tuple[tuple[str, str], ...]
    center_covariance: np.ndarray | None
    parameter_covariance: np.ndarray | None
    parameter_names: tuple[str, ...]
    parameters: np.ndarray
    shapes: tuple[dict, ...]
    residual_sum_squares: float | None
    parameter_count: int
    noise_parameter_count: int
    likelihood_status: str
    likelihood_unavailable_reasons: tuple[str, ...]
    log_likelihood: float | None
    aic: float | None
    bic: float | None
    n_observations: int
    covariance_condition: float | None

    def summary(self) -> dict:
        return {'producer_id': PRODUCER_ID, 'variant_id': self.variant.variant_id,
            'configuration_id': self.variant.configuration_id, 'input_id': self.input_id,
            'observation_id': self.observation_id, 'record_ids': list(self.record_ids),
            'potentials_v': list(self.potentials_v), 'fit_success': self.fit_success,
            'optimizer_converged': self.optimizer_converged, 'failure_reasons': list(self.failure_reasons),
            'covariance_unavailable_reasons': list(self.covariance_unavailable_reasons),
            'center_order': [list(v) for v in self.center_order], 'centers_cm1': self.centers_cm1.tolist(),
            'center_covariance': None if self.center_covariance is None else self.center_covariance.tolist(),
            'shape_scope': self.variant.shape_scope, 'center_definition': 'component_model_maximum',
            'shapes': list(self.shapes), 'residual_sum_squares': self.residual_sum_squares,
            'parameter_count': self.parameter_count, 'noise_parameter_count': self.noise_parameter_count,
            'n_observations': self.n_observations, 'likelihood_status': self.likelihood_status,
            'likelihood_unavailable_reasons': list(self.likelihood_unavailable_reasons),
            'log_likelihood': self.log_likelihood, 'aic': self.aic, 'bic': self.bic,
            'aicc': None, 'aicc_unavailable_reason': 'nonlinear_model_small_sample_correction_not_established',
            'covariance_condition': self.covariance_condition,
            'covariance_interpretation': 'conditional_local_linearization_plugin_noise' if self.variant.noise_model != 'gaussian_known' else 'conditional_local_linearization_known_noise'}


def fit_spectral_variant(spectra: tuple[NativeSpectrum, ...], variant: SpectralVariant) -> SpectralFit:
    spectra = tuple(spectra)
    if not spectra or any(not isinstance(row, NativeSpectrum) for row in spectra):
        raise ValueError('At least one typed native spectrum is required.')
    if not isinstance(variant, SpectralVariant):
        raise TypeError('A frozen SpectralVariant is required.')
    ids = tuple(row.record_id for row in spectra)
    if len(set(ids)) != len(ids):
        raise ValueError('Record IDs must be unique.')
    potentials = tuple(float(row.potential_v) for row in spectra)
    if variant.shape_scope == 'voltage_linear' and len(set(potentials)) < 2:
        raise ValueError('Voltage-dependent shape requires at least two distinct potentials.')
    input_id = _digest([(row.record_id, row.potential_v, _array_hash(row.x), _array_hash(row.y),
        None if row.baseline is None else _array_hash(row.baseline),
        None if row.noise_std is None else _array_hash(row.noise_std)) for row in spectra])
    masks = tuple(np.ones(len(row.x), dtype=bool) if variant.roi_bounds_cm1 is None else
        ((row.x >= variant.roi_bounds_cm1[0]) & (row.x <= variant.roi_bounds_cm1[1])) for row in spectra)
    if any(np.count_nonzero(mask) < 3 for mask in masks):
        raise ValueError('Every record requires at least three native points inside the frozen ROI.')
    xx = tuple(row.x[mask] for row, mask in zip(spectra, masks, strict=True))
    yy = tuple(row.y[mask] for row, mask in zip(spectra, masks, strict=True))
    offsets = tuple(np.zeros(len(x)) if row.baseline is None else row.baseline[mask] for row, mask, x in zip(spectra, masks, xx, strict=True))
    observation_id = _digest([(row.record_id, _array_hash(x), _array_hash(y)) for row, x, y in zip(spectra, xx, yy, strict=True)])
    scale = []
    for row, mask, y in zip(spectra, masks, yy, strict=True):
        if variant.noise_model == 'gaussian_known':
            if row.noise_std is None:
                raise ValueError('gaussian_known requires explicit positive noise_std for every record.')
            scale.append(row.noise_std[mask])
        elif variant.noise_model == 'first_difference_mad_plugin':
            diff = np.diff(y)
            noise = float(np.median(np.abs(diff - np.median(diff))) / (0.6744897501960817 * math.sqrt(2)))
            if noise <= 0 or not math.isfinite(noise):
                raise ValueError('First-difference noise estimate is unavailable.')
            scale.append(np.full(len(y), noise))
        else:
            scale.append(np.ones(len(y)))
    count = len(variant.component_ids)
    block = 5 if variant.family == 'asymmetric_pseudo_voigt' else 4
    start, lower, upper, names = [], [], [], []

    def add(name: str, value: float, lo: float, hi: float) -> int:
        names.append(name)
        start.append(value)
        lower.append(lo)
        upper.append(hi)
        return len(start) - 1

    local = np.empty((len(spectra), count, 2), dtype=int)
    baseline_indices = []
    zz = []
    for r, (x, y, offset) in enumerate(zip(xx, yy, offsets, strict=True)):
        z = (x - (x[0] + x[-1]) / 2) / ((x[-1] - x[0]) / 2)
        zz.append(z)
        corrected = y - offset
        initial_base = float(np.quantile(corrected, 0.1)) if variant.baseline_degree >= 0 else 0.0
        initial_height = max(float(np.max(corrected) - initial_base) / count, np.finfo(float).eps)
        for c, seed in enumerate(variant.center_seeds_cm1):
            local[r, c, 0] = add(f'{ids[r]}.{variant.component_ids[c]}.height', initial_height, 0, np.inf)
            local[r, c, 1] = add(f'{ids[r]}.{variant.component_ids[c]}.center_cm1', seed, *variant.center_bounds_cm1[c])
        baseline_indices.append(tuple(add(f'{ids[r]}.baseline_{degree}', initial_base if degree == 0 else 0, -np.inf, np.inf) for degree in range(variant.baseline_degree + 1)))
    shape_groups = 1 if variant.shape_scope == 'matrix_shared' else (2 if variant.shape_scope == 'voltage_linear' else len(spectra))
    shape_indices = {}
    for group in range(shape_groups):
        for c in range(count):
            shape_indices[group, c, 2] = add(f'shape_{group}.{variant.component_ids[c]}.sigma_cm1', variant.initial_sigma_cm1, *variant.sigma_bounds_cm1)
            if variant.fixed_eta is None:
                shape_indices[group, c, 3] = add(f'shape_{group}.{variant.component_ids[c]}.eta', 0.5, 0, 1)
            if block == 5:
                shape_indices[group, c, 4] = add(f'shape_{group}.{variant.component_ids[c]}.asymmetry', 0, -0.9, 0.9)
    n_parameters = len(start)
    row_maps = []
    constants = []
    umin, umax = min(potentials), max(potentials)
    for r, u in enumerate(potentials):
        mapping = np.zeros((count, block, n_parameters))
        constant = np.zeros((count, block))
        groups = ((0, 1.0),) if variant.shape_scope == 'matrix_shared' else (((0, (umax - u) / (umax - umin)), (1, (u - umin) / (umax - umin))) if variant.shape_scope == 'voltage_linear' else ((r, 1.0),))
        for c in range(count):
            mapping[c, 0, local[r, c, 0]] = 1
            mapping[c, 1, local[r, c, 1]] = 1
            if variant.fixed_eta is not None:
                constant[c, 3] = variant.fixed_eta
            for j in range(2, block):
                if j == 3 and variant.fixed_eta is not None:
                    continue
                for group, weight in groups:
                    mapping[c, j, shape_indices[group, c, j]] = weight
        row_maps.append(mapping)
        constants.append(constant)
    all_y = np.concatenate(yy)
    all_scale = np.concatenate(scale)
    # A common residual scale preserves the least-squares minimizer while making
    # absolute solver tolerances independent of the intensity unit. Covariance
    # and likelihood below still use the physical residuals and Jacobian.
    optimizer_scale = 1.0
    if variant.noise_model == 'gaussian_iid_estimated' and variant.loss == 'linear':
        spread = max(float(np.ptp(y)) for y in yy)
        if spread > 0:
            optimizer_scale = spread

    def evaluate(parameters: np.ndarray, with_jacobian: bool = False):
        models, baselines, components, jacobians = [], [], [], []
        for r, x in enumerate(xx):
            component_parameters = np.einsum('cbp,p->cb', row_maps[r], parameters) + constants[r]
            curves, derivatives = _pseudo_voigt_value_and_jacobian(x[:, None], component_parameters[None, :, :], family=variant.family)
            baseline = offsets[r].copy()
            for degree, index in enumerate(baseline_indices[r]):
                baseline += parameters[index] * zz[r]**degree
            models.append(curves.sum(axis=1) + baseline)
            baselines.append(baseline)
            components.append(curves.T)
            if with_jacobian:
                jacobian = np.einsum('ncb,cbp->np', derivatives, row_maps[r])
                for degree, index in enumerate(baseline_indices[r]):
                    jacobian[:, index] = zz[r]**degree
                jacobians.append(jacobian)
        return (models, baselines, components, np.vstack(jacobians)) if with_jacobian else (models, baselines, components)

    def objective(parameters):
        return (np.concatenate(evaluate(parameters)[0]) - all_y) / all_scale / optimizer_scale

    def jacobian(parameters):
        return evaluate(parameters, True)[3] / all_scale[:, None] / optimizer_scale

    result = least_squares(objective, np.asarray(start), jac=jacobian, bounds=(lower, upper),
        x_scale='jac', loss=variant.loss, f_scale=1.0, max_nfev=variant.max_nfev,
        ftol=variant.fit_tolerance, xtol=variant.fit_tolerance, gtol=variant.fit_tolerance)
    models, baselines, components, raw_jacobian = evaluate(result.x, True)
    residual = all_y - np.concatenate(models)
    sse = float(residual @ residual)
    failures = []
    if not result.success:
        failures.append('optimizer_not_converged')
    lo, hi = np.asarray(lower), np.asarray(upper)
    one_sided_span = np.maximum(np.maximum(np.abs(result.x), np.abs(start)), np.finfo(float).tiny)
    finite_span = np.where(np.isfinite(hi - lo), hi - lo, one_sided_span)
    near_bound = (np.isfinite(lo) & ((result.x - lo) <= 1e-6 * finite_span)) | (np.isfinite(hi) & ((hi - result.x) <= 1e-6 * finite_span))
    if near_bound.any():
        failures.append('parameter_boundary')
    weighted_jacobian = raw_jacobian / all_scale[:, None]
    column_norms = np.linalg.norm(weighted_jacobian, axis=0)
    covariance_reasons = []
    condition = None
    covariance = None
    if len(all_y) <= n_parameters:
        covariance_reasons.append('insufficient_residual_degrees_of_freedom')
    elif np.any(column_norms == 0):
        covariance_reasons.append('rank_deficient_jacobian')
    else:
        _, singular, vh = np.linalg.svd(weighted_jacobian / column_norms, full_matrices=False)
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
        if condition is None or condition > variant.covariance_condition_limit:
            covariance_reasons.append('ill_conditioned_jacobian')
        elif not failures and variant.loss == 'linear':
            noise_variance = sse / (len(all_y) - n_parameters) if variant.noise_model == 'gaussian_iid_estimated' else 1.0
            covariance = ((vh.T / singular**2) @ vh) * noise_variance / column_norms[:, None] / column_norms[None, :]
            covariance = (covariance + covariance.T) / 2
    if variant.loss != 'linear':
        covariance_reasons.append('robust_loss_covariance_not_calibrated')
        covariance = None
    covariance_reasons.extend(failures)
    for reason in ('ill_conditioned_jacobian', 'rank_deficient_jacobian', 'insufficient_residual_degrees_of_freedom'):
        if reason in covariance_reasons:
            failures.append(reason)
    centers = np.asarray([[result.x[local[r, c, 1]] for c in range(count)] for r in range(len(spectra))])
    center_indices = local[:, :, 1].ravel()
    center_covariance = None if covariance is None else covariance[np.ix_(center_indices, center_indices)]
    likelihood_reasons = []
    if failures:
        likelihood_reasons.append('fit_not_eligible')
    if variant.loss != 'linear':
        likelihood_reasons.append('robust_objective_is_not_a_normalized_likelihood')
    if variant.noise_model == 'first_difference_mad_plugin':
        likelihood_reasons.append('data_dependent_noise_is_not_joint_maximum_likelihood')
    if any(row.baseline is not None for row in spectra):
        likelihood_reasons.append('provided_baseline_estimation_not_in_likelihood_parameter_count')
    log_likelihood = None
    noise_parameters = 1 if variant.noise_model == 'gaussian_iid_estimated' else 0
    if not likelihood_reasons:
        if variant.noise_model == 'gaussian_iid_estimated':
            if sse <= 0:
                likelihood_reasons.append('zero_residual_noise_mle_boundary')
            else:
                log_likelihood = -0.5 * len(all_y) * (math.log(2 * math.pi) + math.log(sse / len(all_y)) + 1)
        else:
            log_likelihood = -0.5 * float(np.sum((residual / all_scale)**2 + np.log(2 * math.pi * all_scale**2)))
    total_parameters = n_parameters + noise_parameters
    aic = None if log_likelihood is None else 2 * total_parameters - 2 * log_likelihood
    bic = None if log_likelihood is None else math.log(len(all_y)) * total_parameters - 2 * log_likelihood
    shapes = []
    rows = []
    display_noise = math.sqrt(sse / (len(all_y) - n_parameters)) if variant.noise_model == 'gaussian_iid_estimated' and len(all_y) > n_parameters and sse > 0 else 1.0
    for r, x in enumerate(xx):
        params = np.einsum('cbp,p->cb', row_maps[r], result.x) + constants[r]
        areas = [float(np.trapezoid(curve, x)) for curve in components[r]]
        for c, parameter in enumerate(params):
            height, center, sigma, eta = parameter[:4]
            def half_distance(dx):
                value, _ = _pseudo_voigt_value_and_jacobian(np.asarray([center + dx]), parameter, family=variant.family)
                return float(value[0] - height / 2)
            left = brentq(half_distance, -64 * sigma, 0) if height > 0 else 0
            right = brentq(half_distance, 0, 64 * sigma) if height > 0 else 0
            shapes.append({'record_id': ids[r], 'component_id': variant.component_ids[c], 'potential_v': potentials[r],
                'height': float(height), 'sigma_cm1': float(sigma), 'eta': float(eta),
                'asymmetry_parameter': float(parameter[4]) if block == 5 else 0.0,
                'fwhm_cm1': right - left, 'fwhm_definition': 'full_model_half_maximum_roots',
                'area': areas[c], 'area_definition': 'trapezoid_on_native_observed_ROI',
                'area_bounds_cm1': [float(x[0]), float(x[-1])],
                'component_fraction': areas[c] / sum(areas) if sum(areas) > 0 else None,
                'fraction_denominator': 'sum_of_component_native_ROI_areas'})
        row_residual = yy[r] - models[r]
        standardizer = display_noise if variant.noise_model == 'gaussian_iid_estimated' else scale[r]
        rows.append(SpectralRecordFit(ids[r], potentials[r], np.flatnonzero(masks[r]), _readonly(x), _readonly(yy[r]),
            _readonly(models[r]), _readonly(baselines[r]), _readonly(components[r]), _readonly(row_residual), _readonly(row_residual / standardizer)))
    return SpectralFit(variant, ids, potentials, input_id, observation_id, not failures, bool(result.success),
        tuple(failures), tuple(dict.fromkeys(covariance_reasons)), tuple(rows), _readonly(centers),
        tuple((record_id, component) for record_id in ids for component in variant.component_ids),
        None if center_covariance is None else _readonly(center_covariance), None if covariance is None else _readonly(covariance),
        tuple(names), _readonly(result.x), tuple(shapes), sse, n_parameters, noise_parameters,
        'comparable_normalized_maximum_likelihood' if log_likelihood is not None else 'incomparable',
        tuple(likelihood_reasons), log_likelihood, aic, bic, len(all_y), condition)


def fit_spectral_variants(spectra: tuple[NativeSpectrum, ...], variants: tuple[SpectralVariant, ...]) -> tuple[SpectralFit, ...]:
    if len({variant.variant_id for variant in variants}) != len(variants):
 
        raise ValueError('Variant IDs must be unique.')
    spectra = tuple(spectra)
    results = []
    for variant in variants:
        try:
            result = fit_spectral_variant(spectra, variant)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            reason = f'variant_failed:{type(exc).__name__}:{exc}'
            ids = tuple(row.record_id for row in spectra)
            input_id = _digest([(row.record_id, row.potential_v, _array_hash(row.x), _array_hash(row.y),
        None if row.baseline is None else _array_hash(row.baseline),
        None if row.noise_std is None else _array_hash(row.noise_std)) for row in spectra])
            result = SpectralFit(variant, ids, tuple(float(row.potential_v) for row in spectra), input_id,
                _digest({'failed_input': input_id, 'roi': variant.roi_bounds_cm1}), False, False,
                (reason,), ('fit_unavailable',), (), _readonly(np.empty((0, len(variant.component_ids)))),
                tuple((record_id, component) for record_id in ids for component in variant.component_ids),
                None, None, (), _readonly([]), (), None, 0, 0, 'incomparable', ('fit_unavailable',),
                None, None, None, 0, None)
        results.append(result)
    return tuple(results)


def compare_information_criteria(results: tuple[SpectralFit, ...]) -> tuple[dict, ...]:
    if not results or len({result.observation_id for result in results}) != 1:
        raise ValueError('Information criteria require identical raw observations and native masks.')
    if any(result.likelihood_status != 'comparable_normalized_maximum_likelihood' for result in results):
        raise ValueError('Information criteria require eligible normalized maximum likelihoods.')
    minimum = min(result.aic for result in results)
    return tuple({'variant_id': result.variant.variant_id, 'aic': result.aic, 'delta_aic': result.aic - minimum,
        'bic': result.bic, 'aicc': None, 'selection_scope': 'candidate_local_optimum_not_global_optimum_proof'} for result in results)
