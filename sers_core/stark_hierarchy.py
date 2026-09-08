from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy import __version__ as scipy_version
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.stats import norm

from .publication_metadata import ExperimentalMetadata, validate_independent_electrodes
from .stark_validation_protocol import (FrozenStarkProtocol, TrialOutcome, assert_fresh_final_validation,
                                        summarize_trial_outcomes)


HIERARCHY_PRODUCER = 'slope_reml_parametric_studentized_bootstrap/v1'
_CONDITIONING = 'fixed_supplied_plugin_slope_covariance_and_declared_gaussian_hierarchy'


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sha(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


@dataclass(frozen=True, slots=True)
class HierarchySlopeInput:
    ordered_member_ids: tuple[tuple[str, ...], ...]
    slopes: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...] | None
    metadata: tuple[ExperimentalMetadata, ...]
    raw_sha256s: tuple[tuple[str, ...], ...]
    target_ids: tuple[str | None, ...]
    covariance_source: str | None = None
    covariance_producer_id: str | None = None

    def __post_init__(self) -> None:
        members = tuple(tuple(item) for item in self.ordered_member_ids)
        n = len(members)
        if not n or len(set(members)) != n or any(len(item) != 6 or any(
                not isinstance(value, str) or not value for value in item) for item in members):
            raise ValueError('ordered_member_ids requires unique complete six-field slope identities')
        slopes = tuple(float(value) for value in self.slopes)
        metadata = tuple(self.metadata)
        raw = tuple(tuple(values) for values in self.raw_sha256s)
        targets = tuple(self.target_ids)
        if any(len(values) != n for values in (slopes, metadata, raw, targets)):
            raise ValueError('every input field must preserve ordered slope membership')
        if not all(math.isfinite(value) for value in slopes):
            raise ValueError('slopes must be finite')
        if any(not isinstance(value, ExperimentalMetadata) for value in metadata):
            raise TypeError('metadata requires ExperimentalMetadata values')
        if any(not hashes or len(set(hashes)) != len(hashes) or not all(_sha(value) for value in hashes)
               for hashes in raw):
            raise ValueError('each spot must preserve unique constituent raw SHA-256 values')
        if any(value is not None and not _sha(value) for value in targets):
            raise ValueError('target IDs must be SHA-256 values or unknown')
        if len({value for value in targets if value is not None}) > 1:
            raise ValueError('incompatible target identities cannot be pooled')
        for name in ('covariance_source', 'covariance_producer_id'):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f'{name} must be an explicit identifier or unknown')
        spots = [row.spot_key for row in metadata if row.spot_key is not None]
        if len(spots) != len(set(spots)):
            raise ValueError('hierarchy requires one slope per declared spot')
        known_rows, known_hashes = [], []
        for row, hashes in zip(metadata, raw, strict=True):
            if row.electrode_key is not None:
                known_rows.extend([row] * len(hashes))
                known_hashes.extend(hashes)
        validate_independent_electrodes(known_rows, known_hashes,
                                       claimed_n=len({row.electrode_key for row in known_rows}))
        covariance = self.covariance
        if covariance is not None:
            matrix = np.asarray(covariance, dtype=float)
            if matrix.shape != (n, n) or not np.all(np.isfinite(matrix)) or not np.allclose(
                    matrix, matrix.T, atol=1e-12, rtol=1e-10):
                raise ValueError('covariance must be finite symmetric and match ordered slope membership')
            if np.linalg.eigvalsh(matrix).min() < -1e-12 * max(1.0, np.linalg.norm(matrix, 2)):
                raise ValueError('covariance must be positive semidefinite')
            covariance = tuple(tuple(float(value) for value in row) for row in matrix)
        for name, value in (('ordered_member_ids', members), ('slopes', slopes), ('covariance', covariance),
                            ('metadata', metadata), ('raw_sha256s', raw), ('target_ids', targets)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict:
        return {'schema_version': 1, 'ordered_member_ids': [list(row) for row in self.ordered_member_ids],
                'slopes': list(self.slopes), 'covariance': None if self.covariance is None else
                [list(row) for row in self.covariance], 'metadata': [row.to_dict() for row in self.metadata],
                'raw_sha256s': [list(row) for row in self.raw_sha256s], 'target_ids': list(self.target_ids),
                'covariance_source': self.covariance_source, 'covariance_producer_id': self.covariance_producer_id,
                'covariance_id': self.covariance_id}

    @property
    def covariance_id(self) -> str | None:
        if self.covariance is None:
            return None
        return _digest({'ordered_member_ids': self.ordered_member_ids, 'covariance': self.covariance,
                         'source': self.covariance_source, 'producer_id': self.covariance_producer_id})

    @property
    def input_id(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class SamplingAssumptions:
    target_scope: str = 'electrode_population'
    target_population: str | None = None
    independent_electrodes: bool | None = None
    spot_sampling: str | None = None
    conditionally_independent_spot_effects: bool | None = None

    def __post_init__(self) -> None:
        if self.target_scope not in {'electrode_population', 'within_electrode_spot_population'}:
            raise ValueError('unsupported population target scope')
        for name in ('target_population', 'spot_sampling'):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()
                                      or value.casefold() in {'unknown', 'unset'}):
                raise ValueError(f'{name} must be an explicit declaration or None')
        for name in ('independent_electrodes', 'conditionally_independent_spot_effects'):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be boolean or unknown')


@dataclass(frozen=True, slots=True)
class HierarchyBootstrapConfig:
    seed: int
    n_bootstrap: int
    confidence_level: float = .95
    optimizer_maxiter: int = 200

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if type(self.n_bootstrap) is not int or not 2 <= self.n_bootstrap <= 10000:
            raise ValueError('n_bootstrap must be explicitly bounded between 2 and 10000')
        if not math.isfinite(self.confidence_level) or not 0 < self.confidence_level < 1:
            raise ValueError('confidence_level must lie between zero and one')
        if type(self.optimizer_maxiter) is not int or not 1 <= self.optimizer_maxiter <= 10000:
            raise ValueError('optimizer_maxiter must be bounded between 1 and 10000')

    @property
    def producer_id(self) -> str:
        return HIERARCHY_PRODUCER + ':' + _digest({'settings': {key: value for key, value in asdict(self).items()
                                                               if key != 'seed'},
            'source_sha256': {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ('stark_hierarchy.py', 'stark_validation_protocol.py', 'publication_metadata.py')},
            'numpy_version': np.__version__, 'scipy_version': scipy_version})


def covariance_component_rank(electrode_groups: tuple[object, ...], *, within_electrode: bool = False) -> dict:
    groups = tuple(electrode_groups)
    n = len(groups)
    if not n:
        raise ValueError('electrode groups cannot be empty')
    basis = [np.eye(n)] if within_electrode else [np.asarray([[a == b for b in groups] for a in groups],
                                                           dtype=float), np.eye(n)]
    contrasts = null_space(np.ones((1, n)))
    projected = [contrasts.T @ matrix @ contrasts for matrix in basis]
    vectors = np.column_stack([matrix.ravel() for matrix in projected])
    singular = np.linalg.svd(vectors, compute_uv=False) if vectors.size else np.array([])
    tolerance = max(vectors.shape, default=1) * np.finfo(float).eps * max(1., max(singular, default=0.)) * 16
    rank = int(np.sum(singular > tolerance))
    return {'rank': rank, 'required_rank': len(basis), 'reml_contrast_dimension': max(0, n - 1),
            'identifiable': rank == len(basis), 'singular_values': singular.tolist(),
            'group_sizes': [groups.count(group) for group in dict.fromkeys(groups)],
            'basis_condition_number': None if not len(singular) or singular[-1] <= tolerance else
            float(singular[0] / singular[-1]),
            'weak_estimation_status': 'finite_sample_validation_required' if rank == len(basis)
            else 'structurally_unidentifiable',
            'reason': None if rank == len(basis) else 'covariance_components_structurally_unidentifiable'}


def _observed_summary(slopes: np.ndarray, covariance: np.ndarray | None, kind: str) -> dict:
    n = len(slopes)
    weights = np.full(n, 1 / n)
    variance = None
    reason = 'correlated_covariance_unavailable'
    if covariance is not None:
        if kind == 'equal_observed_spot':
            variance = float(weights @ covariance @ weights)
            reason = None
        else:
            try:
                if np.linalg.cond(covariance) > 1e12:
                    raise np.linalg.LinAlgError('ill-conditioned covariance')
                np.linalg.cholesky(covariance)
                inverse_one = np.linalg.solve(covariance, np.ones(n))
                denominator = float(np.sum(inverse_one))
                if not math.isfinite(denominator) or denominator <= 0:
                    raise np.linalg.LinAlgError('invalid GLS denominator')
                weights = inverse_one / denominator
                variance = float(1 / denominator)
                reason = None
            except np.linalg.LinAlgError:
                pass
    mean = float(weights @ slopes)
    se = None if variance is None else math.sqrt(max(variance, 0.))
    radius = None if se is None else float(norm.ppf(.975)) * se
    actual_kind = 'equal_observed_fallback' if kind == 'native_weight_gls' and variance is None else kind
    return {'aggregate_kind': actual_kind, 'requested_aggregate_kind': kind,
            'aggregate_target': 'observed_spot_slopes', 'mean': mean,
            'weights': weights.tolist(), 'conditional_variance': variance, 'standard_error': se,
            'interval': None if radius is None else [mean - radius, mean + radius],
            'interval_status': 'unavailable' if radius is None else 'conditional_plugin',
            'confidence_level': None if radius is None else .95, 'reason': reason,
            'conditioning': 'supplied_full_slope_covariance', 'between_spot_sd':
            None if n < 2 else float(np.std(slopes, ddof=1)), 'regularization': 'none'}


def _reml(slopes: np.ndarray, covariance: np.ndarray, basis: list[np.ndarray], maxiter: int) -> dict:
    n = len(slopes)
    one = np.ones(n)
    location = float(np.mean(slopes))
    centered_slopes = slopes - location
    scale = max(float(np.var(centered_slopes)), float(np.mean(np.diag(covariance))), np.finfo(float).tiny)

    def evaluate(parameters: np.ndarray, details: bool = False):
        effective = covariance + sum((scale * value * matrix for value, matrix in zip(parameters, basis, strict=True)),
                                     np.zeros_like(covariance))
        try:
            chol = np.linalg.cholesky(effective)
            whitened_one = np.linalg.solve(chol, one)
            whitened_slopes = np.linalg.solve(chol, centered_slopes)
            denominator = float(whitened_one @ whitened_one)
            centered_mean = float(whitened_one @ whitened_slopes / denominator)
            mean = location + centered_mean
            residual = whitened_slopes - centered_mean * whitened_one
            objective = .5 * (2 * np.log(np.diag(chol)).sum() + math.log(denominator)
                              + residual @ residual + (n - 1) * math.log(2 * math.pi))
            if details:
                weights = np.linalg.solve(chol.T, whitened_one) / denominator
                return float(objective), mean, float(1 / denominator), weights, effective
            return float(objective)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return math.inf

    candidates = []
    for start in (np.zeros(len(basis)), np.ones(len(basis)) * .5):
        fit = minimize(evaluate, start, method='L-BFGS-B', bounds=[(0, None)] * len(basis),
                       options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-7})
        if fit.success and math.isfinite(float(fit.fun)):
            candidates.append(fit)
    if not candidates:
        return {'fit_success': False, 'reason': 'reml_optimizer_failed'}
    best = min(candidates, key=lambda value: value.fun)
    objective, mean, variance, weights, effective = evaluate(best.x, True)
    inverse = np.linalg.solve(effective, np.eye(n))
    projection = inverse - np.outer(weights, weights) / variance
    information = np.asarray([[.5 * np.trace(projection @ left @ projection @ right)
                               for right in basis] for left in basis])
    information_condition = float(np.linalg.cond(information))
    return {'fit_success': True, 'mean': mean, 'mean_variance': variance, 'weights': weights.tolist(),
            'variance_values': (best.x * scale).tolist(), 'effective_covariance': effective.tolist(),
            'reml_negative_log_likelihood': objective, 'optimizer_message': str(best.message),
            'variance_expected_information': information.tolist(),
            'variance_information_condition_number': information_condition if math.isfinite(information_condition) else None,
            'weak_estimation_status': 'numerically_weak_variance_information' if not math.isfinite(information_condition)
            or information_condition > 1e12 else 'finite_sample_validation_required',
            'boundary_indices': [index for index, value in enumerate(best.x) if value <= 1e-8]}


def _population(data: HierarchySlopeInput, assumptions: SamplingAssumptions,
                config: HierarchyBootstrapConfig | None) -> dict:
    n = len(data.slopes)
    result = {'target_scope': assumptions.target_scope, 'target_population': assumptions.target_population,
              'assumptions': asdict(assumptions), 'fit_success': False, 'mean': None,
              'interval_status': 'unsupported', 'interval': None, 'diagnostic_interval': None,
              'independent_electrode_count': None, 'declared_electrode_count': None,
              'spot_count': n, 'variance_components': None,
              'structural_identifiability': None, 'conditioning': _CONDITIONING,
              'spectral_pipeline_uncertainty_included': False,
              'producer_id': HIERARCHY_PRODUCER if config is None else config.producer_id,
              'bootstrap': None, 'validation_id': None}
    if any(row.spot_key is None for row in data.metadata):
        return {**result, 'reason': 'experimental_membership_unknown'}
    groups = tuple(row.electrode_key for row in data.metadata)
    result['declared_electrode_count'] = len(set(groups))
    if assumptions.independent_electrodes is True:
        result['independent_electrode_count'] = len(set(groups))
    if None in data.target_ids:
        return {**result, 'reason': 'common_target_identity_unknown'}
    within = assumptions.target_scope == 'within_electrode_spot_population'
    if not assumptions.target_population or not assumptions.spot_sampling or \
            assumptions.conditionally_independent_spot_effects is not True or \
            (not within and assumptions.independent_electrodes is not True):
        return {**result, 'reason': 'population_sampling_assumptions_unknown'}
    if within and len(set(groups)) != 1:
        return {**result, 'reason': 'within_electrode_target_requires_one_declared_electrode'}
    structure = covariance_component_rank(groups, within_electrode=within)
    result['structural_identifiability'] = structure
    if not structure['identifiable']:
        return {**result, 'reason': structure['reason']}
    if data.covariance is None:
        return {**result, 'reason': 'slope_covariance_unavailable'}
    covariance = np.asarray(data.covariance)
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return {**result, 'reason': 'slope_covariance_not_positive_definite'}
    basis = [np.eye(n)] if within else [np.asarray([[a == b for b in groups] for a in groups], dtype=float), np.eye(n)]
    names = ['spot_variance'] if within else ['electrode_variance', 'spot_variance']
    fit = _reml(np.asarray(data.slopes), covariance, basis, 200 if config is None else config.optimizer_maxiter)
    result.update(fit)
    if not fit['fit_success']:
        return result
    result['variance_components'] = dict(zip(names, result.pop('variance_values'), strict=True))
    result['boundary_components'] = [names[index] for index in result.pop('boundary_indices')]
    result['reason'] = 'hierarchy_interval_validation_missing'
    if config is None:
        return result
    rng = np.random.default_rng(config.seed)
    pivots = []
    failures = []
    effective = np.asarray(fit['effective_covariance'])
    chol = np.linalg.cholesky(effective)
    for trial in range(config.n_bootstrap):
        generated = fit['mean'] + chol @ rng.standard_normal(n)
        replicate = _reml(generated, covariance, basis, config.optimizer_maxiter)
        if not replicate['fit_success'] or replicate['mean_variance'] <= 0:
            failures.append({'trial': trial, 'reason': replicate.get('reason', 'invalid_mean_variance')})
        else:
            pivots.append((replicate['mean'] - fit['mean']) / math.sqrt(replicate['mean_variance']))
    result['bootstrap'] = {'n_trials': config.n_bootstrap, 'n_fit_success': len(pivots),
                           'n_failed': len(failures), 'failures': failures, 'seed': config.seed,
                           'confidence_level': config.confidence_level, 'config': asdict(config),
                           'resampling_unit': 'joint_slope_vector', 'full_covariance_preserved': True}
    if failures:
        result['reason'] = 'hierarchy_bootstrap_fit_failures'
    else:
        alpha = 1 - config.confidence_level
        lower, upper = np.quantile(pivots, [alpha / 2, 1 - alpha / 2])
        se = math.sqrt(fit['mean_variance'])
        result['diagnostic_interval'] = [float(fit['mean'] - upper * se), float(fit['mean'] - lower * se)]
    return result


def summarize_hierarchy(data: HierarchySlopeInput, assumptions: SamplingAssumptions | None = None,
                        bootstrap: HierarchyBootstrapConfig | None = None) -> dict:
    if not isinstance(data, HierarchySlopeInput):
        raise TypeError('data requires HierarchySlopeInput')
    assumptions = SamplingAssumptions() if assumptions is None else assumptions
    if not isinstance(assumptions, SamplingAssumptions) or (bootstrap is not None
                                                          and not isinstance(bootstrap, HierarchyBootstrapConfig)):
        raise TypeError('hierarchy requires typed sampling assumptions and bootstrap configuration')
    slopes = np.asarray(data.slopes)
    covariance = None if data.covariance is None else np.asarray(data.covariance)
    population = _population(data, assumptions, bootstrap)
    return {'schema_version': 1, 'input_id': data.input_id,
            'validation_domain_id': _validation_domain(data, assumptions, population['producer_id']), 'ordered_member_ids':
            [list(row) for row in data.ordered_member_ids], 'raw_sha256s': [list(row) for row in data.raw_sha256s],
            'target_ids': list(data.target_ids), 'supplied_slope_covariance': None if covariance is None else covariance.tolist(),
            'covariance_id': data.covariance_id, 'covariance_source': data.covariance_source,
            'covariance_producer_id': data.covariance_producer_id,
            'units': 'cm^-1 V^-1', 'row_unit': 'one_slope_per_spot',
            'native_observed': _observed_summary(slopes, covariance, 'native_weight_gls'),
            'equal_observed': _observed_summary(slopes, covariance, 'equal_observed_spot'),
            'population': population}


def _validation_domain(data: HierarchySlopeInput, assumptions: SamplingAssumptions, producer_id: str) -> str:
    design = {key: value for key, value in data.to_dict().items() if key not in {'slopes', 'raw_sha256s'}}
    return _digest({'design': design, 'assumptions': asdict(assumptions), 'producer_id': producer_id})


def validate_hierarchy_scenarios(data: HierarchySlopeInput, assumptions: SamplingAssumptions,
                                 bootstrap: HierarchyBootstrapConfig, protocol: FrozenStarkProtocol, *,
                                 scope: str = 'development', development_evidence: dict | None = None,
                                 previous_exposed_protocols: tuple[FrozenStarkProtocol, ...] = ()) -> dict:
    if not isinstance(protocol, FrozenStarkProtocol):
        raise TypeError('hierarchy validation requires FrozenStarkProtocol')
    if scope not in {'development', 'hierarchy_final'}:
        raise ValueError('hierarchy producer cannot use spectrum_interval_final')
    split = protocol.split(scope)
    if scope == 'hierarchy_final':
        if split.producer_id != bootstrap.producer_id:
            raise ValueError('hierarchy_final producer must match the frozen bootstrap method')
        if development_evidence is None or development_evidence.get('scope') != 'development' \
                or development_evidence.get('domain_id') != _validation_domain(data, assumptions, bootstrap.producer_id) \
                or development_evidence.get('producer_id') != bootstrap.producer_id \
                or development_evidence.get('protocol_id') != protocol.protocol_id \
                or development_evidence.get('evidence_id') != _digest({key: value for key, value in
                    development_evidence.items() if key != 'evidence_id'}):
            raise ValueError('hierarchy_final requires completed matching development evidence')
        for previous in previous_exposed_protocols:
            assert_fresh_final_validation(previous, protocol, 'hierarchy_final')
    if set(data.target_ids) != {protocol.target.target_id}:
        raise ValueError('hierarchy validation requires the fixed protocol target identity')
    if protocol.scope_mode(scope) == 'validate' and (data.covariance_source is None
                                                   or data.covariance_producer_id is None):
        raise ValueError('validated hierarchy intervals require explicit slope covariance provenance')
    if any(scenario.curvature_cm1_per_v2 != 0 for scenario in protocol.scenarios):
        raise ValueError('joint slope hierarchy validation requires linear truth; curvature needs spectrum target mapping')
    if split.trials_per_scenario * len(protocol.scenarios) * bootstrap.n_bootstrap > 100000:
        raise ValueError('hierarchy validation exceeds the bounded 100000 bootstrap-refit budget')
    preliminary = _population(data, assumptions, None)
    if not preliminary['fit_success']:
        raise ValueError('hierarchy validation requires an identifiable declared design: ' + preliminary['reason'])
    groups = tuple(row.electrode_key for row in data.metadata)
    n = len(groups)
    electrode_basis = np.asarray([[a == b for b in groups] for a in groups], dtype=float)
    within = assumptions.target_scope == 'within_electrode_spot_population'
    if within and any(scenario.electrode_slope_sd > 0 for scenario in protocol.scenarios):
        raise ValueError('within-electrode target conditions on the electrode; its generated electrode variance must be zero')
    design_payload = {key: value for key, value in data.to_dict().items() if key not in {'slopes', 'raw_sha256s'}}
    domain_id = _validation_domain(data, assumptions, bootstrap.producer_id)
    corpus_id = _digest({'generator': 'gaussian_joint_slope_hierarchy/v1', 'domain_id': domain_id,
                         'parent_corpus_id': protocol.corpus_id(scope)})
    validation_id = _digest({'corpus_id': corpus_id, 'producer_id': bootstrap.producer_id,
                             'criteria': asdict(protocol.criteria)})
    seeds = np.random.SeedSequence(split.seed).spawn(len(protocol.scenarios))
    records, summaries = [], []
    for scenario, seed in zip(protocol.scenarios, seeds, strict=True):
        covariance = np.asarray(data.covariance) + scenario.spot_slope_sd ** 2 * np.eye(n)
        if not within:
            covariance = covariance + scenario.electrode_slope_sd ** 2 * electrode_basis
        chol = np.linalg.cholesky(covariance)
        trial_seeds = seed.spawn(split.trials_per_scenario)
        outcomes = []
        recovered = []
        planned = tuple(f'{scenario.scenario_id}/{index}' for index in range(split.trials_per_scenario))
        for trial_id, trial_seed in zip(planned, trial_seeds, strict=True):
            truth_seed, bootstrap_seed = trial_seed.spawn(2)
            rng = np.random.default_rng(truth_seed)
            slopes = scenario.slope_cm1_per_v + chol @ rng.standard_normal(n)
            trial_config = replace(bootstrap, seed=int(bootstrap_seed.generate_state(1, dtype=np.uint64)[0]))
            result = _population(replace(data, slopes=tuple(slopes)), assumptions, trial_config)
            interval = result['diagnostic_interval']
            outcome = TrialOutcome(trial_id, result['fit_success'], result['mean'],
                                   None if interval is None else tuple(interval), scenario.slope_cm1_per_v)
            outcomes.append(outcome)
            if result['variance_components'] is not None:
                recovered.append(result['variance_components'])
            records.append({'scenario_id': scenario.scenario_id, **asdict(outcome),
                            'variance_components': result['variance_components'],
                            'boundary_components': result.get('boundary_components'),
                            'bootstrap': result['bootstrap'], 'reason': result['reason']})
        summary = summarize_trial_outcomes(planned, tuple(outcomes), maximum_mcse=protocol.criteria.maximum_mcse)
        nominal = protocol.criteria.nominal_coverage
        tolerance = protocol.criteria.coverage_tolerance
        precision = protocol.criteria.maximum_mcse
        coverage = summary['conditional_coverage']
        if protocol.scope_mode(scope) != 'validate':
            status, reasons = 'characterization', ['development_scope' if scope == 'development' else 'validation_criteria_unset']
        else:
            reasons = []
            if nominal != bootstrap.confidence_level:
                reasons.append('confidence_level_mismatch')
            if summary['n_interval'] != summary['n_trials']:
                reasons.append('hierarchy_interval_unavailability')
            if coverage['value'] is None or abs(coverage['value'] - nominal) > tolerance:
                reasons.append('hierarchy_coverage_outside_declared_tolerance')
            if any(summary[key]['mcse'] is None or summary[key]['mcse'] > precision for key in
                   ('interval_availability', 'conditional_coverage', 'success_and_coverage')):
                reasons.append('hierarchy_monte_carlo_precision_not_met')
            status = 'passed_declared_scenario' if not reasons else 'failed_declared_scenario'
        summaries.append({'scenario_id': scenario.scenario_id, 'status': status, 'reasons': reasons,
                          'truth_electrode_variance': None if within else scenario.electrode_slope_sd ** 2,
                          'truth_spot_variance': scenario.spot_slope_sd ** 2,
                          'mean_recovered_variance_components': None if not recovered else {
                              name: float(np.mean([item[name] for item in recovered])) for name in recovered[0]},
                          'variance_recovery_denominator': len(recovered), **summary})
    result = {'schema_version': 1, 'scope': scope, 'producer_id': bootstrap.producer_id,
            'source_input_id': data.input_id, 'covariance_id': data.covariance_id,
            'implementation_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'protocol_id': protocol.protocol_id, 'parent_protocol_corpus_id': protocol.corpus_id(scope),
            'corpus_id': corpus_id, 'validation_id': validation_id, 'domain_id': domain_id,
            'target_id': protocol.target.target_id, 'mode': protocol.scope_mode(scope),
            'development_evidence_id': None if development_evidence is None else development_evidence['evidence_id'],
            'validation_claim': 'conditional_interval_coverage_only', 'criteria': asdict(protocol.criteria),
            'unset_criteria': list(protocol.unset_criteria),
            'generation_scope': 'joint_slope_vector_only', 'conditioning': _CONDITIONING,
            'spectral_pipeline_uncertainty_included': False, 'automatic_population_interval_promotion': False,
            'unmodeled_spectral_truth_axes': ['shape', 'baseline', 'noise_family', 'selection', 'estimated_slope_covariance'],
            'design': design_payload, 'assumptions': asdict(assumptions), 'bootstrap': asdict(bootstrap),
            'status': 'passed_declared_scenarios' if all(item['status'] == 'passed_declared_scenario'
                                                      for item in summaries) else 'characterization_or_failed',
            'scenarios': summaries, 'trials': records}
    return {**result, 'evidence_id': _digest(result)}


def attach_hierarchy_validation(summary: dict, validation: dict) -> dict:
    content = {key: value for key, value in validation.items() if key != 'evidence_id'}
    if validation.get('evidence_id') != _digest(content):
        raise ValueError('hierarchy validation evidence hash mismatch')
    population = summary['population']
    if validation.get('schema_version') != 1 or validation.get('scope') != 'hierarchy_final' \
            or validation.get('domain_id') != summary['validation_domain_id'] \
            or validation.get('producer_id') != population['producer_id'] \
            or validation.get('covariance_id') != summary['covariance_id'] \
            or validation.get('assumptions') != population['assumptions'] \
            or validation.get('target_id') not in summary['target_ids'] \
            or validation.get('implementation_sha256') != sha256(Path(__file__).read_bytes()).hexdigest() \
            or validation.get('generation_scope') != 'joint_slope_vector_only' \
            or validation.get('validation_claim') != 'conditional_interval_coverage_only' \
            or validation.get('conditioning') != _CONDITIONING \
            or validation.get('spectral_pipeline_uncertainty_included') is not False \
            or validation.get('automatic_population_interval_promotion') is not False:
        raise ValueError('hierarchy validation does not match the exact producer, target, design or input')
    reason = 'hierarchy_validation_did_not_support_declared_scenarios'
    promoted = False
    if validation.get('status') == 'passed_declared_scenarios' and validation.get('mode') == 'validate':
        if summary['covariance_source'] is None or summary['covariance_producer_id'] is None:
            reason = 'slope_covariance_provenance_unknown'
        elif population['diagnostic_interval'] is None:
            reason = population['reason']
        elif population.get('weak_estimation_status') == 'numerically_weak_variance_information':
            reason = 'numerically_weak_variance_information'
        else:
            promoted, reason = True, None
    updated = {**population, 'validation_id': validation['validation_id'],
               'validation_evidence_id': validation['evidence_id'],
               'validation_scope': 'declared_gaussian_joint_slope_scenarios_conditional_on_plugin_covariance',
               'interval_status': 'available_for_declared_hierarchy_model' if promoted else 'unsupported',
               'interval': population['diagnostic_interval'] if promoted else None, 'reason': reason}
    return {**summary, 'population': updated}
