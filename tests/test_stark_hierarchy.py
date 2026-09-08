from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from sers_core.publication_metadata import ExperimentalMetadata
from sers_core.stark_hierarchy import (
    HierarchyBootstrapConfig,
    HierarchySlopeInput,
    SamplingAssumptions,
    covariance_component_rank,
    attach_hierarchy_validation,
    summarize_hierarchy,
    validate_hierarchy_scenarios,
)


def _input(groups=(0, 0, 1, 1, 2, 2), slopes=None, covariance=None, known=True):
    n = len(groups)
    return HierarchySlopeInput(
        ordered_member_ids=tuple(('r', 'm', 'choice', 'candidate', 'component', f's{i}') for i in range(n)),
        slopes=tuple(np.linspace(2, 6, n) if slopes is None else slopes),
        covariance=np.eye(n) * .04 if covariance is None else covariance,
        metadata=tuple(ExperimentalMetadata(experiment_id='synthetic', electrode_id=f'e{g}', spot_id=f's{i}')
                       if known else ExperimentalMetadata() for i, g in enumerate(groups)),
        raw_sha256s=tuple((sha256(f'raw-{i}'.encode()).hexdigest(),) for i in range(n)),
        target_ids=('a' * 64,) * n,
    )


def _assumptions(scope='electrode_population'):
    return SamplingAssumptions(scope, 'explicit synthetic population', True,
                               'independent random synthetic spots', True)


def test_observed_summaries_keep_negative_weights_and_full_covariance():
    data = _input((0, 1), [2, 6], [[1, 2], [2, 9]], known=False)
    result = summarize_hierarchy(data)
    assert result['native_observed']['weights'] == pytest.approx([7 / 6, -1 / 6])
    assert result['native_observed']['mean'] == pytest.approx(4 / 3)
    assert result['equal_observed']['mean'] == 4
    assert result['equal_observed']['conditional_variance'] == 3.5
    assert result['population']['reason'] == 'experimental_membership_unknown'
    assert result['population']['independent_electrode_count'] is None


def test_missing_covariance_never_gives_fallback_interval():
    data = replace(_input(known=False), covariance=None)
    result = summarize_hierarchy(data)
    for name in ('native_observed', 'equal_observed'):
        assert result[name]['interval'] is None
        assert result[name]['standard_error'] is None
        assert result[name]['mean'] == 4


def test_structural_rank_detects_single_electrode_and_one_spot_per_electrode():
    assert covariance_component_rank((0, 0, 0))['rank'] == 1
    assert covariance_component_rank((0, 1, 2))['rank'] == 1
    assert covariance_component_rank((0, 0, 1, 1))['rank'] == 2
    for groups in ((0, 0, 0), (0, 1, 2)):
        result = summarize_hierarchy(_input(groups), _assumptions())
        assert result['population']['reason'] == 'covariance_components_structurally_unidentifiable'
        assert result['native_observed']['interval'] is not None


def test_reml_population_point_is_distinct_and_unvalidated_interval_hidden():
    result = summarize_hierarchy(_input(), _assumptions(), HierarchyBootstrapConfig(11, 12))
    population = result['population']
    assert population['fit_success']
    assert population['interval_status'] == 'unsupported'
    assert population['interval'] is None
    assert population['diagnostic_interval'] is not None
    assert population['bootstrap']['n_trials'] == 12
    assert population['conditioning'] == 'fixed_supplied_plugin_slope_covariance_and_declared_gaussian_hierarchy'
    assert set(population['variance_components']) == {'electrode_variance', 'spot_variance'}
    covariance = np.asarray(population['effective_covariance'])
    variances = population['variance_components']
    ze = np.equal.outer([0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2])
    assert covariance == pytest.approx(.04 * np.eye(6) + variances['electrode_variance'] * ze
                                       + variances['spot_variance'] * np.eye(6))


def test_one_electrode_spot_population_requires_explicit_target_and_assumptions():
    result = summarize_hierarchy(_input((0, 0, 0)), _assumptions('within_electrode_spot_population'))
    assert result['population']['fit_success']
    assert set(result['population']['variance_components']) == {'spot_variance'}
    assert result['population']['independent_electrode_count'] == 1
    assert result['population']['interval'] is None


def test_boundary_fit_is_not_structural_failure():
    result = summarize_hierarchy(_input(slopes=[4] * 6), _assumptions())
    population = result['population']
    assert population['fit_success']
    assert population['structural_identifiability']['rank'] == 2
    assert population['boundary_components'] == ['electrode_variance', 'spot_variance']


def test_duplicate_spot_and_cross_electrode_raw_overlap_rejected():
    data = _input()
    duplicate = replace(data.metadata[1], spot_id=data.metadata[0].spot_id)
    with pytest.raises(ValueError, match='one slope per declared spot'):
        replace(data, metadata=(data.metadata[0], duplicate, *data.metadata[2:]))
    raw = list(data.raw_sha256s)
    raw[2] = (*raw[2], raw[0][0])
    with pytest.raises(ValueError, match='same raw bytes'):
        replace(data, raw_sha256s=tuple(raw))


def test_targets_and_member_order_are_part_of_input_identity():
    data = _input()
    with pytest.raises(ValueError, match='target'):
        replace(data, target_ids=('b' * 64, *data.target_ids[1:]))
    reverse = replace(data, ordered_member_ids=tuple(reversed(data.ordered_member_ids)),
                      slopes=tuple(reversed(data.slopes)), metadata=tuple(reversed(data.metadata)),
                      raw_sha256s=tuple(reversed(data.raw_sha256s)))
    assert data.input_id != reverse.input_id


def test_bootstrap_is_seeded_and_does_not_modify_input_arrays():
    data = _input()
    before = data.to_dict()
    config = HierarchyBootstrapConfig(27, 8)
    left = summarize_hierarchy(data, _assumptions(), config)
    right = summarize_hierarchy(data, _assumptions(), config)
    assert left == right
    assert data.to_dict() == before


def test_sampling_unknown_keeps_observed_results():
    result = summarize_hierarchy(_input(), SamplingAssumptions())
    assert result['population']['reason'] == 'population_sampling_assumptions_unknown'
    assert result['equal_observed']['interval'] is not None


def test_native_fallback_is_labeled_arithmetic_and_covariance_basis_is_hashed():
    data = _input()
    result = summarize_hierarchy(replace(data, covariance=None))
    assert result['native_observed']['aggregate_kind'] == 'equal_observed_fallback'
    assert result['native_observed']['requested_aggregate_kind'] == 'native_weight_gls'
    assert replace(data, ordered_member_ids=tuple(reversed(data.ordered_member_ids))).covariance_id != data.covariance_id
    assert replace(data, covariance_source='different source').covariance_id != data.covariance_id


def test_reml_variance_estimates_are_invariant_to_large_mean_offset():
    data = _input()
    before = summarize_hierarchy(data, _assumptions())['population']
    after = summarize_hierarchy(replace(data, slopes=tuple(value + 1e8 for value in data.slopes)),
                                _assumptions())['population']
    assert after['fit_success']
    assert after['variance_components'] == pytest.approx(before['variance_components'], rel=2e-5, abs=1e-6)
    assert after['mean'] - 1e8 == pytest.approx(before['mean'], abs=1e-7)


def _validation_protocol(config, count=2):
    from tests.test_stark_validation_protocol import _protocol
    protocol = _protocol()
    scenarios = (*protocol.scenarios[:2], replace(protocol.scenarios[2], curvature_cm1_per_v2=0.))
    splits = (*protocol.splits[:2], replace(protocol.splits[2], producer_id=config.producer_id,
                                          trials_per_scenario=count))
    return replace(protocol, scenarios=scenarios, splits=splits)


def test_hierarchy_final_characterization_keeps_full_failure_denominators_and_no_promotion():
    config = HierarchyBootstrapConfig(49, 4)
    protocol = _validation_protocol(config)
    data = replace(_input(), target_ids=(protocol.target.target_id,) * 6)
    development = validate_hierarchy_scenarios(data, _assumptions(), config, protocol)
    result = validate_hierarchy_scenarios(data, _assumptions(), config, protocol,
                                         scope='hierarchy_final', development_evidence=development)
    assert result['scope'] == 'hierarchy_final'
    assert result['generation_scope'] == 'joint_slope_vector_only'
    assert not result['spectral_pipeline_uncertainty_included']
    assert result['validation_id'] != protocol.validation_id('spectrum_interval_final')
    assert all(item['n_trials'] == 2 for item in result['scenarios'])
    assert all(item['status'] == 'characterization' for item in result['scenarios'])
    summary = summarize_hierarchy(data, _assumptions(), config)
    attached = attach_hierarchy_validation(summary, result)
    assert attached['population']['interval'] is None
    assert attached['population']['interval_status'] == 'unsupported'
    with pytest.raises(ValueError, match='hash'):
        attach_hierarchy_validation(summary, {**result, 'status': 'passed_declared_scenarios'})
    changed_observations = summarize_hierarchy(replace(data, slopes=(0.,) * 6), _assumptions(), config)
    assert attach_hierarchy_validation(changed_observations, result)['population']['interval'] is None
    with pytest.raises(ValueError, match='match'):
        attach_hierarchy_validation(summarize_hierarchy(replace(data, covariance_source='changed'), _assumptions(), config), result)


def test_spectrum_producer_and_curved_truth_cannot_be_reused_for_hierarchy():
    config = HierarchyBootstrapConfig(49, 4)
    protocol = _validation_protocol(config)
    data = replace(_input(), target_ids=(protocol.target.target_id,) * 6)
    with pytest.raises(ValueError, match='producer'):
        validate_hierarchy_scenarios(data, _assumptions(), replace(config, n_bootstrap=6), protocol, scope='hierarchy_final')
    with pytest.raises(ValueError, match='development'):
        validate_hierarchy_scenarios(data, _assumptions(), config, protocol, scope='hierarchy_final')
    curved = replace(protocol.scenarios[-1], curvature_cm1_per_v2=1.)
    with pytest.raises(ValueError, match='curvature'):
        validate_hierarchy_scenarios(data, _assumptions(), config,
                                     replace(protocol, scenarios=(*protocol.scenarios[:-1], curved)))
