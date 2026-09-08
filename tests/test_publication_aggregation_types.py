from dataclasses import FrozenInstanceError, replace
import json

import numpy as np
import pytest

from sers_core.publication_aggregation import AggregateProvenance, covariance_identity


def _ids():
    return tuple(("region", "a" * 64, "pseudo_voigt_1", "peak", "component", spot) for spot in ("A", "B"))


def _native():
    matrix = ((1.0, 1.5), (1.5, 4.0))
    solved = np.linalg.solve(matrix, np.ones(2))
    return AggregateProvenance(
        "native_weight_gls", _ids(), tuple(solved / np.sum(solved)),
        effective_covariance=matrix,
        covariance_source="center_covariance_gls_propagation",
    )


def test_negative_gls_weights_preserve_the_actual_mean_and_interval():
    result = _native()
    assert result.actual_weights == pytest.approx((1.25, -0.25))
    assert result.target_id is None
    assert result.aggregate_target == "observed_spot_slopes"
    result.validate_result(0.5, np.sqrt(0.875), (1.0, 3.0), "correlated_gls_spot_slopes")
    with pytest.raises(ValueError, match="aggregate algebra"):
        replace(result, actual_weights=(1.0, 0.0))
    with pytest.raises(ValueError, match="weighted member"):
        result.validate_result(2.0, np.sqrt(0.875), (1.0, 3.0), "correlated_gls_spot_slopes")
    with pytest.raises(ValueError, match="standard error"):
        result.validate_result(0.5, 0.0, (1.0, 3.0), "correlated_gls_spot_slopes")


def test_strict_json_roundtrip_is_immutable_and_hashes_covariance_basis():
    result = _native()
    restored = AggregateProvenance.from_dict(json.loads(json.dumps(result.to_dict(), allow_nan=False)))
    assert restored == result
    assert isinstance(restored.effective_covariance, tuple)
    with pytest.raises(FrozenInstanceError):
        restored.actual_weights = (0.5, 0.5)
    reordered = result.to_dict()
    reordered["ordered_member_ids"].reverse()
    with pytest.raises(ValueError, match="hash"):
        AggregateProvenance.from_dict(reordered)
    changed_source = result.to_dict()
    changed_source["covariance_source"] = "changed_source"
    with pytest.raises(ValueError, match="hash"):
        AggregateProvenance.from_dict(changed_source)
    assert covariance_identity(result.effective_covariance, _ids(), result.covariance_source) != covariance_identity(
        result.effective_covariance, tuple(reversed(_ids())), result.covariance_source
    )


@pytest.mark.parametrize("change", [
    {"unknown_key": 1},
    {"schema": "future/v2"},
    {"provenance_id": "f" * 64},
    {"source_covariance_id": "truncated"},
    {"actual_weights": [float("nan"), 0.5]},
    {"actual_weights": [True, 0.0]},
    {"effective_covariance": [[1.0, 2.0], [0.0, 4.0]]},
])
def test_strict_json_rejects_malformed_or_tampered_contract(change):
    payload = _native().to_dict()
    payload.update(change)
    with pytest.raises(ValueError):
        AggregateProvenance.from_dict(payload)


def test_equal_observed_fallback_does_not_turn_missing_covariance_into_zero_se():
    result = AggregateProvenance(
        "equal_weight_observed", _ids(), (0.5, 0.5), fallback_reason="correlated_covariance_unavailable"
    )
    result.validate_result(2.0, None, (1.0, 3.0), "arithmetic_mean_spot_slopes")
    assert result.covariance_id is None
    with pytest.raises(ValueError, match="Missing covariance"):
        result.validate_result(2.0, 0.0, (1.0, 3.0), "arithmetic_mean_spot_slopes")
    with pytest.raises(ValueError, match="method"):
        result.validate_result(2.0, None, (1.0, 3.0), "random_effects_spot_slopes")


def test_single_interval_variance_has_an_explicit_distinct_source():
    result = AggregateProvenance(
        "single_observed", _ids()[:1], (1.0,), effective_covariance=((4.0,),),
        covariance_source="spot_interval_variance",
    )
    result.validate_result(3.0, 2.0, (3.0,), "single_spot")
    assert result.source_covariance_id is None
    with pytest.raises(ValueError, match="not global covariance"):
        replace(result, source_covariance_id="b" * 64)
    without_interval = replace(result, effective_covariance=None, covariance_source=None,
                               fallback_reason="single_spot_uncertainty_unavailable")
    without_interval.validate_result(3.0, None, (3.0,), "single_spot")


def test_unavailable_carries_no_members_or_point_estimate():
    result = AggregateProvenance("unavailable", (), (), fallback_reason="no_valid_spot_slopes")
    result.validate_result(None, None, (), "none")
    assert AggregateProvenance.from_dict(result.to_dict()) == result
    with pytest.raises(ValueError, match="cannot contain"):
        result.validate_result(0.0, None, (), "none")
    with pytest.raises(ValueError, match="no members"):
        replace(result, ordered_member_ids=_ids(), actual_weights=(0.5, 0.5))


def test_duplicate_members_and_wrong_native_covariance_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        replace(_native(), ordered_member_ids=(_ids()[0], _ids()[0]))
    with pytest.raises(ValueError, match="positive semidefinite"):
        replace(_native(), effective_covariance=((1.0, 2.0), (2.0, 1.0)))
    with pytest.raises(ValueError, match="positive definite"):
        replace(_native(), effective_covariance=((1.0, 1.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="sum to one"):
        replace(_native(), actual_weights=(0.0, 0.0))


def test_optional_estimate_and_source_ids_are_bound_to_provenance():
    result = _native()
    linked = replace(result, source_covariance_id="b" * 64, target_id="c" * 64,
                     ordered_estimate_ids=("d" * 64, "e" * 64))
    assert linked.covariance_id == result.covariance_id
    assert linked.provenance_id != result.provenance_id
    assert AggregateProvenance.from_dict(linked.to_dict()) == linked
    with pytest.raises(ValueError, match="Estimate IDs"):
        replace(linked, ordered_estimate_ids=("d" * 64,))


def test_source_covariance_digest_can_include_more_rows_than_effective_slice():
    result = _native()
    full_ids = (*_ids(), ("region", "b" * 64, "pseudo_voigt_1", "peak", "component", "C"))
    full_matrix = ((1.0, 1.5, 0.0), (1.5, 4.0, 0.0), (0.0, 0.0, 2.0))
    source_id = covariance_identity(full_matrix, full_ids, result.covariance_source)
    linked = replace(result, source_covariance_id=source_id)
    assert linked.source_covariance_id != linked.covariance_id
    linked.validate_result(0.5, np.sqrt(0.875), (1.0, 3.0), "correlated_gls_spot_slopes")
