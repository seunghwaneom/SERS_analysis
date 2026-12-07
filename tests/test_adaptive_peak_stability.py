from __future__ import annotations

import json

import numpy as np
import pytest

from sers_core.adaptive_peak_stability import (
    bootstrap_model_stability,
    moving_block_residual_draw,
)


def test_moving_blocks_preserve_local_order_length_and_inputs() -> None:
    residual = np.arange(11, dtype=float)
    original = residual.copy()
    draw = moving_block_residual_draw(residual, 3, np.random.default_rng(2))
    assert draw.shape == residual.shape
    for start in (0, 3, 6, 9):
        assert np.all(np.diff(draw[start:start + 3]) == 1)
    assert np.array_equal(residual, original)
    assert np.array_equal(draw, moving_block_residual_draw(residual, 3, np.random.default_rng(2)))
    assert np.array_equal(moving_block_residual_draw([2.0, 4.0], 8, np.random.default_rng(2)), [-1.0, 1.0])


def test_shared_draws_failure_denominator_and_center_models_stay_separate() -> None:
    received = []

    def fit_sample(rows):
        received.append(tuple(row.copy() for row in rows))
        assert not rows[0].flags.writeable
        index = len(received)
        if index == 3:
            return []
        return [
            {"choice_id": "one", "aicc": 1.0 if index == 1 else 5.0,
             "centers": [[10.0 + index], [20.0 + index]]},
            {"choice_id": "two", "aicc": 4.0,
             "centers": [[30.0 + index, 40.0 + index], [50.0 + index, 60.0 + index]]},
        ]

    predictions = (np.ones(8), np.full(8, 2.0))
    result = bootstrap_model_stability(
        predictions, (np.arange(8), np.arange(8)), (np.ones(8), np.full(8, 2.0)),
        ("one", "two"), fit_sample, requested_samples=3, random_seed=12, block_length=3,
    )
    assert len(received) == 3
    assert result["successful_samples"] == 2
    assert result["failed_samples"] == 1
    assert result["selection_frequency_denominator"] == 3
    one, two = result["models"]
    assert one["selection_frequency"] == two["selection_frequency"] == 1 / 3
    assert one["failed_fit_count"] == two["failed_fit_count"] == 1
    assert len(one["centers_by_record"][0]) == 1
    assert len(two["centers_by_record"][0]) == 2
    assert one["centers_by_record"][0][0]["median_cm1"] == 11.5
    assert two["centers_by_record"][0][0]["median_cm1"] == 31.5
    assert np.array_equal(predictions[0], np.ones(8))
    json.dumps(result, allow_nan=False)


def test_fixed_seed_reproduces_samples_and_ties_are_order_independent() -> None:
    samples = []

    def fit_sample(rows):
        samples.append(rows[0].copy())
        return [{"choice_id": key, "aicc": 1.0, "centers": [[float(rows[0][0])]]}
                for key in ("z", "a")]

    args = ((np.zeros(10),), (np.arange(10),), (np.ones(10),), ("z", "a"), fit_sample)
    first = bootstrap_model_stability(*args, requested_samples=4, random_seed=5, block_length=2)
    second = bootstrap_model_stability(*args, requested_samples=4, random_seed=5, block_length=2)
    assert first == second
    assert all(np.array_equal(a, b) for a, b in zip(samples[:4], samples[4:], strict=True))
    assert first["models"][1]["selection_count"] == 4


def test_not_computed_missing_values_and_single_draw_uncertainty() -> None:
    args = ((np.zeros(5),), (np.arange(5),), (np.ones(5),), ("one",))
    result = bootstrap_model_stability(*args, lambda rows: pytest.fail("must not refit"), requested_samples=0)
    assert result["status"] == "not_computed"
    assert result["models"][0]["selection_frequency"] is None
    assert result["models"][0]["centers_by_record"] == []
    one = bootstrap_model_stability(
        *args, lambda rows: [{"choice_id": "one", "aicc": 2.0, "centers": [[3.0]]}],
        requested_samples=1,
    )
    assert one["models"][0]["centers_by_record"][0][0]["standard_deviation_cm1"] is None
    invalid = bootstrap_model_stability(
        *args, lambda rows: [{"choice_id": "one", "aicc": float("nan"), "centers": [[None]]}],
        requested_samples=1,
    )
    assert invalid["failed_samples"] == 1
    assert invalid["models"][0]["centers_by_record"] == []
    json.dumps(invalid, allow_nan=False)


def test_exact_aicc_tie_prefers_fewer_parameters_before_choice_id() -> None:
    def fit_sample(rows):
        return [
            {"choice_id": "a_complex", "aicc": 1.0, "n_parameters": 10, "centers": [[3.0]]},
            {"choice_id": "z_simple", "aicc": 1.0, "n_parameters": 6, "centers": [[3.0]]},
        ]

    result = bootstrap_model_stability(
        (np.zeros(5),), (np.arange(5),), (np.ones(5),),
        ("a_complex", "z_simple"), fit_sample, requested_samples=2,
    )
    assert result["models"][0]["selection_count"] == 0
    assert result["models"][1]["selection_count"] == 2
    assert result["selection_policy"] == ["aicc", "n_parameters", "choice_id"]


def test_invalid_choice_contracts_and_component_count_changes_are_not_pooled() -> None:
    args = ((np.zeros(5),), (np.arange(5),), (np.ones(5),))
    with pytest.raises(ValueError, match="unique"):
        bootstrap_model_stability(*args, ("one", "one"), lambda rows: [], requested_samples=1)
    with pytest.raises(ValueError, match="unknown or duplicate"):
        bootstrap_model_stability(*args, ("one",), lambda rows: [{"choice_id": "two"}], requested_samples=1)
    calls = 0

    def fit_sample(rows):
        nonlocal calls
        calls += 1
        return [{"choice_id": "one", "aicc": 2.0, "centers": [[3.0] * calls]}]

    result = bootstrap_model_stability(*args, ("one",), fit_sample, requested_samples=2)
    assert result["models"][0]["successful_fit_count"] == 1
    assert result["models"][0]["failed_fit_count"] == 1


def test_cancellation_propagates_and_numerical_failure_is_counted() -> None:
    args = ((np.zeros(5),), (np.arange(5),), (np.ones(5),), ("one",))

    def cancelled(rows):
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        bootstrap_model_stability(*args, cancelled, requested_samples=2)

    def failed(rows):
        raise np.linalg.LinAlgError("singular")

    result = bootstrap_model_stability(*args, failed, requested_samples=2)
    assert result["failed_samples"] == 2
    assert result["models"][0]["failed_fit_count"] == 2


def test_extreme_finite_centers_remain_json_finite_and_short_blocks_are_disclosed() -> None:
    calls = 0

    def fit_sample(rows):
        nonlocal calls
        calls += 1
        return [{"choice_id": "one", "aicc": 2.0, "centers": [[(-1) ** calls * 1.79e308]]}]

    result = bootstrap_model_stability(
        (np.zeros(3),), (np.arange(3),), (np.ones(3),), ("one",), fit_sample,
        requested_samples=2, block_length=8,
    )
    assert result["available_block_start_counts"] == [1]
    assert result["warnings"] == ["block_covers_entire_record"]
    assert result["models"][0]["centers_by_record"][0][0]["standard_deviation_cm1"] is None
    json.dumps(result, allow_nan=False)
