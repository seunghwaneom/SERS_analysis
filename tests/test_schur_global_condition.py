from __future__ import annotations

import numpy as np
import pytest

from sers_core.fitters import _global_voltage_covariance


def _schur_covariance(
    jacobian: np.ndarray,
    *,
    conditioning: str | None = None,
):
    options = dict(
        local_size=2,
        shared_size=1,
        component_count=1,
        dense_parameter_limit=0,
    )
    if conditioning is None:
        return _global_voltage_covariance(jacobian, (3,), **options)
    return _global_voltage_covariance(
        jacobian, (3,), conditioning=conditioning, **options,
    )


def _counterexample_jacobian() -> np.ndarray:
    return np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, np.sqrt(1e-13)],
    ])


def _well_conditioned_jacobian() -> np.ndarray:
    return np.array([
        [1.0, 0.0, 0.2],
        [0.0, 1.0, 0.1],
        [0.0, 0.0, 1.0],
    ])


def test_column_scaled_schur_rejects_global_ill_conditioning() -> None:
    jacobian = _counterexample_jacobian()
    np.testing.assert_allclose(
        jacobian.T @ jacobian,
        np.array([
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0 + 1e-13],
        ]),
        rtol=0.0,
        atol=1e-15,
    )

    result = _schur_covariance(jacobian, conditioning="column_scaled")

    assert result.method == "schur"
    assert result.centers is None
    assert result.condition > 1e12
    assert all(np.isnan(record).all() for record in result.records)


def test_column_scaled_schur_matches_dense_covariance_when_well_conditioned() -> None:
    jacobian = _well_conditioned_jacobian()

    schur = _schur_covariance(jacobian, conditioning="column_scaled")
    dense = _global_voltage_covariance(
        jacobian,
        (3,),
        local_size=2,
        shared_size=1,
        component_count=1,
        dense_parameter_limit=3,
        conditioning="column_scaled",
    )

    assert schur.method == "schur"
    assert dense.method == "dense"
    assert schur.centers is not None and dense.centers is not None
    assert schur.condition == pytest.approx(dense.condition, rel=1e-9)
    np.testing.assert_allclose(schur.centers, dense.centers, rtol=1e-9)
    np.testing.assert_allclose(schur.records[0], dense.records[0], rtol=1e-9)


def test_raw_schur_matches_default_conditioning_for_both_cases() -> None:
    for jacobian in (_counterexample_jacobian(), _well_conditioned_jacobian()):
        default = _schur_covariance(jacobian)
        raw = _schur_covariance(jacobian, conditioning="raw")

        assert default.method == raw.method == "schur"
        assert default.normal_rank == raw.normal_rank
        assert default.condition == raw.condition
        assert default.centers is not None and raw.centers is not None
        np.testing.assert_allclose(default.centers, raw.centers, rtol=0.0, atol=0.0)
        assert len(default.records) == len(raw.records)
        for default_record, raw_record in zip(default.records, raw.records, strict=True):
            np.testing.assert_allclose(default_record, raw_record, rtol=0.0, atol=0.0)
