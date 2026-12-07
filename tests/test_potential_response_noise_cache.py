"""Exact identity checks for model-local joint-fit noise-state invariants."""

from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np
import pytest

import sers_core.potential_response as joint
import sers_core.spectral_projection as projection
from test_potential_response_solver import synthetic_joint_group


def _exact(left, right):
    if isinstance(left, np.ndarray):
        assert left.dtype == right.dtype
        assert left.shape == right.shape
        assert left.tobytes() == right.tobytes()
    elif isinstance(left, dict):
        assert list(left) == list(right)
        for key in left:
            _exact(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _exact(a, b)
    elif isinstance(left, float):
        assert left.hex() == right.hex()
    else:
        assert left == right


@pytest.mark.parametrize("rho,sigma", [(0.0, 1.0), (0.65, 2.3), (-0.4, 0.7)])
@pytest.mark.parametrize("descending", [False, True])
def test_cached_whitening_is_byte_identical(rho, sigma, descending):
    indices = np.array([1, 2, 5, 6, 11, 12, 18, 21])
    if descending:
        indices = indices[::-1]
    y = np.sin(np.arange(len(indices))) + 0.4
    matrix = np.column_stack((y, y**2, np.ones_like(y)))
    state = projection._AR1Whitening.from_gaps(
        projection._native_gaps(indices), rho, sigma
    )
    _exact(state.vector(y), projection.whiten_ar1(y, indices, rho=rho, sigma=sigma))
    _exact(
        state.matrix(matrix),
        projection.whiten_matrix(matrix, indices, rho=rho, sigma=sigma),
    )


@pytest.mark.parametrize("penalty", [0.0, 4.0])
@pytest.mark.parametrize("rank_deficient", [False, True])
def test_cached_penalized_projection_is_byte_identical(penalty, rank_deficient):
    x = np.linspace(-1, 1, 61)
    columns = np.column_stack((np.exp(-((x + 0.3) / 0.12)**2),
                               np.exp(-((x - 0.4) / 0.2)**2)))
    background = np.column_stack((np.ones_like(x), x, x if rank_deficient else x**2))
    curvature = np.array([[0.0, 0.0, 2.0]])
    y = columns @ [2.0, 0.0] + background @ [-4.0, 1.2, 0.6] + 0.03 * np.cos(21*x)
    prepared = projection._prepare_background(y, background, curvature, penalty)
    for peak in (columns, columns * 0.9):
        expected = projection.project_sign_free_background_nnls(
            peak, y, background=background, penalty_matrix=curvature, penalty=penalty
        )
        actual = projection.project_sign_free_background_nnls(
            peak, y, background=background, penalty_matrix=curvature,
            penalty=penalty, _prepared=prepared,
        )
        for field in fields(expected):
            _exact(getattr(expected, field.name), getattr(actual, field.name))


@pytest.mark.parametrize("model", ["R", "E3"])
@pytest.mark.parametrize("penalty", [0.0, 4.0])
def test_objective_curves_and_noise_invalidation_are_exact(model, penalty, monkeypatch):
    group, settings = synthetic_joint_group()
    settings = replace(settings, baseline_penalty=penalty)
    _, _, records = joint._normalise_group(group, settings, None)
    problem = joint._ModelProblem(model, records[:2], settings, 0.0, None)
    vector = problem.initial()
    original_projection = joint.project_sign_free_background_nnls

    def uncached(*args, **kwargs):
        kwargs.pop("_prepared")
        return original_projection(*args, **kwargs)

    states = [joint._Noise(0.35, 2.75), joint._Noise(0.36, 2.75),
              joint._Noise(0.36, 2.8), joint._Noise(0.35, 2.75)]
    with patch.object(projection, "pivoted_qr", wraps=projection.pivoted_qr) as qr:
        for noise in states:
            before = qr.call_count
            actual = problem.evaluate(vector, noise, curves=True)
            assert qr.call_count == before + 2
            cached_objects = tuple(problem._noise_cache.values())
            shifted = vector.copy()
            shifted[0] += 0.01
            repeated = problem.evaluate(shifted, noise, curves=True)
            assert qr.call_count == before + 2
            assert all(a is b for a, b in zip(
                cached_objects, problem._noise_cache.values()
            ))
            with monkeypatch.context() as context:
                context.setattr(joint, "project_sign_free_background_nnls", uncached)
                _exact(actual, problem.evaluate(vector, noise, curves=True))
                _exact(repeated, problem.evaluate(shifted, noise, curves=True))
            assert len(problem._noise_cache) == 2
    other_model = joint._ModelProblem(model, records[:2], settings, 0.0, None)
    assert not other_model._noise_cache


@pytest.mark.parametrize("model", ["R", "RS", "E3"])
def test_objective_only_evaluation_skips_lstsq_without_changing_values(model, monkeypatch):
    group, settings = synthetic_joint_group()
    settings = replace(settings, baseline_penalty=4.0)
    _, _, records = joint._normalise_group(group, settings, None)
    problem = joint._ModelProblem(model, records[:2], settings, 0.0, None)
    vector = problem.initial()
    noise = joint._Noise(0.35, 2.75)

    with_curves = problem.evaluate(vector, noise, curves=True)

    def forbidden_lstsq(*_args, **_kwargs):
        raise AssertionError("np.linalg.lstsq must not run when curves=False")

    with monkeypatch.context() as context:
        context.setattr(projection.np.linalg, "lstsq", forbidden_lstsq)
        objective_only = problem.evaluate(vector, noise, curves=False)

    assert objective_only["objective"].hex() == with_curves["objective"].hex()
    assert objective_only["wrss"].hex() == with_curves["wrss"].hex()
    assert objective_only["penalty"].hex() == with_curves["penalty"].hex()
    assert objective_only["records"] == []
