"""Model-algebra tests independent of an optimizer's preferred solution."""

from dataclasses import replace

import numpy as np
import pytest

from sers_core.potential_response_types import BandRole, PotentialResponseSettings


def _settings(**kwargs):
    bands = (
        BandRole("CC_low", "a", (1920, 1978), "unit-test"),
        BandRole("CC_mid", "b", (1970, 2022), "unit-test"),
        BandRole("CC_high", "c", (2010, 2080), "unit-test"),
        BandRole("CN", "cn", (2210, 2260), "unit-test", width_mode="loglinear"),
        BandRole("band_2176", "x", (2140, 2200), "unit-test", width_mode="loglinear"),
    )
    return PotentialResponseSettings(bands=bands, **kwargs)


def _group():
    x = np.linspace(1700, 2400, 141)
    return {
        "group_id": "algebra",
        "identity": {"metal": "Au", "source_spot_id": "source/A"},
        "records": [
            {
                "record_id": str(i),
                "voltage": u,
                "x": x,
                "y": 10 + np.sin(x / 100),
                "native_indices": np.arange(len(x)),
                "metadata": {},
                "timestamp": None,
            }
            for i, u in enumerate([-0.3, 0, 0, 0.4])
        ],
    }


def _problem(model, settings=None):
    from sers_core.potential_response import _ModelProblem, _normalise_group

    settings = settings or _settings()
    _, _, records = _normalise_group(_group(), settings, None)
    return _ModelProblem(model, records, settings, 0.05, None)


@pytest.mark.parametrize("model", ["R", "S", "RS", "R_W", "RS_W", "E3"])
def test_cn_and_2176_center_and_width_response_are_independent_of_cc_model(model):
    problem = _problem(model)
    vector = problem.initial()
    for index, slope in [(3, 4.0), (4, -7.0)]:
        _, slope_index, _ = problem.center_indexes[index]
        assert slope_index is not None
        vector[slope_index] = slope
        _, width_slope = problem.width_indexes[index]
        assert width_slope is not None
        vector[width_slope] = 0.2
    centers, widths, _ = problem.centers_widths(vector)
    assert (centers[-1, 3] - centers[0, 3]) / 0.7 == pytest.approx(4)
    assert (centers[-1, 4] - centers[0, 4]) / 0.7 == pytest.approx(-7)
    assert np.log(widths[-1, 3] / widths[0, 3]) / 0.7 == pytest.approx(0.2)
    if model in {"R", "R_W"}:
        assert np.allclose(centers[:, :3], centers[0, :3])


@pytest.mark.parametrize("model", ["S", "RS", "RS_W"])
def test_cc_internal_pair_has_exactly_one_shared_slope_and_separate_high(model):
    problem = _problem(model)
    low = problem.center_indexes[0][1]
    mid = problem.center_indexes[1][1]
    high = problem.center_indexes[2][1]
    assert low == mid and low != high
    vector = problem.initial()
    vector[low], vector[high] = 6, -3
    centers, _, _ = problem.centers_widths(vector)
    assert np.allclose(np.diff(centers[:, 1] - centers[:, 0]), 0)
    assert (centers[-1, 2] - centers[0, 2]) / 0.7 == pytest.approx(-3)
    assert problem.parameter_map(vector)["cc"]["mB_slope_cm1_per_v"] == -3


@pytest.mark.parametrize("model", ["R_W", "RS_W"])
def test_width_response_has_exactly_three_cc_coefficients_not_redundant_global_h(model):
    problem = _problem(model)
    indices = [problem.width_indexes[i][1] for i in range(3)]
    assert None not in indices and len(set(indices)) == 3
    assert not any(name == "h_width_log_slope_per_v" for name in problem.names)
    vector = problem.initial()
    for index, value in zip(indices, [-0.2, 0.0, 0.3]):
        vector[index] = value
    _, widths, _ = problem.centers_widths(vector)
    assert np.log(widths[-1, :3] / widths[0, :3]) / 0.7 == pytest.approx([-0.2, 0, 0.3])


@pytest.mark.parametrize("nested", ["R", "S", "RS", "R_W"])
def test_models_are_exact_special_values_of_rs_w(nested):
    small, full = _problem(nested), _problem("RS_W")
    a, b = small.initial(), full.initial()
    common = {name: value for name, value in zip(small.names, a)}
    if small.beta_index is not None:
        a[small.beta_index] = 0.9
        common[small.names[small.beta_index]] = 0.9
    for i, name in enumerate(full.names):
        if name in common:
            b[i] = common[name]
        elif "slope" in name or name == "beta_per_v":
            b[i] = 0
    for left, right in zip(small.centers_widths(a), full.centers_widths(b)):
        assert np.array_equal(left, right)
    for i in range(4):
        assert np.array_equal(small._cc_weights(a, i), full._cc_weights(b, i))
    weights = np.vstack([full._cc_weights(b, i) for i in range(4)])
    assert np.allclose(weights.sum(axis=1), 1)
    assert np.allclose(
        weights[:, 1] / (weights[:, 0] + weights[:, 1]),
        weights[0, 1] / (weights[0, 0] + weights[0, 1]),
    )


def test_free_centers_and_quadratic_curvature_are_distinct_from_pair_fraction():
    settings = _settings()
    bands = (
        *settings.bands[:3],
        replace(settings.bands[3], center_mode="free"),
        replace(settings.bands[4], center_mode="quadratic"),
    )
    settings = replace(settings, bands=bands)
    problem = _problem("R", settings)
    vector = problem.initial()
    names = problem.names
    assert any("curvature_q2" in name for name in names)
    assert "q0" in names
    assert not any("curvature_q2" in name and "cn" in name for name in names)
    centers, _, _ = problem.centers_widths(vector)
    assert centers[1, 3] == centers[2, 3]  # same potential, normal independent repeat


def test_free_center_trajectory_queries_do_not_mutate_the_numerical_problem():
    from sers_core.potential_response import evaluate_parameter_trajectory

    settings = _settings()
    settings = replace(
        settings,
        bands=(
            *settings.bands[:3],
            replace(settings.bands[3], center_mode="free"),
            settings.bands[4],
        ),
    )
    problem = _problem("E3", settings)
    vector = problem.initial()
    original_indexes = {
        role_index: indexes.copy()
        for role_index, indexes in problem.center_free_indexes.items()
    }
    vector[np.unique(original_indexes[3])] = [2220.0, 2230.0, 2240.0]

    cases = (
        ([0.4, 0.0], [2240.0, 2230.0]),
        ([0.0, -0.3, 0.4], [2230.0, 2220.0, 2240.0]),
        ([0.0, 0.0], [2230.0, 2230.0]),
    )
    for voltages, expected in cases:
        trajectory = evaluate_parameter_trajectory(problem, vector, voltages)
        assert np.array_equal(
            np.asarray(trajectory["centers_cm1"])[:, 3],
            expected,
        )

    for role_index, indexes in original_indexes.items():
        assert np.array_equal(problem.center_free_indexes[role_index], indexes)
    centers, _, _ = problem.centers_widths(vector)
    assert np.array_equal(centers[:, 3], [2220.0, 2230.0, 2230.0, 2240.0])


@pytest.mark.parametrize(
    "fit_asymmetry,split_asymmetry",
    [(False, 0.35), (True, -0.25)],
    ids=("configured", "fitted"),
)
def test_effective_shape_parameters_reconstruct_fitted_components_and_moments(
    fit_asymmetry,
    split_asymmetry,
):
    from sers_core.models import observed_pseudo_voigt_unit_area
    from sers_core.potential_response import _Noise

    settings = _settings(
        asymmetry=0.35,
        fit_asymmetry=fit_asymmetry,
        fit_eta=False,
        background="polynomial",
    )
    settings = replace(
        settings,
        bands=(
            *settings.bands[:4],
            replace(settings.bands[4], width_mode="split_loglinear"),
        ),
    )
    problem = _problem("E3", settings)
    vector = problem.initial()
    split_index = problem.asymmetry_indexes[4]
    if split_index is not None:
        vector[split_index] = split_asymmetry
    centers, widths, _ = problem.centers_widths(vector)
    etas = problem.eta_values(vector)
    effective_asymmetries = np.array([0.0, 0.0, 0.0, 0.0, split_asymmetry])
    source_areas = np.array([900.0, 800.0, 700.0, 600.0, 500.0])
    for record_index, record in enumerate(problem.records):
        source_profiles = np.column_stack(
            [
                observed_pseudo_voigt_unit_area(
                    record.x,
                    centers[record_index, role_index],
                    widths[record_index, role_index],
                    etas[record_index, role_index],
                    asymmetry=effective_asymmetries[role_index],
                )
                for role_index in range(len(problem.roles))
            ]
        )
        record.y = 7.0 + source_profiles @ source_areas

    evaluation = problem.evaluate(vector, _Noise(0.0, 1.0), curves=True)
    for record in evaluation["records"]:
        x = np.asarray(record["x"])
        components = np.asarray(record["components"])
        areas = np.asarray(record["areas"])
        assert np.all(areas > 0.0)
        assert np.array_equal(record["asymmetry"][:4], np.zeros(4))
        assert record["asymmetry"][4] == pytest.approx(split_asymmetry)
        for role_index, component in enumerate(components):
            reconstructed = areas[role_index] * observed_pseudo_voigt_unit_area(
                x,
                record["centers_cm1"][role_index],
                record["fwhm_cm1"][role_index],
                record["eta"][role_index],
                asymmetry=record["asymmetry"][role_index],
            )
            assert np.allclose(reconstructed, component, rtol=1e-12, atol=1e-12)
            assert np.dot(x, reconstructed) / np.sum(reconstructed) == pytest.approx(
                np.dot(x, component) / np.sum(component),
                rel=1e-12,
            )
        symmetric_split = areas[4] * observed_pseudo_voigt_unit_area(
            x,
            record["centers_cm1"][4],
            record["fwhm_cm1"][4],
            record["eta"][4],
        )
        assert not np.allclose(components[4], symmetric_split, rtol=1e-5, atol=1e-12)


def test_settings_require_confirmed_unique_roles_and_review_hash():
    with pytest.raises(ValueError, match="confirmed_by"):
        BandRole("CN", "cn", (2200, 2250), "")
    with pytest.raises(ValueError):
        _settings(review_input_sha256="not-a-sha256")
    with pytest.raises(ValueError):
        replace(_settings(), bands=(_settings().bands[0],))
    with pytest.raises(ValueError):
        replace(_settings(), bands=(BandRole("CN", "cn", (1600, 1750), "reviewer"),))


def test_result_payload_cannot_mutate_its_canonical_snapshot():
    from dataclasses import FrozenInstanceError
    from sers_core.potential_response_types import PotentialResponseResult

    source = {"records": [{"y": [1.0, 2.0]}]}
    result = PotentialResponseResult(source)
    digest = result.content_sha256
    source["records"][0]["y"][0] = 99
    result.payload["records"][0]["y"][1] = 100
    detached = result.to_payload()
    detached["records"].clear()
    assert result.to_payload() == {"records": [{"y": [1.0, 2.0]}]}
    assert result.content_sha256 == digest
    with pytest.raises(FrozenInstanceError):
        result._canonical = "{}"


@pytest.mark.parametrize(
    "policy",
    [
        {"center_mode": "quadratic"},
        {"center_mode": "free"},
        {"width_mode": "loglinear"},
        {"width_mode": "split_loglinear"},
    ],
)
def test_cc_role_policy_cannot_change_the_declared_six_model_hierarchy(policy):
    settings = _settings()
    with pytest.raises(ValueError, match="CC trajectory modes"):
        replace(
            settings, bands=(replace(settings.bands[0], **policy), *settings.bands[1:])
        )
