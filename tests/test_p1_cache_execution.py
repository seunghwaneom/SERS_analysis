from __future__ import annotations

from dataclasses import asdict, fields, replace
from importlib import import_module
import json

import pytest

from sers_core.cpa_band import CPA_BAND_MODELS, CPABandSettings
from sers_core.cpa_batch_evidence import CPAExecutionSpec
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import canonical_json_bytes, freeze_json_mapping
from tests.p1_cache_execution_support import (
    CNExecutionFixture,
    cn_execution_fixture,
    numerical_revision,
    plan_for_config,
)


_CC_CHANGES = (
    ("bounds_cm1", (1925.0, 2105.0)),
    ("maximum_fwhm_cm1", 70.0),
    ("starts", 3),
    ("asymmetric_starts", 11),
    ("max_nfev", 700),
    ("random_seed", 17),
    ("check_sensitivity", False),
    ("center_drift_limit_cm1", 2.5),
    ("max_optimization_rounds", 2),
)
_CN_CHANGES = (
    ("fit_maxfev", 6001),
    ("assessment_fit_maxfev", 1201),
    ("assessment_fit_attempts", 3),
    ("assessment_fit_tolerance", 2e-8),
    ("fit_attempts", 7),
    ("refinement_iterations", 4),
    ("center_max_deviation", 6.0),
    ("spectrum_normalization", "minmax"),
    ("endpoint_leveling_enabled", True),
    ("endpoint_leveling_fraction", 0.03),
    ("despike_enabled", False),
    ("despike_threshold", 9.0),
    ("despike_max_passes", 4),
    ("despike_max_width_cm1", 2.5),
    ("group_kinds", ("folder", "all")),
    ("random_seed", 19),
)
_CN_RETAINED_FIELDS = (
    "acquisition_profile",
    "acquisition_profile_sha256",
    "profile_source_kind",
    "profile_base_id",
    *tuple(name for name, _value in _CN_CHANGES),
)
_CN_EXCLUDED_CHANGES = (
    ("base_dir", "C:/presentation-only"),
    ("plot_scope", "dashboard"),
    ("verbose", True),
    ("max_plots", 13),
    ("io_workers", 2),
)


def _factories():
    try:
        module = import_module("sers_core._cpa_cache_execution")
    except ModuleNotFoundError:
        pytest.fail(
            "sers_core._cpa_cache_execution execution factories are absent",
            pytrace=False,
        )
    cc_factory = getattr(module, "cc_execution_spec", None)
    cn_factory = getattr(module, "cn_execution_spec", None)
    assert callable(cc_factory), "cc_execution_spec must be callable"
    assert callable(cn_factory), "cn_execution_spec must be callable"
    return cc_factory, cn_factory


def _plain(value):
    return json.loads(canonical_json_bytes(value))


@pytest.fixture(scope="module")
def cn_inputs(tmp_path_factory: pytest.TempPathFactory) -> CNExecutionFixture:
    return cn_execution_fixture(tmp_path_factory.mktemp("p1-c2-cn"))


@pytest.mark.parametrize(("field_name", "changed_value"), _CC_CHANGES)
def test_every_cc_setting_and_models_are_bound(field_name, changed_value) -> None:
    # Given: the real CC settings type and a band-matched frozen revision.
    cc_execution_spec, _ = _factories()
    settings = CPABandSettings()
    revision = numerical_revision("CC")

    # When: one classified CC setting changes.
    baseline = cc_execution_spec(settings, numerical_revision=revision)
    changed = cc_execution_spec(
        replace(settings, **{field_name: changed_value}),
        numerical_revision=revision,
    )

    # Then: all nine settings, five models, native policy, and the change are bound.
    payload = _plain(baseline.effective_settings)
    assert isinstance(baseline, CPAExecutionSpec)
    assert set(payload["cc_settings"]) == {item.name for item in fields(CPABandSettings)}
    assert payload == {
        "schema_version": "sers-cpa-effective-cc/v1",
        "cc_settings": _plain(asdict(settings)),
        "models": _plain([asdict(model) for model in CPA_BAND_MODELS]),
        "input_policy": {
            "native": True,
            "normalization": "none",
            "despike": False,
            "endpoint_leveling": False,
            "background": "joint_centered_polynomial",
        },
    }
    assert changed.execution_sha256 != baseline.execution_sha256


@pytest.mark.parametrize(("field_name", "changed_value"), _CN_CHANGES)
def test_cn_projection_matches_actual_config(
    cn_inputs: CNExecutionFixture,
    field_name,
    changed_value,
) -> None:
    # Given: the genuine current resolved plan and exact _analysis_config invocation.
    _, cn_execution_spec = _factories()
    revision = numerical_revision("CN")
    expected_config = asdict(cn_inputs.config)
    for excluded in ("base_dir", "plot_scope", "verbose", "max_plots", "io_workers"):
        expected_config.pop(excluded)

    # When: the current inputs and one matching quantitative variation are projected.
    baseline = cn_execution_spec(
        cn_inputs.config,
        cn_inputs.plan,
        numerical_revision=revision,
    )
    changed_config = replace(cn_inputs.config, **{field_name: changed_value})
    changed = cn_execution_spec(
        changed_config,
        plan_for_config(cn_inputs.plan, changed_config),
        numerical_revision=revision,
    )

    # Then: the closed current config/plan and every varied numerical field are bound.
    payload = _plain(baseline.effective_settings)
    assert isinstance(baseline, CPAExecutionSpec)
    assert set(payload["analysis_config"]) == set(_CN_RETAINED_FIELDS)
    assert payload == {
        "schema_version": "sers-cpa-effective-cn/v1",
        "analysis_config": _plain(expected_config),
        "resolved_plan": _plain(analysis_plan_to_dict(cn_inputs.plan)),
        "staged_plan_sha256": cn_inputs.plan.content_sha256,
        "input_policy": {
            "native": True,
            "execution": "resolved_staged_analysis_plan",
            "assessment_only": False,
        },
    }
    assert payload["analysis_config"][field_name] == _plain(expected_config)[field_name]
    assert changed.execution_sha256 != baseline.execution_sha256


@pytest.mark.parametrize(
    "invalid_case",
    ("stale_provenance", "stale_content_hash", "open_revision", "wrong_band"),
)
def test_cn_plan_and_config_mismatch_refuse(
    cn_inputs: CNExecutionFixture,
    invalid_case: str,
) -> None:
    # Given: one independently invalid plan/config/revision boundary case.
    _, cn_execution_spec = _factories()
    changed_provenance = _plain(cn_inputs.plan.preprocessing_provenance)
    changed_provenance["c2_stale_payload"] = True
    cases = {
        "stale_provenance": (
            replace(cn_inputs.config, random_seed=cn_inputs.config.random_seed + 1),
            cn_inputs.plan,
            numerical_revision("CN"),
        ),
        "stale_content_hash": (
            cn_inputs.config,
            replace(
                cn_inputs.plan,
                preprocessing_provenance=freeze_json_mapping(changed_provenance),
            ),
            numerical_revision("CN"),
        ),
        "open_revision": (
            cn_inputs.config,
            cn_inputs.plan,
            freeze_json_mapping({**_plain(numerical_revision("CN")), "extra": True}),
        ),
        "wrong_band": (
            cn_inputs.config,
            cn_inputs.plan,
            numerical_revision("CC"),
        ),
    }
    config, plan, revision = cases[invalid_case]

    # When / Then: stale, open, or cross-band evidence refuses at the boundary.
    with pytest.raises(ValueError):
        cn_execution_spec(config, plan, numerical_revision=revision)


@pytest.mark.parametrize(("field_name", "changed_value"), _CN_EXCLUDED_CHANGES)
def test_presentation_and_cross_band_independence(
    cn_inputs: CNExecutionFixture,
    field_name,
    changed_value,
) -> None:
    # Given: independent CC/CN inputs and one presentation/loading-only CN change.
    cc_execution_spec, cn_execution_spec = _factories()
    cc_revision = numerical_revision("CC")
    cn_revision = numerical_revision("CN")
    cc_settings = CPABandSettings()
    baseline_cc = cc_execution_spec(cc_settings, numerical_revision=cc_revision)
    baseline_cn = cn_execution_spec(
        cn_inputs.config,
        cn_inputs.plan,
        numerical_revision=cn_revision,
    )

    # When: excluded CN presentation state and each band's quantitative state change.
    presented_cn = cn_execution_spec(
        replace(cn_inputs.config, **{field_name: changed_value}),
        cn_inputs.plan,
        numerical_revision=cn_revision,
    )
    changed_cc = cc_execution_spec(
        replace(cc_settings, random_seed=cc_settings.random_seed + 1),
        numerical_revision=cc_revision,
    )
    grouped_config = replace(cn_inputs.config, group_kinds=("folder", "all"))
    changed_cn = cn_execution_spec(
        grouped_config,
        plan_for_config(cn_inputs.plan, grouped_config),
        numerical_revision=cn_revision,
    )

    # Then: presentation is excluded and quantitative changes stay in their band.
    assert presented_cn == baseline_cn
    assert changed_cc.execution_sha256 != baseline_cc.execution_sha256
    assert changed_cn.execution_sha256 != baseline_cn.execution_sha256
    assert cc_execution_spec(cc_settings, numerical_revision=cc_revision) == baseline_cc
    assert cn_execution_spec(
        cn_inputs.config,
        cn_inputs.plan,
        numerical_revision=cn_revision,
    ) == baseline_cn
