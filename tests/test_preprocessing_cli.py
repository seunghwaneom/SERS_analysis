from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from sers_core.config import built_in_acquisition_profile, freeze_json_mapping
from sers_core.run_spec import (
    NIRRunInputs,
    RunSpecValidationError,
    build_run_spec,
    nir_run_spec_to_analysis_config,
    summarize_active_settings,
)


@pytest.fixture()
def runner():
    path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    module_spec = importlib.util.spec_from_file_location("sers_preprocessing_cli", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


def _nir_inputs(**overrides: object) -> NIRRunInputs:
    profile = built_in_acquisition_profile()
    values = {
        "source_paths": ("source",),
        "profile_id": profile.profile_id,
        "acquisition_profile": profile,
        **overrides,
    }
    return NIRRunInputs(**values)


def _parse(runner, *options: str):
    return runner.build_parser().parse_args(["--base-dir", ".", *options])


@pytest.mark.parametrize("enabled,fraction", [(True, 0.02), (False, 0.1), (True, 0.25)])
def test_endpoint_leveling_survives_run_spec_config_and_summary(enabled, fraction):
    inputs = _nir_inputs(
        endpoint_leveling_enabled=enabled,
        endpoint_leveling_fraction=fraction,
    )
    spec = build_run_spec("nir", inputs)
    config = nir_run_spec_to_analysis_config(spec)
    summary = summarize_active_settings(spec)

    for settings in (inputs, spec, config):
        assert settings.endpoint_leveling_enabled is enabled
        assert settings.endpoint_leveling_fraction == fraction
    assert summary["endpoint_leveling_enabled"] is enabled
    assert summary["endpoint_leveling_fraction"] == fraction


def test_new_run_input_defaults_enable_endpoint_leveling():
    inputs = _nir_inputs()
    spec = build_run_spec("nir", inputs)
    assert inputs.endpoint_leveling_enabled is True
    assert spec.endpoint_leveling_enabled is True
    assert spec.endpoint_leveling_fraction == 0.02


@pytest.mark.parametrize("value", [0, -0.01, 0.250001, float("inf"), float("nan"), True])
def test_run_spec_rejects_invalid_endpoint_fraction_even_when_disabled(value):
    with pytest.raises(RunSpecValidationError) as error:
        build_run_spec(
            "nir",
            _nir_inputs(endpoint_leveling_enabled=False, endpoint_leveling_fraction=value),
        )
    assert list(error.value.field_errors) == ["endpoint_leveling_fraction"]


def test_run_spec_rejects_non_boolean_endpoint_setting():
    with pytest.raises(RunSpecValidationError, match="endpoint_leveling_enabled"):
        build_run_spec("nir", _nir_inputs(endpoint_leveling_enabled="false"))


@pytest.mark.parametrize(
    "options,enabled,fraction",
    [
        ((), True, 0.02),
        (("--endpoint-leveling",), True, 0.02),
        (("--no-endpoint-leveling", "--endpoint-leveling-fraction", "0.1"), False, 0.1),
    ],
)
def test_cli_new_run_endpoint_options_resolve_and_enter_provenance(
    runner, options, enabled, fraction
):
    args = _parse(runner, *options)
    spec, plan = runner.resolve_staged_nir_request(args, source_paths=("source",))
    provenance = runner._staged_provenance_for_spec(spec)

    assert plan is None
    assert spec.endpoint_leveling_enabled is enabled
    assert spec.endpoint_leveling_fraction == fraction
    assert provenance["endpoint_leveling"]["enabled"] is enabled
    assert provenance["endpoint_leveling"]["fraction"] == fraction


@pytest.mark.parametrize("value", ["0", "-0.1", "0.26", "nan"])
def test_cli_rejects_invalid_endpoint_fraction_before_execution(runner, value):
    args = _parse(runner, "--endpoint-leveling-fraction", value)
    with pytest.raises(runner.CLIUsageError, match="endpoint_leveling_fraction"):
        runner.resolve_staged_nir_request(args, source_paths=("source",))


def _frozen_plan(runner, *, enabled=False, fraction=0.12):
    spec, _ = runner.resolve_staged_nir_request(
        _parse(
            runner,
            "--endpoint-leveling" if enabled else "--no-endpoint-leveling",
            "--endpoint-leveling-fraction", str(fraction),
        ),
        source_paths=("source",),
    )
    return SimpleNamespace(
        acquisition_profile=spec.acquisition_profile,
        preprocessing_provenance=freeze_json_mapping(runner._staged_provenance_for_spec(spec)),
    )


def test_frozen_plan_endpoint_values_override_cli_defaults(runner, monkeypatch):
    plan = _frozen_plan(runner)
    monkeypatch.setattr("sers_core.scenarios.load_analysis_plan", lambda path: plan)
    spec, loaded = runner.resolve_staged_nir_request(
        _parse(runner, "--analysis-plan", "frozen.json", "--endpoint-leveling"),
        source_paths=("source",),
    )
    assert loaded is plan
    assert spec.endpoint_leveling_enabled is False
    assert spec.endpoint_leveling_fraction == 0.12


def test_frozen_plan_missing_endpoint_provenance_is_rejected(runner, monkeypatch):
    plan = _frozen_plan(runner)
    provenance = runner._staged_plan_provenance(plan)
    del provenance["endpoint_leveling"]
    plan.preprocessing_provenance = freeze_json_mapping(provenance)
    monkeypatch.setattr("sers_core.scenarios.load_analysis_plan", lambda path: plan)

    with pytest.raises(runner.CLIUsageError, match="missing frozen runtime provenance: endpoint_leveling"):
        runner.resolve_staged_nir_request(
            _parse(runner, "--analysis-plan", "legacy.json"), source_paths=("source",)
        )


@pytest.mark.parametrize("field,value", [("enabled", "false"), ("fraction", 0.3)])
def test_frozen_plan_endpoint_values_are_validated(runner, monkeypatch, field, value):
    plan = _frozen_plan(runner)
    provenance = runner._staged_plan_provenance(plan)
    provenance["endpoint_leveling"][field] = value
    plan.preprocessing_provenance = freeze_json_mapping(provenance)
    monkeypatch.setattr("sers_core.scenarios.load_analysis_plan", lambda path: plan)

    with pytest.raises(runner.CLIUsageError, match="endpoint_leveling"):
        runner.resolve_staged_nir_request(
            _parse(runner, "--analysis-plan", "invalid.json"), source_paths=("source",)
        )


def test_current_preprocessing_plan_round_trip_preserves_endpoint_settings(runner, tmp_path):
    from sers_core.config import build_analysis_plan_draft
    from sers_core.scenarios import analysis_plan_to_dict

    frozen = _frozen_plan(runner, enabled=False, fraction=0.08)
    plan = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=frozen.acquisition_profile,
        preprocessing_provenance=runner._staged_plan_provenance(frozen),
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(analysis_plan_to_dict(plan)), encoding="utf-8")
    spec, loaded = runner.resolve_staged_nir_request(
        _parse(runner, "--analysis-plan", str(path)), source_paths=("source",)
    )

    assert loaded is not None
    assert spec.endpoint_leveling_enabled is False
    assert spec.endpoint_leveling_fraction == 0.08
