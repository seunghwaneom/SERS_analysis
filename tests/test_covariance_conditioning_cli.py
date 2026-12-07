from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from sers_core import pipeline
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    built_in_acquisition_profile,
)
from sers_core.fitters import STAGED_FIT_POLICY, _voltage_audit_payload
from sers_core.reporting import _a_validate_optimization_audit
from sers_core.types import ModelChoice


def load_local_runner_module():
    module_path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location(
        "sers_data_analysis_local_covariance_conditioning",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load local runner module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _config() -> AnalysisConfig:
    profile = built_in_acquisition_profile()
    return AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
    )


def _audit_envelope(covariance_conditioning: str) -> dict[str, object]:
    run = _voltage_audit_payload(
        matrix_id="a" * 64,
        region_id="region",
        choice=ModelChoice("pseudo_voigt", 2),
        fit_attempts=1,
        fit_maxfev=10,
        random_seed=0,
        rounds=[],
        policy=STAGED_FIT_POLICY,
    )
    run["covariance_conditioning"] = covariance_conditioning
    return {
        "schema": run["schema"],
        "stage": "final",
        "regions": [{
            "region_id": "region",
            "assessment_input_sha256": "b" * 64,
            "choice_id": "pseudo_voigt_2",
            "decision_status": "fit_success",
            "matrices": [run],
            "record_runs": [],
        }],
    }


def test_covariance_conditioning_parser_accepts_external_spelling() -> None:
    parser = load_local_runner_module().build_parser()
    assert parser.parse_args([]).covariance_conditioning == "column-scaled"
    assert (
        parser.parse_args(
            ["--covariance-conditioning", "raw"]
        ).covariance_conditioning
        == "raw"
    )
    assert (
        parser.parse_args(
            ["--covariance-conditioning", "column-scaled"]
        ).covariance_conditioning
        == "column-scaled"
    )
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--covariance-conditioning", "unknown"])
    assert error.value.code == 2


def test_pipeline_rejects_unknown_covariance_conditioning() -> None:
    with pytest.raises(ValueError, match="covariance_conditioning must be one of"):
        pipeline.run_analysis_on_records(
            [],
            _config(),
            covariance_conditioning="unknown",
        )


def test_reporting_validator_accepts_only_column_scaled_conditioning() -> None:
    _a_validate_optimization_audit(
        _audit_envelope("column_scaled"),
        "audit",
        "final",
    )
    with pytest.raises(ValueError, match="covariance_conditioning"):
        _a_validate_optimization_audit(_audit_envelope("raw"), "audit", "final")
