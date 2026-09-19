from __future__ import annotations

import argparse
import copy
from concurrent.futures import CancelledError
from dataclasses import FrozenInstanceError, asdict, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from sers_core import config as config_module
from sers_core import pipeline as pipeline_module
from sers_core.config import (
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    derive_acquisition_profile,
    freeze_json_mapping,
    resolve_analysis_plan,
)
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import (
    BaselineChallengeSpec,
    BaselineSpec,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    ResolvedAnalysisPlan,
    SelectedRegion,
)


def load_local_runner_module():
    module_path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location("sers_data_analysis_local_staged", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load local runner module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def runner():
    return load_local_runner_module()


def _profile_payload(profile=None) -> dict[str, object]:
    value = profile or built_in_acquisition_profile()
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=value,
        preprocessing_provenance={},
    )
    return copy.deepcopy(analysis_plan_to_dict(draft)["acquisition_profile"])


def _provenance(profile, *, speed_profile: str = "accurate") -> dict[str, object]:
    from sers_core.preprocess import full_range_preprocessing_provenance

    speed_values = {
        "accurate": (6, 3),
        "balanced": (4, 2),
        "fast": (2, 1),
    }
    fit_attempts, refinement_iterations = speed_values[speed_profile]
    return {
        **full_range_preprocessing_provenance(
            config_module.AnalysisConfig(
                base_dir="source",
                acquisition_profile=profile,
                acquisition_profile_sha256=acquisition_profile_sha256(profile),
                profile_source_kind="built_in",
                profile_base_id="nir-cn-v1",
                spectrum_normalization="minmax",
                despike_enabled=False,
                despike_max_width_cm1=1.0,
                endpoint_leveling_enabled=False,
                endpoint_leveling_fraction=0.12,
            )
        ),
        "profile_id": profile.profile_id,
        "profile_sha256": acquisition_profile_sha256(profile),
        "profile_source_kind": "built_in",
        "profile_base_id": "nir-cn-v1",
        "speed_profile": speed_profile,
        "normalization": "minmax",
        "despike": {
            "enabled": False,
            "threshold": 8.0,
            "max_passes": 3,
            "max_width_cm1": 1.0,
        },
        "fitting": {
            "fit_attempts": fit_attempts,
            "fit_maxfev": 6000,
            "refinement_iterations": refinement_iterations,
            "random_seed": 0,
            "likelihood": "estimated_noise_gaussian",
        },
    }


def _candidate_set(profile, *, record_ids=("record.asc",)) -> CandidateSet:
    return CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=(),
        config=profile.discovery,
        record_ids=record_ids,
    )


def _assessments(*, all_ineligible: bool = False) -> tuple[ModelAssessment, ...]:
    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
        ModelChoice("pseudo_voigt", 2),
        ModelChoice("asymmetric_pseudo_voigt", 2),
    )
    return tuple(
        ModelAssessment(
            choice=choice,
            record_count=1,
            n_points=40,
            n_parameters=5 if choice.component_count == 1 else 10,
            neg2_log_likelihood=10.0 + index,
            aic=20.0 + index,
            aicc=21.0 + index,
            bic=22.0 + index,
            covariance_condition=10.0,
            eligible=not all_ineligible and index == 0,
            rejection_reasons=("no_converged_basin",) if all_ineligible or index else (),
            residuals=(),
        )
        for index, choice in enumerate(choices)
    )


def _resolved_plan(profile=None, *, speed_profile: str = "accurate") -> ResolvedAnalysisPlan:
    value = profile or built_in_acquisition_profile()
    region = SelectedRegion(
        region_id="region-a",
        bounds_cm1=(2210.0, 2250.0),
        candidate_ids=(),
        selection_origin="cli_plan",
        rationale="Test region.",
    )
    recommendation = ComponentRecommendation(
        region_id=region.region_id,
        status="recommended",
        recommendation=ModelChoice("pseudo_voigt", 1),
        assessments=_assessments(),
        rationale="Unambiguous fixture.",
    )
    decision = FinalRegionDecision(
        region_id=region.region_id,
        choice=ModelChoice("pseudo_voigt", 1),
        origin="cli_auto_unambiguous",
        override_reason=None,
        decided_by=None,
        decided_at=None,
    )
    return resolve_analysis_plan(
        build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=value,
            candidates=_candidate_set(value),
            selected_regions=(region,),
            recommendations=(recommendation,),
            partial_decisions=(decision,),
            preprocessing_provenance=_provenance(value, speed_profile=speed_profile),
        )
    )


def _awaiting_plan(profile=None):
    value = profile or built_in_acquisition_profile()
    regions = (
        SelectedRegion("region-a", (2205.0, 2235.0), (), "cli_plan", "A"),
        SelectedRegion("region-b", (2240.0, 2270.0), (), "cli_plan", "B"),
    )
    recommended = ComponentRecommendation(
        regions[0].region_id,
        "recommended",
        ModelChoice("pseudo_voigt", 1),
        _assessments(),
        "Recommended fixture.",
    )
    ambiguous_assessments = list(_assessments())
    ambiguous_assessments[1] = replace(ambiguous_assessments[1], eligible=True, rejection_reasons=())
    ambiguous = ComponentRecommendation(
        regions[1].region_id,
        "ambiguous",
        ModelChoice("pseudo_voigt", 1),
        tuple(ambiguous_assessments),
        "Ambiguous fixture.",
    )
    partial = FinalRegionDecision(
        regions[0].region_id,
        ModelChoice("pseudo_voigt", 1),
        "cli_auto_unambiguous",
        None,
        None,
        None,
    )
    return build_analysis_plan_draft(
        lifecycle="awaiting_decisions",
        acquisition_profile=value,
        candidates=_candidate_set(value),
        selected_regions=regions,
        recommendations=(recommended, ambiguous),
        partial_decisions=(partial,),
        preprocessing_provenance=_provenance(value),
    )


def _zero_decision_ambiguous_plan(profile=None):
    value = profile or built_in_acquisition_profile()
    region = SelectedRegion("region-a", (2210.0, 2250.0), (), "cli_plan", "A")
    recommendation = ComponentRecommendation(
        region.region_id,
        "ambiguous",
        ModelChoice("pseudo_voigt", 1),
        _assessments(),
        "Ambiguous fixture with no decisions yet.",
    )
    return build_analysis_plan_draft(
        lifecycle="awaiting_decisions",
        acquisition_profile=value,
        candidates=_candidate_set(value),
        selected_regions=(region,),
        recommendations=(recommendation,),
        partial_decisions=(),
        preprocessing_provenance=_provenance(value),
    )


def _no_eligible_plan(profile=None):
    value = profile or built_in_acquisition_profile()
    region = SelectedRegion("region-a", (2210.0, 2250.0), (), "cli_plan", "A")
    recommendation = ComponentRecommendation(
        region.region_id,
        "no_eligible_model",
        None,
        _assessments(all_ineligible=True),
        "No eligible fixture.",
    )
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=value,
        candidates=_candidate_set(value),
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance=_provenance(value),
    )


def _write_plan(path: Path, plan) -> None:
    path.write_text(
        json.dumps(analysis_plan_to_dict(plan), ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _peak_first_recommendation(
    *,
    status: str = "recommended",
    winner: ModelChoice | None = None,
    eligible: tuple[bool, bool] = (True, True),
    operation: str = "ready",
    assessment_hash: str | None = "a" * 64,
    fit_status: str | None = "fit_success",
) -> ComponentRecommendation:
    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
    )
    return ComponentRecommendation(
        region_id="peak-first-region",
        status=status,
        recommendation=winner if winner is not None else choices[0],
        assessments=tuple(
            ModelAssessment(
                choice=choice,
                record_count=1,
                n_points=40,
                n_parameters=5,
                neg2_log_likelihood=10.0 + index,
                aic=20.0 + index,
                aicc=21.0 + index,
                bic=22.0 + index,
                covariance_condition=10.0,
                eligible=eligible[index],
                rejection_reasons=() if eligible[index] else ("global_ineligible",),
                residuals=(),
                fit_status=fit_status,
            )
            for index, choice in enumerate(choices)
        ),
        rationale="Pooled global assessment fixture.",
        assessment_operation=operation,
        assessment_input_sha256=assessment_hash,
    )


def _peak_first_decision(
    choice: ModelChoice,
    *,
    origin: str = "analyst_accept",
    reason: str | None = None,
) -> FinalRegionDecision:
    return FinalRegionDecision(
        region_id="peak-first-region",
        choice=choice,
        origin=origin,
        override_reason=reason,
        decided_by="test",
        decided_at=None,
    )


def test_recommended_and_ambiguous_decision_paths_enforce_reason_and_eligibility() -> None:
    recommended = _peak_first_recommendation()
    winner = recommended.recommendation
    assert winner is not None
    alternate = recommended.assessments[1].choice

    assert config_module._decision_is_supported(
        _peak_first_decision(winner),
        recommended,
        selected_peak_count=1,
    )
    assert config_module._decision_is_supported(
        _peak_first_decision(
            alternate,
            origin="analyst_override",
            reason="The globally eligible alternate better matches the documented sample.",
        ),
        recommended,
        selected_peak_count=1,
    )
    assert not config_module._decision_is_supported(
        _peak_first_decision(alternate, origin="analyst_override"),
        recommended,
        selected_peak_count=1,
    )

    ambiguous = _peak_first_recommendation(status="ambiguous")
    assert not config_module._decision_is_supported(
        _peak_first_decision(ambiguous.assessments[0].choice),
        ambiguous,
        selected_peak_count=1,
    )
    assert config_module._decision_is_supported(
        _peak_first_decision(
            ambiguous.assessments[0].choice,
            reason="Both globally eligible choices remain plausible.",
        ),
        ambiguous,
        selected_peak_count=1,
    )
    ineligible = _peak_first_recommendation(eligible=(False, True))
    assert not config_module._decision_is_supported(
        _peak_first_decision(ineligible.assessments[0].choice),
        ineligible,
        selected_peak_count=1,
    )


def test_no_eligible_unsupported_stale_cancelled_and_failed_states_never_start_final() -> None:
    choice = ModelChoice("pseudo_voigt", 1)
    cases = (
        ("no_eligible_model", _peak_first_recommendation(status="no_eligible_model", eligible=(False, False)), 1),
        ("unsupported_selection", _peak_first_recommendation(operation="unsupported_selection", assessment_hash=None), 1),
        ("empty_peak_selection", _peak_first_recommendation(), 0),
        ("cancelled", _peak_first_recommendation(operation="cancelled", assessment_hash=None), 1),
        ("failed", _peak_first_recommendation(fit_status="fit_failed"), 1),
    )
    final_fit_calls: list[str] = []
    for name, recommendation, peak_count in cases:
        decision = _peak_first_decision(choice, reason="Blocked fixture reason.")
        if config_module._decision_is_supported(
            decision,
            recommendation,
            selected_peak_count=peak_count,
        ):
            final_fit_calls.append(name)
    assert final_fit_calls == []

    stale = _peak_first_recommendation(assessment_hash="a" * 64)
    stale_plan = SimpleNamespace(
        selected_regions=(SelectedRegion("peak-first-region", (2210.0, 2250.0), ("peak-0",), "cli_plan", "Stale-input fixture."),),
        recommendations=(stale,),
        final_decisions=(_peak_first_decision(choice),),
        acquisition_profile=object(),
        preprocessing_provenance={},
    )
    with patch.object(
        pipeline_module,
        "build_region_assessment_scope",
        return_value=((), (), "b" * 64),
    ):
        assert not pipeline_module._assessment_bundle_matches_current_inputs(
            stale_plan,
            {"peak-first-region": object()},
            [],
            SimpleNamespace(
                random_seed=0,
                assessment_fit_attempts=1,
                assessment_fit_tolerance=1e-12,
                assessment_fit_maxfev=1,
            ),
        )
    assert final_fit_calls == []


def _parse(runner, *args: str) -> argparse.Namespace:
    return runner.build_parser().parse_args(list(args))


def test_staged_parser_help_is_lazy_and_removed_peak_mode_is_rejected(runner, capsys) -> None:
    original_import = __import__

    def reject_pybaselines(name, *args, **kwargs):
        if name == "pybaselines" or name.startswith("pybaselines."):
            raise ModuleNotFoundError("pybaselines deliberately unavailable")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=reject_pybaselines):
        parser = runner.build_parser()
        with pytest.raises(SystemExit) as help_exit:
            parser.parse_args(["--help"])
    assert help_exit.value.code == 0
    assert "--analysis-plan" in capsys.readouterr().out

    with pytest.raises(SystemExit) as removed_exit:
        parser.parse_args(["--peak-mode", "single"])
    assert removed_exit.value.code == 2


def test_staged_parser_accepts_repeatable_regions_and_plan_paths(runner) -> None:
    args = _parse(
        runner,
        "--analysis-plan", "draft.json",
        "--write-analysis-plan", "next.json",
        "--discover-only",
        "--region", "2210", "2230",
        "--region", "2240", "2260",
    )
    assert args.analysis_plan == "draft.json"
    assert args.write_analysis_plan == "next.json"
    assert args.discover_only is True
    assert args.region == [[2210.0, 2230.0], [2240.0, 2260.0]]


def test_staged_parser_defaults_to_native_intensity_and_accepts_explicit_legacy_modes(runner) -> None:
    default = _parse(runner, "--base-dir", ".")
    explicit_no_despike = _parse(runner, "--base-dir", ".", "--no-despike")
    explicit_minmax = _parse(runner, "--base-dir", ".", "--normalization", "minmax")
    explicit_background_match = _parse(
        runner,
        "--base-dir", ".",
        "--normalization", "background_match",
    )

    assert default.normalization == "none"
    assert default.despike_enabled is True
    assert default.despike_threshold == 8.0
    assert default.despike_max_passes == 3
    assert default.despike_max_width_cm1 == 2.0
    assert explicit_no_despike.despike_enabled is False
    assert explicit_minmax.normalization == "minmax"
    assert explicit_background_match.normalization == "background_match"


def test_nir_cn_v1_and_speed_profiles_resolve_to_frozen_exact_values(runner) -> None:
    expected = {
        "accurate": (6, 3, 2, "arpls", 50),
        "balanced": (4, 2, 1, "arpls", 30),
        "fast": (2, 1, 1, "endpoint", None),
    }
    for speed, values in expected.items():
        args = _parse(runner, "--base-dir", ".", "--speed-profile", speed)
        spec, plan = runner.resolve_staged_nir_request(args, source_paths=("source",))
        fit_attempts, refinement_iterations, optimization_iterations, method, max_iter = values
        assert plan is None
        assert spec.normalization == "none"
        assert spec.despike_enabled is True
        assert spec.despike_threshold == 8.0
        assert spec.despike_max_passes == 3
        assert spec.despike_max_width_cm1 == 2.0
        assert spec.fit_attempts == fit_attempts
        assert spec.refinement_iterations == refinement_iterations
        assert spec.acquisition_profile.region_search.optimization_iterations == optimization_iterations
        assert spec.acquisition_profile.discovery.baseline.method == method
        parameters = dict(spec.acquisition_profile.discovery.baseline.parameters)
        assert parameters.get("max_iter") == max_iter
        with pytest.raises(FrozenInstanceError):
            spec.fit_attempts = 99
        with pytest.raises(FrozenInstanceError):
            spec.acquisition_profile.region_search.step_cm1 = 99.0

    accurate, _ = runner.resolve_staged_nir_request(
        _parse(runner, "--base-dir", ".", "--speed-profile", "accurate"),
        source_paths=("source",),
    )
    assert accurate.profile_id == "nir-cn-v1"
    assert accurate.acquisition_profile.region_search.search_range_cm1 == (2200.0, 2280.0)
    assert accurate.acquisition_profile.discovery.minimum_prominence_noise_ratio == 3.0
    assert accurate.acquisition_profile.discovery.minimum_separation_cm1 == 5.0
    assert accurate.acquisition_profile.discovery.minimum_width_cm1 == 0.5
    assert accurate.acquisition_profile.discovery.maximum_width_cm1 == 40.0
    assert accurate.acquisition_profile.discovery.maximum_candidates == 50
    with pytest.raises(TypeError):
        runner.NIR_SPEED_PROFILES["balanced"] = runner.NIR_SPEED_PROFILES["fast"]


def test_profile_resolution_order_and_derived_hash_are_deterministic(runner) -> None:
    argv = (
        "--base-dir", ".",
        "--speed-profile", "fast",
        "--search-range", "2190", "2290",
        "--roi-step", "2.5",
        "--minimum-width-cm1", "0.75",
        "--baseline-method", "arpls",
        "--baseline-challengers", "snip,iarpls",
    )
    first, _ = runner.resolve_staged_nir_request(_parse(runner, *argv), source_paths=("source",))
    second, _ = runner.resolve_staged_nir_request(_parse(runner, *argv), source_paths=("source",))

    assert first == second
    assert first.profile_id.startswith("nir-cn-v1@")
    assert first.acquisition_profile_sha256 == acquisition_profile_sha256(first.acquisition_profile)
    assert first.acquisition_profile.region_search.optimization_iterations == 1
    assert first.acquisition_profile.region_search.search_range_cm1 == (2190.0, 2290.0)
    assert first.acquisition_profile.region_search.step_cm1 == 2.5
    assert first.acquisition_profile.discovery.minimum_width_cm1 == 0.75
    assert first.acquisition_profile.discovery.baseline.method == "arpls"
    assert dict(first.acquisition_profile.discovery.baseline.parameters)["max_iter"] == 15
    assert first.acquisition_profile.discovery.challengers.enabled is True
    assert first.acquisition_profile.discovery.challengers.methods == ("iarpls", "snip")
    assert first.profile_source_kind == "cli_override"

    changed, _ = runner.resolve_staged_nir_request(
        _parse(runner, *argv, "--minimum-separation-cm1", "6"),
        source_paths=("source",),
    )
    assert changed.profile_id != first.profile_id
    assert changed.acquisition_profile_sha256 != first.acquisition_profile_sha256


def test_file_profile_and_invalid_profile_inputs_fail_before_execution(runner, tmp_path) -> None:
    complete = tmp_path / "profile.json"
    complete.write_text(json.dumps(_profile_payload()), encoding="utf-8")
    spec, _ = runner.resolve_staged_nir_request(
        _parse(runner, "--base-dir", ".", "--speed-profile", "accurate", "--acquisition-profile", str(complete)),
        source_paths=("source",),
    )
    assert spec.profile_source_kind == "file"

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"schema_version": 1, "profile_id": "custom"}), encoding="utf-8")
    invalid = tmp_path / "invalid.json"
    payload = _profile_payload()
    payload["discovery"]["minimum_width_cm1"] = -1.0
    invalid.write_text(json.dumps(payload), encoding="utf-8")

    for source in ("unknown-profile", str(incomplete), str(invalid)):
        args = _parse(runner, "--base-dir", ".", "--acquisition-profile", source)
        with pytest.raises(runner.CLIUsageError):
            runner.resolve_staged_nir_request(args, source_paths=("source",))


def test_baseline_primary_challenger_validation_happens_before_discovery(runner) -> None:
    invalid = _parse(
        runner,
        "--base-dir", ".",
        "--baseline-method", "endpoint",
        "--baseline-challengers", "iarpls",
    )
    with pytest.raises(runner.CLIUsageError, match="challenger"):
        runner.resolve_staged_nir_request(invalid, source_paths=("source",))

    valid = _parse(
        runner,
        "--base-dir", ".",
        "--baseline-method", "arpls",
        "--baseline-challengers", "iarpls,rolling_ball,snip",
    )
    spec, _ = runner.resolve_staged_nir_request(valid, source_paths=("source",))
    assert spec.acquisition_profile.discovery.baseline.method == "arpls"
    assert spec.acquisition_profile.discovery.challengers.methods == (
        "iarpls", "rolling_ball", "snip"
    )


def test_explicit_zero_fit_depth_is_rejected_instead_of_falling_back(runner) -> None:
    for option in ("--fit-attempts", "--refinement-iterations"):
        args = _parse(runner, "--base-dir", ".", option, "0")
        with pytest.raises(runner.CLIUsageError):
            runner.resolve_staged_nir_request(args, source_paths=("source",))


def test_migrated_asls_requires_review_and_explicit_replacement_invalidates_evidence(runner, tmp_path) -> None:
    base = built_in_acquisition_profile()
    migration_profile = derive_acquisition_profile(
        base,
        discovery=replace(
            base.discovery,
            baseline=BaselineSpec(
                method="asls",
                parameters=freeze_json_mapping(
                    {"lam": 1e5, "p": 0.01, "max_iter": 20, "tol": 0.0, "diff_order": 2}
                ),
                context_pad_cm1=25.0,
                provider="pybaselines",
                provider_version="1.2.1",
                irregular_grid_policy="uniform_baseline_interpolation",
            ),
            challengers=BaselineChallengeSpec(False, (), 1.0, 0.25, True),
        ),
    )
    review = build_analysis_plan_draft(
        lifecycle="needs_baseline_review",
        acquisition_profile=migration_profile,
        preprocessing_provenance={"source": "migration"},
    )
    plan_path = tmp_path / "review.json"
    _write_plan(plan_path, review)

    unchanged_spec, unchanged = runner.resolve_staged_nir_request(
        _parse(runner, "--base-dir", ".", "--analysis-plan", str(plan_path)),
        source_paths=("source",),
    )
    assert unchanged.lifecycle == "needs_baseline_review"
    assert unchanged_spec.acquisition_profile.discovery.challengers.enabled is False

    for method in ("arpls", "endpoint"):
        spec, replacement = runner.resolve_staged_nir_request(
            _parse(
                runner,
                "--base-dir", ".",
                "--analysis-plan", str(plan_path),
                "--baseline-method", method,
            ),
            source_paths=("source",),
        )
        assert replacement.lifecycle == "needs_discovery"
        assert replacement.candidates is None
        assert replacement.selected_regions == ()
        assert replacement.recommendations == ()
        assert replacement.acquisition_profile.discovery.baseline.method == method
        assert replacement.content_sha256 != review.content_sha256
        assert spec.acquisition_profile_sha256 != acquisition_profile_sha256(migration_profile)

    output_path = tmp_path / "still-needs-review.json"
    args = _parse(
        runner,
        "--base-dir", str(tmp_path),
        "--analysis-plan", str(plan_path),
        "--write-analysis-plan", str(output_path),
        "--plot-scope", "none",
    )
    with (
        patch.object(runner, "load_records_from_dirs") as loader,
        patch.object(runner, "_require_staged_profile_provider") as provider,
    ):
        outcome = runner.run_from_args(args, run_plots=False)
    assert outcome.exit_code == 3
    assert outcome.result is None
    assert json.loads(output_path.read_text(encoding="utf-8"))["lifecycle"] == "needs_baseline_review"
    loader.assert_not_called()
    provider.assert_not_called()


def test_resolved_replay_uses_frozen_speed_and_profile_not_runtime_defaults(runner, tmp_path) -> None:
    plan = _resolved_plan(speed_profile="accurate")
    path = tmp_path / "resolved.json"
    _write_plan(path, plan)

    spec, loaded = runner.resolve_staged_nir_request(
        _parse(
            runner,
            "--base-dir", ".",
            "--analysis-plan", str(path),
            "--speed-profile", "fast",
        ),
        source_paths=("source",),
    )
    assert loaded == plan
    assert spec.speed_profile == "accurate"
    assert spec.normalization == "minmax"
    assert spec.despike_enabled is False
    assert spec.despike_threshold == 8.0
    assert spec.despike_max_passes == 3
    assert spec.despike_max_width_cm1 == 1.0
    assert spec.endpoint_leveling_enabled is False
    assert spec.endpoint_leveling_fraction == 0.12
    assert spec.fit_attempts == 6
    assert spec.refinement_iterations == 3
    assert spec.acquisition_profile == plan.acquisition_profile
    assert spec.acquisition_profile.discovery.baseline.method == "arpls"


def test_discover_only_writes_canonical_draft_and_exits_zero(runner, tmp_path) -> None:
    from sers_core.scenarios import analysis_plan_from_dict

    source = tmp_path / "spectra"
    source.mkdir()
    x = np.linspace(2200.0, 2280.0, 401)
    y = 10.0 + np.exp(-0.5 * ((x - 2240.0) / 1.2) ** 2)
    (source / "sample_0.5V.asc").write_text(
        "\n".join(f"{point:.8f} {intensity:.12f}" for point, intensity in zip(x, y)),
        encoding="utf-8",
    )
    output = tmp_path / "discovered.json"
    args = _parse(
        runner, "--base-dir", str(source), "--speed-profile", "fast",
        "--baseline-challengers", "", "--discover-only",
        "--write-analysis-plan", str(output), "--plot-scope", "none",
    )

    outcome = runner.run_from_args(args, run_plots=False)

    assert outcome.exit_code == 0
    saved = analysis_plan_from_dict(json.loads(output.read_text(encoding="utf-8")))
    assert saved.lifecycle == "discovered"
    assert len(saved.candidates.candidates) == 1
    assert saved.candidates.candidates[0].center_cm1 == pytest.approx(2240.0, abs=0.2)
    replay = runner.run_from_args(
        _parse(runner, "--base-dir", str(source), "--analysis-plan", str(output),
               "--discover-only"),
        run_plots=False,
    )
    assert replay.exit_code == 0
    assert replay.analysis_plan.content_sha256 == saved.content_sha256


@pytest.mark.parametrize(
    ("draft_factory", "expected_exit", "expected_lifecycle"),
    (
        (_awaiting_plan, 3, "awaiting_decisions"),
        (_zero_decision_ambiguous_plan, 3, "awaiting_decisions"),
        (_no_eligible_plan, 4, "assessed"),
    ),
)
def test_unresolved_lifecycle_exit_codes_write_plan_without_final_output(
    runner, tmp_path, draft_factory, expected_exit, expected_lifecycle
) -> None:
    plan = draft_factory()
    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    _write_plan(input_path, plan)
    fake_result = SimpleNamespace(
        draft=plan,
        plan=None,
        region_results=[],
        diagnostics={"fit_count": 0},
    )
    args = _parse(
        runner,
        "--base-dir", str(tmp_path),
        "--analysis-plan", str(input_path),
        "--write-analysis-plan", str(output_path),
        "--plot-scope", "none",
    )
    with (
        patch.object(runner, "load_records_from_dirs", return_value=([object()], {str(tmp_path): 1})),
        patch.object(runner, "_require_staged_profile_provider"),
        patch("sers_core.pipeline.run_analysis_on_records", return_value=fake_result),
    ):
        outcome = runner.run_from_args(args, run_plots=False)

    assert outcome.exit_code == expected_exit
    assert outcome.result.region_results == []
    assert json.loads(output_path.read_text(encoding="utf-8"))["lifecycle"] == expected_lifecycle


def test_regions_advance_discovered_draft_and_callbacks_are_forwarded(runner, tmp_path) -> None:
    profile = built_in_acquisition_profile()
    discovered = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=_candidate_set(profile),
        preprocessing_provenance=_provenance(profile),
    )
    resolved = _resolved_plan(profile)
    calls = []
    progress = lambda stage, completed, total: None
    cancel = lambda: None

    def fake_pipeline(records, config, plan=None, **kwargs):
        calls.append((plan, kwargs))
        assert kwargs["progress_callback"] is progress
        assert kwargs["cancel_check"] is cancel
        if len(calls) == 1:
            return SimpleNamespace(draft=discovered, plan=None, region_results=[], diagnostics={})
        assert plan.lifecycle == "regions_selected"
        assert tuple(region.bounds_cm1 for region in plan.selected_regions) == (
            (2185.0, 2195.0),
            (2240.0, 2260.0),
        )
        return SimpleNamespace(draft=None, plan=resolved, region_results=[object()], diagnostics={})

    args = _parse(
        runner,
        "--base-dir", str(tmp_path),
        "--speed-profile", "accurate",
        "--baseline-method", "endpoint",
        "--region", "2185", "2195",
        "--region", "2240", "2260",
        "--plot-scope", "none",
    )
    with (
        patch.object(runner, "load_records_from_dirs", return_value=([object()], {str(tmp_path): 1})),
        patch("sers_core.pipeline.run_analysis_on_records", side_effect=fake_pipeline),
    ):
        outcome = runner.run_from_args(
            args,
            run_plots=False,
            progress_callback=progress,
            cancel_check=cancel,
        )

    assert outcome.exit_code == 0
    assert len(calls) == 2


def test_invalid_plan_hash_exits_two_before_loading_or_fitting(runner, tmp_path) -> None:
    payload = analysis_plan_to_dict(_resolved_plan())
    payload["content_sha256"] = "0" * 64
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with (
        patch.object(runner, "load_records_from_dirs") as loader,
        patch("sers_core.pipeline.run_analysis_on_records") as pipeline,
    ):
        exit_code = runner.main(
            ["--base-dir", str(tmp_path), "--analysis-plan", str(path), "--plot-scope", "none"]
        )
    assert exit_code == 2
    loader.assert_not_called()
    pipeline.assert_not_called()


def test_empty_source_folder_exits_two_with_message_not_traceback(runner, tmp_path, capsys) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    exit_code = runner.main(["--base-dir", str(empty), "--plot-scope", "none"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Traceback" not in captured.err
    assert captured.err.startswith("ERROR:")
    assert "No readable .asc" in captured.err


def test_unreadable_sibling_asc_exits_two_naming_the_file(runner, tmp_path, capsys) -> None:
    folder = tmp_path / "mixed"
    folder.mkdir()
    rows = "\n".join(f"{2200.0 + i * 0.5!r} {100.0 + (i % 7)!r}" for i in range(80))
    (folder / "CPA 0_00V.asc").write_text("Date and Time: Mon Jan 06 10:00:00 2026\n" + rows + "\n", encoding="utf-8")
    (folder / "notes.asc").write_text("this is not a spectrum\n", encoding="utf-8")

    exit_code = runner.main(["--base-dir", str(folder), "--plot-scope", "none"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Traceback" not in captured.err
    assert captured.err.startswith("ERROR:")
    assert "notes.asc" in captured.err
    assert "acknowledged=True" not in captured.err


def test_missing_pybaselines_exits_five_before_loading_while_endpoint_runs(runner, tmp_path) -> None:
    with (
        patch.object(runner, "load_records_from_dirs") as loader,
        patch("sers_core.pipeline.run_analysis_on_records") as pipeline,
    ):
        with patch.object(
            runner.importlib,
            "import_module",
            side_effect=ModuleNotFoundError("missing_pybaselines"),
        ):
            missing_exit = runner.main(
                ["--base-dir", str(tmp_path), "--baseline-method", "arpls", "--plot-scope", "none"]
            )
    assert missing_exit == 5
    loader.assert_not_called()
    pipeline.assert_not_called()

    endpoint_result = SimpleNamespace(draft=None, plan=object(), region_results=[], diagnostics={})
    with (
        patch.object(runner, "load_records_from_dirs", return_value=([object()], {str(tmp_path): 1})),
        patch("sers_core.pipeline.run_analysis_on_records", return_value=endpoint_result),
    ):
        with patch.object(
            runner.importlib,
            "import_module",
            side_effect=ModuleNotFoundError("missing_pybaselines"),
        ):
            endpoint_exit = runner.main(
                ["--base-dir", str(tmp_path), "--baseline-method", "endpoint", "--plot-scope", "none"]
            )
    assert endpoint_exit == 0


@pytest.mark.parametrize(
    ("case", "mutate"),
    (
        (
            "boolean schema integer",
            lambda payload: payload.__setitem__("schema_version", True),
        ),
        (
            "mapping in scalar profile id",
            lambda payload: payload["acquisition_profile"].__setitem__(
                "profile_id", {"not": "a scalar"}
            ),
        ),
        (
            "array in profile object",
            lambda payload: payload.__setitem__("acquisition_profile", []),
        ),
        (
            "wrong pair length",
            lambda payload: payload["candidates"].__setitem__(
                "search_range_cm1", [2200.0]
            ),
        ),
    ),
)
def test_plan_json_parser_rejects_strict_types_before_cli_loading(
    runner,
    tmp_path,
    case,
    mutate,
) -> None:
    profile = built_in_acquisition_profile()
    valid = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=_candidate_set(profile),
        preprocessing_provenance=_provenance(profile),
    )
    payload = copy.deepcopy(analysis_plan_to_dict(valid))
    mutate(payload)
    path = tmp_path / f"{case}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    args = _parse(
        runner,
        "--base-dir",
        str(tmp_path),
        "--analysis-plan",
        str(path),
        "--plot-scope",
        "none",
    )

    with pytest.raises(runner.CLIUsageError):
        runner.resolve_staged_nir_request(args, source_paths=("source",))

    with (
        patch.object(runner, "load_records_from_dirs") as loader,
        patch("sers_core.pipeline.run_analysis_on_records") as pipeline,
    ):
        exit_code = runner.main(
            [
                "--base-dir",
                str(tmp_path),
                "--analysis-plan",
                str(path),
                "--plot-scope",
                "none",
            ]
        )

    assert exit_code == 2
    loader.assert_not_called()
    pipeline.assert_not_called()


def test_formal_cli_writes_normalized_no_eligible_assessments_and_exits_four(
    runner,
    tmp_path,
) -> None:
    original = _no_eligible_plan()
    normalized_recommendation = replace(
        original.recommendations[0],
        assessments=tuple(
            replace(
                assessment,
                neg2_log_likelihood=None,
                aic=None,
                aicc=None,
                bic=None,
                covariance_condition=None,
            )
            for assessment in original.recommendations[0].assessments
        ),
    )
    plan = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=original.acquisition_profile,
        candidates=original.candidates,
        selected_regions=original.selected_regions,
        recommendations=(normalized_recommendation,),
        preprocessing_provenance=original.preprocessing_provenance,
    )
    input_path = tmp_path / "no-eligible.json"
    output_path = tmp_path / "no-eligible-output.json"
    _write_plan(input_path, plan)
    result = SimpleNamespace(
        draft=plan,
        plan=None,
        region_results=[],
        diagnostics={"fit_count": 0},
    )
    args = _parse(
        runner,
        "--base-dir",
        str(tmp_path),
        "--analysis-plan",
        str(input_path),
        "--write-analysis-plan",
        str(output_path),
        "--plot-scope",
        "none",
    )

    with (
        patch.object(
            runner,
            "load_records_from_dirs",
            return_value=([object()], {str(tmp_path): 1}),
        ),
        patch.object(runner, "_require_staged_profile_provider"),
        patch("sers_core.pipeline.run_analysis_on_records", return_value=result),
    ):
        outcome = runner.run_from_args(args, run_plots=False)

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    serialized = payload["recommendations"][0]["assessments"]
    assert outcome.exit_code == 4
    assert all(item["aicc"] is None for item in serialized)
    assert all(item["covariance_condition"] is None for item in serialized)


def test_diagnostics_serialization_cancellation_prevents_commit_and_commit_wins_late_cancel(
    runner, tmp_path
) -> None:
    diagnostics_path = tmp_path / "diagnostics.json"
    final_result = SimpleNamespace(
        draft=None,
        plan=object(),
        region_results=[],
        diagnostics={"fit_count": 1},
    )
    args = _parse(
        runner,
        "--base-dir", str(tmp_path),
        "--baseline-method", "endpoint",
        "--save-diagnostics", str(diagnostics_path),
        "--plot-scope", "none",
    )
    cancellation = {"requested": False}
    original_dumps = runner.json.dumps

    def cancel_check() -> None:
        if cancellation["requested"]:
            raise CancelledError()

    def serialize_then_cancel(value, *args, **kwargs):
        serialized = original_dumps(value, *args, **kwargs)
        if isinstance(value, dict) and "diagnostics" in value:
            cancellation["requested"] = True
        return serialized

    with (
        patch.object(runner, "load_records_from_dirs", return_value=([object()], {str(tmp_path): 1})),
        patch("sers_core.pipeline.run_analysis_on_records", return_value=final_result),
        patch.object(runner.json, "dumps", side_effect=serialize_then_cancel),
    ):
        with pytest.raises(CancelledError):
            runner.run_from_args(args, run_plots=False, cancel_check=cancel_check)
    assert not diagnostics_path.exists()

    cancellation["requested"] = False
    original_write_text = Path.write_text

    def write_then_cancel(path: Path, *args, **kwargs):
        written = original_write_text(path, *args, **kwargs)
        cancellation["requested"] = True
        return written

    with (
        patch.object(runner, "load_records_from_dirs", return_value=([object()], {str(tmp_path): 1})),
        patch("sers_core.pipeline.run_analysis_on_records", return_value=final_result),
        patch.object(Path, "write_text", new=write_then_cancel),
    ):
        outcome = runner.run_from_args(args, run_plots=False, cancel_check=cancel_check)
    assert outcome.exit_code == 0
    assert diagnostics_path.is_file()


def test_staged_publication_rejects_identical_plan_and_diagnostics_targets(
    runner, tmp_path
) -> None:
    target = tmp_path / "artifact.json"
    target.write_text("prior", encoding="utf-8")
    outcome = runner.CLIOutcome(
        0,
        SimpleNamespace(diagnostics={"fit_count": 1}),
        None,
        None,
        _resolved_plan(),
    )
    args = SimpleNamespace(
        write_analysis_plan=str(target),
        save_diagnostics=str(target),
    )

    with pytest.raises(runner.CLIUsageError, match="distinct"):
        runner._serialize_staged_outputs(args, outcome, cancel_check=None)

    assert target.read_text(encoding="utf-8") == "prior"
    assert {path.name for path in tmp_path.iterdir()} == {"artifact.json"}


def test_staged_publication_rolls_back_every_target_when_later_replace_fails(
    runner, tmp_path
) -> None:
    plan_path = tmp_path / "plan.json"
    diagnostics_path = tmp_path / "diagnostics.json"
    plan_path.write_text("prior-plan", encoding="utf-8")
    diagnostics_path.write_text("prior-diagnostics", encoding="utf-8")
    outcome = runner.CLIOutcome(
        0,
        SimpleNamespace(diagnostics={"fit_count": 1}),
        None,
        None,
        _resolved_plan(),
    )
    args = SimpleNamespace(
        write_analysis_plan=str(plan_path),
        save_diagnostics=str(diagnostics_path),
    )
    original_replace = Path.replace
    staged_replace_count = 0

    def fail_second_staged_replace(source: Path, target: Path):
        nonlocal staged_replace_count
        if source.name.endswith(".staged.tmp"):
            staged_replace_count += 1
            if staged_replace_count == 2:
                raise OSError("second target replace failed")
        return original_replace(source, target)

    with patch.object(Path, "replace", new=fail_second_staged_replace):
        with pytest.raises(OSError, match="second target"):
            runner._serialize_staged_outputs(args, outcome, cancel_check=None)

    assert plan_path.read_text(encoding="utf-8") == "prior-plan"
    assert diagnostics_path.read_text(encoding="utf-8") == "prior-diagnostics"
    assert {path.name for path in tmp_path.iterdir()} == {
        "plan.json",
        "diagnostics.json",
    }


@pytest.mark.parametrize(
    ("case", "mutate"),
    (
        (
            "numeric string",
            lambda profile: profile["region_search"].__setitem__(
                "suggested_region_width_cm1", "40.0"
            ),
        ),
        (
            "boolean integer",
            lambda profile: profile["discovery"].__setitem__(
                "maximum_candidates", True
            ),
        ),
        (
            "numeric string pair",
            lambda profile: profile["region_search"].__setitem__(
                "search_range_cm1", ["2200.0", "2280.0"]
            ),
        ),
        (
            "mapping pair",
            lambda profile: profile["region_search"].__setitem__(
                "fallback_region_cm1", {"low": 2180.0, "high": 2280.0}
            ),
        ),
    ),
)
def test_acquisition_profile_json_rejects_non_json_scalar_types_strictly(
    runner,
    tmp_path,
    case,
    mutate,
) -> None:
    profile = _profile_payload()
    mutate(profile)
    path = tmp_path / f"{case}.json"
    path.write_text(json.dumps(profile), encoding="utf-8")

    with pytest.raises(runner.CLIUsageError):
        runner._load_staged_acquisition_profile(str(path))


def test_report_output_rejects_unassessed_draft_with_usage_error(runner, tmp_path):
    from sers_core.types import AnalysisResult

    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery", acquisition_profile=built_in_acquisition_profile(),
        preprocessing_provenance={},
    )
    result = AnalysisResult(records=(), raw_records=(), draft=draft, plan=None,
                            region_results=(), diagnostics={})
    args = runner.build_parser().parse_args(["--report-output", str(tmp_path / "report")])
    with pytest.raises(runner.CLIUsageError, match="no eligible global model in every region"):
        runner._complete_staged_outcome(
            args, result=result, config=None, run_spec=None, analysis_plan=draft,
            discover_only=False, cancel_check=None,
        )
    assert not (tmp_path / "report").exists()


def test_invalid_report_request_preserves_all_existing_output_targets(runner, tmp_path):
    from sers_core.types import AnalysisResult

    plan = _awaiting_plan()
    plan_path = tmp_path / "plan.json"
    diagnostics_path = tmp_path / "diagnostics.json"
    report_path = tmp_path / "report"
    report_path.mkdir()
    report_sentinel = report_path / "existing.txt"
    plan_path.write_text("existing-plan", encoding="utf-8")
    diagnostics_path.write_text("existing-diagnostics", encoding="utf-8")
    report_sentinel.write_text("existing-report", encoding="utf-8")
    result = AnalysisResult(
        records=(), raw_records=(), draft=plan, plan=None,
        region_results=(), diagnostics={"status": "awaiting"},
    )
    args = runner.build_parser().parse_args([
        "--write-analysis-plan", str(plan_path),
        "--save-diagnostics", str(diagnostics_path),
        "--report-output", str(report_path),
    ])

    with pytest.raises(runner.CLIUsageError):
        runner._complete_staged_outcome(
            args, result=result, config=None, run_spec=None, analysis_plan=plan,
            discover_only=False, cancel_check=None,
        )

    assert plan_path.read_text(encoding="utf-8") == "existing-plan"
    assert diagnostics_path.read_text(encoding="utf-8") == "existing-diagnostics"
    assert report_sentinel.read_text(encoding="utf-8") == "existing-report"
    assert {path.name for path in report_path.iterdir()} == {"existing.txt"}


def test_report_preflight_preserves_successful_route_order(runner, tmp_path, monkeypatch):
    from sers_core import assessment_reporting, reporting, voltage_independent_reporting

    cases = (
        (
            "resolved",
            SimpleNamespace(
                draft=None, plan=object(), region_results=(), diagnostics={},
                voltage_independent_results=(),
            ),
            "resolved",
            0,
        ),
        (
            "independent",
            SimpleNamespace(
                draft=_awaiting_plan(), plan=None, region_results=(), diagnostics={},
                voltage_independent_results=(
                    SimpleNamespace(
                        records=(), record_errors=(),
                        region=SimpleNamespace(region_id="region-a"),
                        global_rejection_reasons=("fixture",),
                    ),
                ),
            ),
            "independent",
            3,
        ),
        (
            "no-eligible",
            SimpleNamespace(
                draft=_no_eligible_plan(), plan=None, region_results=(), diagnostics={},
                voltage_independent_results=(),
            ),
            "no-eligible",
            4,
        ),
    )

    for case, result, expected_route, expected_exit in cases:
        events: list[str] = []
        monkeypatch.setattr(
            runner, "_serialize_staged_outputs",
            lambda *_args, **_kwargs: events.append("serialize"),
        )
        monkeypatch.setattr(
            assessment_reporting, "_require_no_eligible_result",
            lambda _result: events.append("validate"),
        )
        monkeypatch.setattr(
            assessment_reporting, "write_assessment_report",
            lambda *_args, **_kwargs: (
                events.append("no-eligible")
                or SimpleNamespace(output_dir=tmp_path / case)
            ),
        )
        monkeypatch.setattr(
            reporting, "write_report_manifest",
            lambda *_args, **_kwargs: events.append("resolved"),
        )
        monkeypatch.setattr(
            voltage_independent_reporting, "write_voltage_independent_report",
            lambda *_args, **_kwargs: events.append("independent") or tmp_path / case,
        )
        args = runner.build_parser().parse_args([
            "--report-output", str(tmp_path / case),
        ])

        outcome = runner._complete_staged_outcome(
            args, result=result, config=None, run_spec=None,
            analysis_plan=result.plan or result.draft,
            discover_only=False, cancel_check=None,
        )

        assert outcome.exit_code == expected_exit
        if case == "no-eligible":
            assert events == ["validate", "serialize", expected_route]
        else:
            assert events == ["serialize", expected_route]


def test_uvvis_run_config_preserves_legacy_positional_contract(runner) -> None:
    config = runner.UVVisRunConfig(
        ["sample.asc"], (300.0, 900.0), True, "none", "uvvis"
    )

    assert asdict(config) == {
        "source_paths": ["sample.asc"],
        "wavelength_range": (300.0, 900.0),
        "normalize": True,
        "plot_scope": "none",
        "analysis_type": "uvvis",
    }


def test_uvvis_normalization_metadata_is_plot_only_and_summaries_stay_raw(
    runner, tmp_path
) -> None:
    source = tmp_path / "sample.asc"
    source.write_text(
        "nm intensity\n300 10\n350 50\n400 20\n",
        encoding="utf-8",
    )

    outcomes = []
    for normalize in (False, True):
        argv = [
            "--analysis-type", "uvvis", "--base-dir", str(source),
            "--plot-scope", "none",
        ]
        if normalize:
            argv.append("--uvvis-normalize")
        outcomes.append(runner.run_from_args(_parse(runner, *argv), run_plots=False))

    raw, normalized_plot = outcomes
    assert [asdict(item) for item in raw.result.summaries] == [
        asdict(item) for item in normalized_plot.result.summaries
    ]
    assert normalized_plot.result.summaries[0].peak_absorbance == 50.0
    assert normalized_plot.config.normalize is True
    assert normalized_plot.config.plot_scope == "none"
    assert normalized_plot.result.diagnostics["normalize"] is True
    assert normalized_plot.result.diagnostics["plot_normalized"] is True
    assert normalized_plot.result.diagnostics["normalization_scope"] == "plot_only"
    assert normalized_plot.result.diagnostics["summary_metrics_scope"] == "raw"
    assert raw.config.normalize is False
    assert raw.result.diagnostics["normalization_scope"] == "none"
    assert raw.result.diagnostics["summary_metrics_scope"] == "raw"


def test_terminal_error_follows_stdout_context_in_merged_subprocess_log(tmp_path) -> None:
    malformed = tmp_path / "malformed.txt"
    malformed.write_text("not spectral data\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"

    completed = subprocess.run(
        [
            sys.executable, str(script), "--analysis-type", "uvvis",
            "--base-dir", str(malformed), "--plot-scope", "none",
        ],
        cwd=script.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode == 2
    assert completed.stdout.index("ANALYSIS_TYPE:") < completed.stdout.index("ERROR:")


@pytest.mark.parametrize("debug", [False, True])
def test_fitting_value_error_is_runtime_failure_with_opt_in_traceback(
    runner, tmp_path, capsys, debug,
) -> None:
    argv = [
        "--base-dir", str(tmp_path), "--baseline-method", "endpoint",
        "--plot-scope", "none",
    ]
    if debug:
        argv.append("--debug")
    with (
        patch.object(runner, "load_records_from_dirs", return_value=([object()], {})),
        patch("sers_core.pipeline.run_analysis_on_records", side_effect=ValueError("fit exploded")),
    ):
        assert runner.main(argv) == 1
    error = capsys.readouterr().err
    assert "ValueError" in error
    assert "fit exploded" in error
    assert ("Traceback (most recent call last)" in error) is debug


def test_unexpected_output_io_failure_is_not_usage_error(runner, capsys) -> None:
    with patch.object(runner, "run_from_args", side_effect=OSError("output disk failed")):
        assert runner.main(["--plot-scope", "none"]) == 1
    error = capsys.readouterr().err
    assert "output disk failed" in error
    assert "Traceback" not in error


@pytest.mark.parametrize("error", [CancelledError("cancelled"), KeyboardInterrupt()])
def test_cli_cancellation_keeps_interrupt_status(runner, capsys, error) -> None:
    with patch.object(runner, "run_from_args", side_effect=error):
        assert runner.main(["--plot-scope", "none", "--debug"]) == 130
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ["--fit-attempts", "0"],
        ["--search-range", "2300", "2200"],
        ["--analysis-type", "uvvis", "--uvvis-wavelength-range", "900", "300"],
        ["--analysis-type", "uvvis", "--uvvis-wavelength-range", "nan", "900"],
        ["--matplotlib-backend", "not-a-real-backend"],
    ],
)
def test_invalid_cli_values_are_usage_errors_before_analysis(runner, tmp_path, capsys, options):
    with patch("sers_core.pipeline.run_analysis_on_records") as pipeline:
        assert runner.main(["--base-dir", str(tmp_path), "--plot-scope", "none", *options]) == 2
    pipeline.assert_not_called()
    assert "Traceback" not in capsys.readouterr().err


def test_data_root_uses_cwd_then_environment_then_explicit_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SERS_DATA_ROOT", raising=False)
    local = load_local_runner_module()
    args = local.build_parser().parse_args([])
    assert local.resolve_analysis_dirs(args, Path(args.data_root)) == [tmp_path.resolve()]

    environment_root = tmp_path / "environment"
    monkeypatch.setenv("SERS_DATA_ROOT", str(environment_root))
    local = load_local_runner_module()
    args = local.build_parser().parse_args([])
    assert local.resolve_analysis_dirs(args, Path(args.data_root)) == [environment_root.resolve()]

    explicit_root = tmp_path / "explicit"
    args = local.build_parser().parse_args(["--data-root", str(explicit_root)])
    assert local.resolve_analysis_dirs(args, Path(args.data_root)) == [explicit_root.resolve()]


def test_invalid_profile_encoding_is_a_usage_error(runner, tmp_path, capsys):
    profile_path = tmp_path / "profile.json"
    profile_path.write_bytes(b"\xff")
    assert runner.main([
        "--acquisition-profile", str(profile_path), "--plot-scope", "none",
    ]) == 2
    assert "Traceback" not in capsys.readouterr().err
