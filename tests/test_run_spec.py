from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    analysis_plan_content_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    derive_acquisition_profile,
    resolve_analysis_plan,
)
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.run_spec import (
    NIRRunInputs,
    NIRRunSpec,
    RunSpecValidationError,
    UVVisRunInputs,
    UVVisRunSpec,
    build_run_spec,
    nir_run_spec_to_analysis_config,
    normalize_analysis_modality,
    summarize_active_settings,
)
from sers_core.types import (
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    SelectedRegion,
)


def nir_inputs(**overrides: object) -> NIRRunInputs:
    profile = built_in_acquisition_profile()
    values: dict[str, object] = {
        "source_paths": (" C:/data/a ", "c:/DATA/A", "C:/data/b"),
        "profile_id": profile.profile_id,
        "acquisition_profile": profile,
        "profile_source_kind": "built_in",
        "profile_base_id": "nir-cn-v1",
        "speed_profile": "balanced",
        "fit_attempts": 4,
        "refinement_iterations": 2,
        "normalization": "minmax",
        "io_workers": 4,
        "plot_scope": "core",
        "despike_enabled": False,
        "despike_threshold": 8.0,
        "despike_max_passes": 3,
        "despike_max_width_cm1": 1.0,
    }
    values.update(overrides)
    return NIRRunInputs(**values)  # type: ignore[arg-type]


def test_final_nir_spec_is_frozen_deduplicated_and_embeds_profile() -> None:
    spec = build_run_spec("nir", nir_inputs())
    assert isinstance(spec, NIRRunSpec)
    assert spec.source_paths == ("C:/data/a", "C:/data/b")
    assert spec.acquisition_profile_sha256 == acquisition_profile_sha256(spec.acquisition_profile)
    with pytest.raises(FrozenInstanceError):
        spec.profile_id = "changed"  # type: ignore[misc]


def test_fresh_nir_despiking_defaults_and_explicit_saved_values() -> None:
    profile = built_in_acquisition_profile()
    inputs = NIRRunInputs(("C:/data/a",), profile.profile_id, profile)
    fresh = build_run_spec("nir", inputs)
    config = nir_run_spec_to_analysis_config(fresh)
    for settings in (inputs, fresh, config):
        assert settings.despike_enabled is True
        assert settings.despike_threshold == 8.0
        assert settings.despike_max_passes == 3
        assert settings.despike_max_width_cm1 == 2.0

    saved = build_run_spec("nir", nir_inputs())
    saved_config = nir_run_spec_to_analysis_config(saved, base_dir="C:/data/a")
    assert saved_config.despike_enabled is False
    assert saved_config.despike_max_width_cm1 == 1.0


def test_missing_or_mismatched_profile_snapshot_is_rejected() -> None:
    with pytest.raises(RunSpecValidationError) as missing:
        build_run_spec("nir", nir_inputs(acquisition_profile=None))
    assert "missing_acquisition_profile" in str(missing.value)

    with pytest.raises(RunSpecValidationError, match="must match"):
        build_run_spec("nir", nir_inputs(profile_id="different"))


def test_invalid_runtime_fields_are_stably_reported() -> None:
    with pytest.raises(RunSpecValidationError) as raised:
        build_run_spec(
            "nir",
            nir_inputs(source_paths=(), fit_attempts=0, io_workers=0, normalization="bad"),
        )
    assert list(raised.value.field_errors) == [
        "source_paths",
        "fit_attempts",
        "normalization",
        "io_workers",
    ]


def test_profile_hash_and_config_translation_follow_derived_snapshot() -> None:
    base = built_in_acquisition_profile()
    first = derive_acquisition_profile(
        base,
        discovery=replace(base.discovery, minimum_width_cm1=0.75),
    )
    spec = build_run_spec(
        "nir",
        nir_inputs(
            profile_id=first.profile_id,
            acquisition_profile=first,
            profile_source_kind="ui_override",
        ),
    )
    config = nir_run_spec_to_analysis_config(spec, base_dir="C:/data/a")
    assert isinstance(config, AnalysisConfig)
    assert config.acquisition_profile == first
    assert config.acquisition_profile_sha256 == acquisition_profile_sha256(first)
    assert config.profile_source_kind == "ui_override"


def test_summary_reports_profile_identity_without_scalar_fields() -> None:
    summary = summarize_active_settings(build_run_spec("nir", nir_inputs()), setting_source="test")
    assert summary["profile_id"] == "nir-cn-v1"
    assert summary["profile_source_kind"] == "built_in"
    assert summary["setting_source"] == "test"
    assert "roi_config" not in summary


def test_uvvis_contract_remains_isolated() -> None:
    spec = build_run_spec(
        "uv-vis",
        UVVisRunInputs(("sample.csv",), (300.0, 900.0), True, "core"),
    )
    assert isinstance(spec, UVVisRunSpec)
    assert spec.modality == "uvvis"
    assert spec.normalize is True
    assert summarize_active_settings(spec)["wavelength_range"] == (300.0, 900.0)


def test_modality_aliases_and_wrong_input_types_fail() -> None:
    assert normalize_analysis_modality("SERS") == "nir"
    assert normalize_analysis_modality("UV/Vis") == "uvvis"
    with pytest.raises(TypeError, match="NIR modality"):
        build_run_spec("nir", UVVisRunInputs(("sample.csv",), (300.0, 900.0), False, "core"))


def test_nir_inputs_spec_and_config_preserve_fitting_limits_and_seed() -> None:
    spec = build_run_spec(
        "nir",
        nir_inputs(
            fit_maxfev=4321,
            fit_attempts=5,
            refinement_iterations=4,
            random_seed=17,
        ),
    )
    config = nir_run_spec_to_analysis_config(spec, base_dir="C:/data/a")

    assert spec.fit_maxfev == 4321
    assert spec.random_seed == 17
    assert config.fit_maxfev == 4321
    assert config.fit_attempts == 5
    assert config.refinement_iterations == 4
    assert config.random_seed == 17


def _peak_first_draft(
    *,
    selected_peak_count: int = 1,
    recommended_count: int | None = None,
    decision_choice: ModelChoice | None = None,
    assessment_hash: str | None = "a" * 64,
    fit_status: str | None = "fit_success",
    status: str = "recommended",
    fitted_families: tuple[str, ...] = ("pseudo_voigt", "asymmetric_pseudo_voigt"),
    override_reason: str | None = None,
) -> object:
    profile = built_in_acquisition_profile()
    candidates = tuple(
        PeakCandidate(
            candidate_id=f"peak-{index}",
            center_cm1=2220.0 + index,
            prominence=1.0,
            width_cm1=1.0,
            support_record_count=1,
            total_record_count=1,
            support_fraction=1.0,
            observations=(),
        )
        for index in range(selected_peak_count)
    )
    region = SelectedRegion(
        "peak-first-region",
        (2210.0, 2250.0),
        tuple(candidate.candidate_id for candidate in candidates),
        "cli_plan",
        "Selected candidates bound the automatic component search.",
    )
    choices = tuple(
        ModelChoice(family, count)
        for count in range(1, selected_peak_count + 1)
        for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
    )
    assessments = tuple(
        ModelAssessment(
            choice=choice,
            record_count=1,
            n_points=40,
            n_parameters=5 * choice.component_count,
            neg2_log_likelihood=10.0 + index,
            aic=20.0 + index,
            aicc=21.0 + abs(choice.component_count - (selected_peak_count if recommended_count is None else recommended_count)) * 10.0 + (choice.family == "asymmetric_pseudo_voigt"),
            bic=22.0 + index,
            covariance_condition=10.0,
            eligible=choice.family in fitted_families,
            rejection_reasons=(),
            warning_codes=("below_minimum_prominence",) if choice.family in fitted_families else (),
            residuals=(),
            fit_status=fit_status if choice.family in fitted_families else "fit_failed",
        )
        for index, choice in enumerate(choices)
    )
    recommended_choice = ModelChoice(
        "pseudo_voigt",
        selected_peak_count if recommended_count is None else recommended_count,
    )
    recommendation = ComponentRecommendation(
        region_id=region.region_id,
        status=status,
        recommendation=recommended_choice if status == "recommended" else None,
        assessments=assessments,
        rationale="Pooled global assessment fixture.",
        assessment_operation="ready",
        assessment_input_sha256=assessment_hash,
    )
    choice = decision_choice or recommended_choice
    origin = "analyst_override" if override_reason is not None else "analyst_accept"
    decision = FinalRegionDecision(
        region_id=region.region_id,
        choice=choice,
        origin=origin,
        override_reason=override_reason,
        decided_by="test",
        decided_at=None,
    )
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=CandidateSet(
            search_range_cm1=profile.region_search.search_range_cm1,
            candidates=candidates,
            config=profile.discovery,
            record_ids=("record.asc",),
        ),
        selected_regions=(region,),
        recommendations=(recommendation,),
        partial_decisions=(decision,),
        preprocessing_provenance={},
    )


def test_saved_decision_requires_pool_bound_fitted_choice_and_assessment_hash() -> None:
    valid = resolve_analysis_plan(_peak_first_draft())
    payload = analysis_plan_to_dict(valid)
    restored = analysis_plan_from_dict(payload)
    assert restored == valid

    with pytest.raises(ValueError, match="selected candidate pool"):
        _peak_first_draft(
            selected_peak_count=3, decision_choice=ModelChoice("pseudo_voigt", 4)
        )
    with pytest.raises(ValueError, match="fitted"):
        _peak_first_draft(fitted_families=(), status="fit_failed")
    with pytest.raises(ValueError, match="assessment hash"):
        _peak_first_draft(assessment_hash=None)
    with pytest.raises(ValueError, match="warning-only"):
        _peak_first_draft(fit_status="fit_failed")


def test_native_count_normalization_survives_run_spec_translation() -> None:
    spec = build_run_spec("nir", nir_inputs(normalization="none"))
    assert isinstance(spec, NIRRunSpec)
    config = nir_run_spec_to_analysis_config(spec, base_dir="C:/data/a")
    assert spec.normalization == config.spectrum_normalization == "none"


@pytest.mark.parametrize("count", (3, 5))
def test_n_peak_decision_survives_plan_roundtrip(count: int) -> None:
    plan = resolve_analysis_plan(_peak_first_draft(selected_peak_count=count))
    restored = analysis_plan_from_dict(analysis_plan_to_dict(plan))
    assert restored == plan
    assert restored.final_decisions[0].choice == ModelChoice("pseudo_voigt", count)


def test_lower_count_decision_retains_candidate_pool_and_rejects_stale_plan_hash() -> None:
    plan = resolve_analysis_plan(_peak_first_draft(
        selected_peak_count=3, recommended_count=2,
    ))
    payload = analysis_plan_to_dict(plan)
    restored = analysis_plan_from_dict(payload)
    assert restored.final_decisions[0].choice == ModelChoice("pseudo_voigt", 2)
    assert restored.selected_regions[0].candidate_ids == ("peak-0", "peak-1", "peak-2")
    assert tuple(
        item.choice for item in restored.recommendations[0].assessments
    ) == tuple(
        ModelChoice(family, count)
        for count in (1, 2, 3)
        for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
    )
    payload["recommendations"][0]["assessment_input_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="content_sha256"):
        analysis_plan_from_dict(payload)


@pytest.mark.parametrize("resolved", (False, True))
def test_old_fixed_count_cache_is_authenticated_then_requires_reassessment(resolved: bool) -> None:
    draft = _peak_first_draft(selected_peak_count=3)
    current = resolve_analysis_plan(draft) if resolved else draft
    current = replace(
        current, schema_version=1,
        recommendations=tuple(replace(item, assessments=tuple(
            replace(assessment, eligible=assessment.choice.family == "pseudo_voigt",
                    fit_status="fit_success" if assessment.choice.family == "pseudo_voigt" else "fit_failed",
                    rejection_reasons=() if assessment.choice.family == "pseudo_voigt" else ("global_ineligible",),
                    warning_codes=())
            for assessment in item.assessments), warning_codes=())
            for item in current.recommendations),
    )
    current = replace(current, content_sha256=analysis_plan_content_sha256(current))
    payload = analysis_plan_to_dict(current)
    recommendation = current.recommendations[0]
    historical = replace(
        current,
        recommendations=(replace(
            recommendation,
            assessments=tuple(
                item for item in recommendation.assessments
                if item.choice.component_count == 3
            ),
        ),),
    )
    payload["recommendations"][0]["assessments"] = [
        item for item in payload["recommendations"][0]["assessments"]
        if item["choice"]["component_count"] == 3
    ]
    with pytest.raises(ValueError, match="content_sha256"):
        analysis_plan_from_dict(payload)
    stored_hash = analysis_plan_content_sha256(historical)
    payload["content_sha256"] = stored_hash

    restored = analysis_plan_from_dict(payload)

    assert restored.lifecycle == "regions_selected"
    assert restored.selected_regions == current.selected_regions
    assert restored.candidates == current.candidates
    assert restored.preprocessing_provenance == current.preprocessing_provenance
    assert restored.recommendations == ()
    assert restored.partial_decisions == ()
    assert payload["content_sha256"] == stored_hash
    assert len(payload["recommendations"][0]["assessments"]) == 2
