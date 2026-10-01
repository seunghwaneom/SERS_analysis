from __future__ import annotations

import copy
import hashlib
import math
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace

import pytest
from scipy.special import gammaincc

import sers_core.config as plan_config
from sers_core.config import (
    analysis_plan_content_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    candidate_region_bounds,
    replace_migration_baseline,
    resolve_analysis_plan,
    validate_acquisition_profile,
    validate_analysis_plan_draft,
    validate_resolved_analysis_plan,
)
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.types import (
    AnalysisPlanDraft,
    BaselineChallengeSpec,
    BaselineResult,
    BaselineSpec,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    PeakObservation,
    RegionSearchConfig,
    ResolvedAnalysisPlan,
    SelectedRegion,
    canonical_json_bytes,
    canonical_sha256,
    freeze_json_mapping,
)


def baseline_spec(method: str = "arpls", *, challengers: bool = False) -> tuple[BaselineSpec, BaselineChallengeSpec]:
    spec = BaselineSpec(
        method=method,
        parameters=freeze_json_mapping({"lam": 100000.0, "tol": 0.000001, "max_iter": 50, "diff_order": 2}),
        context_pad_cm1=25.0,
        provider="project_endpoint" if method == "endpoint" else "pybaselines",
        provider_version="project-endpoint/v1" if method == "endpoint" else "1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    challenge = BaselineChallengeSpec(
        enabled=challengers,
        methods=("iarpls",) if challengers else (),
        center_drift_cm1=1.0,
        width_relative_drift=0.25,
        count_mismatch_is_sensitive=True,
    )
    return spec, challenge


def profile(method: str = "arpls", *, challengers: bool = False):
    primary, challenge = baseline_spec(method, challengers=challengers)
    base = built_in_acquisition_profile("nir-cn-v1")
    return validate_acquisition_profile(
        replace(
            base,
            discovery=replace(base.discovery, baseline=primary, challengers=challenge),
        )
    )


def test_builder_default_provenance_is_a_canonical_empty_object() -> None:
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile(),
    )

    payload = analysis_plan_to_dict(draft)
    assert payload["preprocessing_provenance"] == {}
    assert analysis_plan_from_dict(payload) == draft


def test_frozen_pair_arrays_preserve_duplicates_and_plan_identity() -> None:
    provenance = {
        "reasons": [["same", "first"], ["same", "second"]],
        "nested": {"empty_array": [], "empty_object": {}},
    }
    original = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile(),
        preprocessing_provenance=provenance,
    )
    payload = analysis_plan_to_dict(original)
    assert payload["preprocessing_provenance"] == provenance
    restored = analysis_plan_from_dict(payload)
    assert restored == original
    collapsed = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile(),
        preprocessing_provenance={**provenance, "reasons": {"same": "second"}},
    )
    assert original.content_sha256 != collapsed.content_sha256


def test_candidate_bounds_reject_an_empty_selection() -> None:
    with pytest.raises(ValueError, match="candidate"):
        candidate_region_bounds(profile(), (), (2200.0, 2280.0))


@pytest.mark.parametrize("overlap_scope", ("retained", "proposed"))
def test_f09_region_overlap_scope_preserves_closed_interval_guard(overlap_scope) -> None:
    from sers_core.config import (
        RegionProposal, RegionSelectionConflict, assert_region_selection_allowed,
    )

    first = SelectedRegion(
        "region-first", (2210.0, 2230.0), ("candidate-a",), "automatic", "test",
    )
    second = SelectedRegion(
        "region-second", (2230.0, 2250.0), ("candidate-b",), "automatic", "test",
    )
    retained = (first,) if overlap_scope == "retained" else ()
    proposed = (second,) if retained else (first, second)
    proposal = RegionProposal(
        "candidates", tuple(key for item in proposed for key in item.candidate_ids),
    )

    with pytest.raises(RegionSelectionConflict) as error:
        assert_region_selection_allowed(retained, proposed, proposal=proposal)

    assert error.value.reason_code == "overlap"
    assert error.value.overlap_scope == overlap_scope
    assert error.value.proposal is proposal
    assert error.value.region_ids == (
        ("region-first",) if retained else ("region-first", "region-second")
    )
    assert first.bounds_cm1[1] == second.bounds_cm1[0]


def test_builder_still_rejects_explicit_noncanonical_provenance() -> None:
    with pytest.raises(ValueError):
        build_analysis_plan_draft(
            lifecycle="needs_discovery",
            acquisition_profile=profile(),
            preprocessing_provenance=(),
        )


def thaw(value):
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {key: thaw(nested) for key, nested in value}
        return [thaw(item) for item in value]
    return value
def candidate_set(profile_value, candidate_ids: tuple[str, ...] = ("candidate-a",)) -> CandidateSet:
    candidates = tuple(
        PeakCandidate(
            candidate_id=candidate_id,
            center_cm1=2220.0 + index * 20.0,
            prominence=12.0,
            width_cm1=4.0,
            support_record_count=1,
            total_record_count=1,
            support_fraction=1.0,
            observations=(
                PeakObservation(
                    record_id="record-a",
                    sample_index=index,
                    center_cm1=2220.0 + index * 20.0,
                    prominence=12.0,
                    width_cm1=4.0,
                    left_base_cm1=2218.0 + index * 20.0,
                    right_base_cm1=2222.0 + index * 20.0,
                    plateau_width_cm1=None,
                ),
            ),
        )
        for index, candidate_id in enumerate(candidate_ids)
    )
    return CandidateSet(
        search_range_cm1=(2200.0, 2280.0),
        candidates=candidates,
        config=profile_value.discovery,
        record_ids=("record-a",),
    )


def region(index: int = 0) -> SelectedRegion:
    return SelectedRegion(
        region_id=f"region-{index + 1}",
        bounds_cm1=(2215.0 + index * 20.0, 2225.0 + index * 20.0),
        candidate_ids=(f"candidate-{'ab'[index]}",),
        selection_origin="automatic",
        rationale="Candidate support is sufficient.",
    )


def assessments(*, eligible_choice: ModelChoice | None = None) -> tuple[ModelAssessment, ...]:
    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
    )
    return tuple(
        ModelAssessment(
            choice=choice,
            record_count=1,
            n_points=20,
            n_parameters=4,
            neg2_log_likelihood=12.0,
            aic=20.0 + index,
            aicc=22.0 + index,
            bic=24.0 + index,
            covariance_condition=10.0,
            eligible=True,
            rejection_reasons=(),
            warning_codes=() if choice == eligible_choice else ("below_minimum_prominence",),
            residuals=(),
            fit_status="fit_success",
        )
        for index, choice in enumerate(choices)
    )


def recommendation(region_id: str, *, status: str = "recommended", choice: ModelChoice | None = None) -> ComponentRecommendation:
    selected = choice or ModelChoice("pseudo_voigt", 1)
    assessed = assessments(eligible_choice=selected)
    if status == "fit_failed":
        assessed = tuple(replace(item, eligible=False, fit_status="fit_failed", aicc=None) for item in assessed)
    elif status == "review_required_no_finite_aicc":
        assessed = tuple(replace(item, aicc=None) for item in assessed)
    else:
        assessed = tuple(replace(item, aicc=22.0 if item.choice == selected else 24.0) for item in assessed)
    return ComponentRecommendation(
        region_id=region_id,
        status=status,
        recommendation=selected if status == "recommended" else None,
        assessments=assessed,
        rationale="Fixture objective evidence.",
        assessment_input_sha256="a" * 64,
    )


def decision(region_id: str, choice: ModelChoice | None = None, *, reason: str | None = None) -> FinalRegionDecision:
    return FinalRegionDecision(
        region_id=region_id,
        choice=choice or ModelChoice("pseudo_voigt", 1),
        origin="analyst_accept",
        override_reason=reason,
        decided_by="analyst",
        decided_at="2026-08-28T00:00:00Z",
    )


def draft(
    lifecycle: str,
    *,
    profile_value=None,
    candidates: CandidateSet | None = None,
    selected_regions: tuple[SelectedRegion, ...] = (),
    recommendations: tuple[ComponentRecommendation, ...] = (),
    partial_decisions: tuple[FinalRegionDecision, ...] = (),
) -> AnalysisPlanDraft:
    profile_value = profile_value or profile()
    return build_analysis_plan_draft(
        lifecycle=lifecycle,
        acquisition_profile=profile_value,
        candidates=candidates,
        suggested_regions=(),
        selected_regions=selected_regions,
        recommendations=recommendations,
        partial_decisions=partial_decisions,
        preprocessing_provenance=freeze_json_mapping({"normalization": "minmax", "despike": False}),
    )


def test_bulk_accept_preserves_explicit_override_and_accepts_remaining_region() -> None:
    profile_value = profile()
    regions = (region(0), region(1))
    options = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
    )
    def v2_recommendation(region_id: str) -> ComponentRecommendation:
        return ComponentRecommendation(
            region_id, "recommended", options[0],
            tuple(replace(item, eligible=True, rejection_reasons=(),
                          warning_codes=("below_minimum_prominence",))
                  for item in assessments()),
            "Minimum finite AICc", assessment_input_sha256="a" * 64,
        )

    recommendations = tuple(v2_recommendation(item.region_id) for item in regions)
    explicit = FinalRegionDecision(
        regions[0].region_id, options[1], "analyst_override",
        "Analyst chose the other fitted model", "first-analyst", None,
    )
    current = draft(
        "awaiting_decisions", profile_value=profile_value,
        candidates=candidate_set(profile_value, ("candidate-a", "candidate-b")),
        selected_regions=regions, recommendations=recommendations,
        partial_decisions=(explicit,),
    )
    from sers_core.config import accept_recommended_decisions, can_accept_recommended_decisions

    assert can_accept_recommended_decisions(current)
    accepted = accept_recommended_decisions(current, decided_by="second-analyst")
    assert accepted.partial_decisions[0] == explicit
    assert accepted.partial_decisions[1].choice == options[0]
    assert accepted.partial_decisions[1].decided_by == "second-analyst"
    assert accepted.partial_decisions[1].override_reason.startswith("auto-v2;")
    assert accept_recommended_decisions(accepted, decided_by="third-analyst") == accepted
    assert analysis_plan_from_dict(analysis_plan_to_dict(accepted)) == accepted


def test_bulk_accept_refuses_stale_assessment_and_missing_recommendation() -> None:
    profile_value = profile()
    selected = region()
    current = draft(
        "assessed", profile_value=profile_value,
        candidates=candidate_set(profile_value), selected_regions=(selected,),
        recommendations=(recommendation(selected.region_id),),
    )
    from sers_core.config import accept_recommended_decisions, can_accept_recommended_decisions

    stale = replace(current, content_sha256="0" * 64)
    assert not can_accept_recommended_decisions(stale)
    with pytest.raises(ValueError, match="content_sha256"):
        accept_recommended_decisions(stale, decided_by="analyst")
    unavailable = replace(
        current.recommendations[0], status="review_required_no_finite_aicc", recommendation=None,
        assessments=tuple(replace(item, aicc=None) for item in current.recommendations[0].assessments),
    )
    without_winner = draft(
        "assessed", profile_value=profile_value,
        candidates=current.candidates, selected_regions=(selected,),
        recommendations=(unavailable,),
    )
    assert not can_accept_recommended_decisions(without_winner)
    with pytest.raises(ValueError, match="recommendation"):
        accept_recommended_decisions(without_winner, decided_by="analyst")


def test_fit_failure_requires_region_reselection_without_mutating_other_decisions() -> None:
    profile_value = profile()
    candidates = candidate_set(profile_value, ("candidate-a", "candidate-b"))
    first_region, second_region = region(0), region(1)
    prior = decision(second_region.region_id)
    current = draft(
        "awaiting_decisions", profile_value=profile_value, candidates=candidates,
        selected_regions=(first_region, second_region),
        recommendations=(recommendation(first_region.region_id, status="fit_failed"),
                         recommendation(second_region.region_id)),
        partial_decisions=(prior,),
    )
    assert all(
        not hasattr(plan_config, name)
        for name in (
            "can_widen_no_eligible_region",
            "widen_no_eligible_region",
            "_widened_no_eligible_region_bounds",
        )
    )
    assert current.selected_regions == (first_region, second_region)
    assert current.partial_decisions == (prior,)
    assert current.content_sha256 == analysis_plan_content_sha256(current)


@pytest.mark.parametrize(
    ("region_index", "bounds_cm1"),
    (
        (0, (2200.0, 2240.0)),
        (1, (2240.0, 2280.0)),
        (0, (2200.0, 2280.0)),
    ),
)
def test_failed_region_has_no_widening_api_regardless_of_bounds(
    region_index: int,
    bounds_cm1: tuple[float, float],
) -> None:
    profile_value = profile()
    candidates = candidate_set(profile_value, ("candidate-a", "candidate-b"))
    edge_region = replace(
        region(region_index),
        bounds_cm1=bounds_cm1,
    )
    current = draft(
        "assessed",
        profile_value=profile_value,
        candidates=candidates,
        selected_regions=(edge_region,),
        recommendations=(
            recommendation(
                edge_region.region_id,
                status="fit_failed",
            ),
        ),
    )

    assert current.recommendations[0].status == "fit_failed"
    assert current.selected_regions == (edge_region,)
    assert not any(
        hasattr(plan_config, name)
        for name in (
            "can_widen_no_eligible_region",
            "widen_no_eligible_region",
            "_widened_no_eligible_region_bounds",
        )
    )


def test_canonical_json_recursively_freezes_and_hashes_deterministically() -> None:
    first = freeze_json_mapping({"z": [True, {"β": "x"}], "a": {"nested": 2}})
    second = freeze_json_mapping({"a": {"nested": 2}, "z": [True, {"β": "x"}]})

    assert first == second
    assert isinstance(first, tuple)
    assert canonical_json_bytes(first) == b'{"a":{"nested":2},"z":[true,{"\xce\xb2":"x"}]}'
    assert canonical_sha256(first) == hashlib.sha256(canonical_json_bytes(first)).hexdigest()
    assert thaw(first) == {"a": {"nested": 2}, "z": [True, {"β": "x"}]}

    with pytest.raises((TypeError, ValueError), match="duplicate"):
        freeze_json_mapping((("a", 1), ("a", 2)))
    with pytest.raises((TypeError, ValueError), match="finite"):
        freeze_json_mapping({"not_a_number": math.nan})
    with pytest.raises((TypeError, ValueError), match="finite"):
        freeze_json_mapping({"infinity": math.inf})


def test_canonical_hash_is_stable_across_processes() -> None:
    code = (
        "from sers_core.types import canonical_sha256, freeze_json_mapping; "
        "print(canonical_sha256(freeze_json_mapping({'z':[True, {'β':'x'}], 'a':{'nested':2}})))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    value = freeze_json_mapping({"a": {"nested": 2}, "z": [True, {"β": "x"}]})
    assert completed.stdout.strip() == canonical_sha256(value)


def test_staged_contracts_are_frozen_and_profile_validation_rejects_incompatible_challengers() -> None:
    basic = built_in_acquisition_profile("nir-cn-v1")
    assert basic.profile_id == "nir-cn-v1"
    assert basic.region_search == RegionSearchConfig(
        search_range_cm1=(2200.0, 2280.0),
        fallback_region_cm1=(2180.0, 2280.0),
        suggested_region_width_cm1=40.0,
        step_cm1=5.0,
        minimum_region_points=6,
        optimization_iterations=2,
        minimum_points_for_score=3,
        selection_policy="automatic",
    )
    assert basic.discovery.minimum_prominence_noise_ratio == 3.0
    assert basic.discovery.minimum_separation_cm1 == 5.0
    assert basic.discovery.minimum_width_cm1 == 0.5
    assert basic.discovery.maximum_width_cm1 == 40.0
    assert basic.discovery.maximum_candidates == 50
    assert basic.discovery.baseline.method == "arpls"
    assert basic.discovery.challengers.enabled is False

    with pytest.raises(FrozenInstanceError):
        basic.profile_id = "changed"  # type: ignore[misc]

    validate_acquisition_profile(profile("arpls", challengers=True))
    with pytest.raises(ValueError, match="endpoint.*challenger"):
        validate_acquisition_profile(profile("endpoint", challengers=True))
    with pytest.raises(ValueError, match="asls.*challenger"):
        validate_acquisition_profile(profile("asls", challengers=True))


def test_baseline_result_isolated_from_caller_mutation() -> None:
    import numpy as np

    x = np.array([1.0, 2.0])
    y = np.array([3.0, 4.0])
    result = BaselineResult(
        x=x,
        baseline=y,
        corrected=y,
        diagnostics=freeze_json_mapping({"provider": "fixture"}),
        converged=True,
        iterations=1,
        termination="converged",
    )
    x[0] = 99.0
    y[0] = 99.0
    assert result.x.tolist() == [1.0, 2.0]
    assert result.baseline.tolist() == [3.0, 4.0]
    assert result.corrected.flags.writeable is False
    with pytest.raises(ValueError):
        result.baseline[0] = 0.0

def test_baseline_result_freezes_diagnostics_mapping() -> None:
    import numpy as np

    diagnostics = {"provider": "fixture"}
    result = BaselineResult(
        x=np.array([1.0, 2.0]),
        baseline=np.array([0.0, 0.0]),
        corrected=np.array([1.0, 2.0]),
        diagnostics=diagnostics,  # type: ignore[arg-type]
        converged=True,
        iterations=1,
        termination="converged",
    )
    diagnostics["provider"] = "mutated"

    assert isinstance(result.diagnostics, tuple)
    assert thaw(result.diagnostics) == {"provider": "fixture"}


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("mutable", "BaselineSpec.parameters"),
        ("noncanonical", "BaselineSpec.parameters"),
        ("nonfinite", "BaselineSpec.parameters"),
        ("missing_arpls", "arpls.*parameters"),
        ("endpoint_parameters", "endpoint.*parameters"),
    ],
)
def test_profile_validation_rejects_mutable_noncanonical_and_invalid_baseline_parameters(
    case: str,
    message: str,
) -> None:
    base = built_in_acquisition_profile()
    baseline = base.discovery.baseline
    if case == "mutable":
        invalid_baseline = replace(baseline, parameters={"lam": 1e5})  # type: ignore[arg-type]
    elif case == "noncanonical":
        invalid_baseline = replace(baseline, parameters=(("z", 1), ("a", 2)))
    elif case == "nonfinite":
        invalid_baseline = replace(baseline, parameters={"lam": math.inf})  # type: ignore[arg-type]
    elif case == "missing_arpls":
        invalid_baseline = replace(
            baseline,
            parameters=freeze_json_mapping({"lam": 1e5}),
        )
    else:
        invalid_baseline = BaselineSpec(
            method="endpoint",
            parameters=freeze_json_mapping({"lam": 1e5}),
            context_pad_cm1=25.0,
            provider="project_endpoint",
            provider_version="project-endpoint/v1",
            irregular_grid_policy="uniform_baseline_interpolation",
        )
    invalid_profile = replace(
        base,
        discovery=replace(base.discovery, baseline=invalid_baseline),
    )
    with pytest.raises(ValueError, match=message):
        validate_acquisition_profile(invalid_profile)


@pytest.mark.parametrize(
    ("challengers", "message"),
    [
        (
            lambda base: replace(
                base.discovery.challengers,
                enabled=True,
                methods=("unsupported",),  # type: ignore[arg-type]
            ),
            "challenger",
        ),
        (
            lambda base: replace(
                base.discovery.challengers,
                count_mismatch_is_sensitive="yes",  # type: ignore[arg-type]
            ),
            "count_mismatch_is_sensitive",
        ),
    ],
)
def test_profile_validation_rejects_unsupported_challenger_and_nonboolean_sensitivity_policy(
    challengers,
    message: str,
) -> None:
    base = built_in_acquisition_profile()
    with pytest.raises(ValueError, match=message):
        validate_acquisition_profile(
            replace(base, discovery=replace(base.discovery, challengers=challengers(base)))
        )


@pytest.mark.parametrize(
    "provenance",
    [
        {"normalization": "minmax"},
        (("z", 1), ("a", 2)),
    ],
)
def test_draft_validation_rejects_mutable_and_noncanonical_provenance(provenance) -> None:
    original = draft("needs_discovery")
    raw = replace(original, preprocessing_provenance=provenance)  # type: ignore[arg-type]
    raw = replace(raw, content_sha256=analysis_plan_content_sha256(raw))
    with pytest.raises(ValueError, match="preprocessing_provenance"):
        validate_analysis_plan_draft(raw)


@pytest.mark.parametrize(
    ("lifecycle", "profile_value", "candidate_ids", "region_count", "recommendation_count", "decision_count"),
    [
        ("needs_baseline_review", profile("asls"), (), 0, 0, 0),
        ("needs_discovery", profile("arpls"), (), 0, 0, 0),
        ("discovered", profile("arpls"), ("candidate-a",), 0, 0, 0),
        ("regions_selected", profile("arpls"), ("candidate-a",), 1, 0, 0),
        ("assessed", profile("arpls"), ("candidate-a",), 1, 1, 0),
        ("awaiting_decisions", profile("arpls"), ("candidate-a", "candidate-b"), 2, 2, 1),
    ],
)
def test_all_draft_lifecycles_validate_and_round_trip(
    lifecycle: str,
    profile_value,
    candidate_ids: tuple[str, ...],
    region_count: int,
    recommendation_count: int,
    decision_count: int,
) -> None:
    candidates = candidate_set(profile_value, candidate_ids) if candidate_ids else None
    selected_regions = tuple(region(index) for index in range(region_count))
    recommendations = tuple(recommendation(item.region_id) for item in selected_regions[:recommendation_count])
    decisions = tuple(decision(item.region_id) for item in selected_regions[:decision_count])
    value = draft(
        lifecycle,
        profile_value=profile_value,
        candidates=candidates,
        selected_regions=selected_regions,
        recommendations=recommendations,
        partial_decisions=decisions,
    )

    assert value.lifecycle == lifecycle
    assert len(value.content_sha256) == 64
    assert analysis_plan_from_dict(analysis_plan_to_dict(value)) == value


def test_chi_square_assessment_round_trips_strictly() -> None:
    profile_value = profile("arpls")
    selected_region = region()
    original = recommendation(selected_region.region_id)
    assessed = tuple(
        replace(
            item,
            chi2=18.0 + index,
            chi2_dof=16,
            reduced_chi2=(18.0 + index) / 16.0,
            chi2_p_value=float(
                gammaincc(8.0, (18.0 + index) / 2.0)
            ),
        )
        for index, item in enumerate(original.assessments)
    )
    value = draft(
        "assessed",
        profile_value=profile_value,
        candidates=candidate_set(profile_value),
        selected_regions=(selected_region,),
        recommendations=(
            replace(original, assessments=assessed),
        ),
    )

    payload = analysis_plan_to_dict(value)
    serialized = payload["recommendations"][0]["assessments"][0]

    assert serialized["chi2"] == 18.0
    assert serialized["chi2_dof"] == 16
    assert serialized["reduced_chi2"] == pytest.approx(1.125)
    assert serialized["chi2_p_value"] == pytest.approx(
        float(gammaincc(8.0, 9.0))
    )
    assert analysis_plan_from_dict(payload) == value


def test_legacy_assessment_without_chi_square_fields_migrates() -> None:
    profile_value = profile("arpls")
    selected_region = region()
    value = draft(
        "assessed",
        profile_value=profile_value,
        candidates=candidate_set(profile_value),
        selected_regions=(selected_region,),
        recommendations=(recommendation(selected_region.region_id),),
    )
    payload = analysis_plan_to_dict(value)
    for assessment in payload["recommendations"][0]["assessments"]:
        assessment.pop("chi2")
        assessment.pop("chi2_dof")
        assessment.pop("reduced_chi2")
        assessment.pop("chi2_p_value")

    migrated = analysis_plan_from_dict(payload)

    assert migrated == value
    assert migrated.content_sha256 == value.content_sha256
    assert all(
        assessment.chi2 is None
        and assessment.chi2_dof is None
        and assessment.reduced_chi2 is None
        and assessment.chi2_p_value is None
        for assessment in migrated.recommendations[0].assessments
    )


@pytest.mark.parametrize(
    "changes",
    (
        {"chi2": 10.0},
        {
            "chi2": 10.0,
            "chi2_dof": 15,
            "reduced_chi2": 10.0 / 15.0,
            "chi2_p_value": 0.5,
        },
        {
            "chi2": 10.0,
            "chi2_dof": 16,
            "reduced_chi2": 2.0,
            "chi2_p_value": 0.5,
        },
        {
            "chi2": 10.0,
            "chi2_dof": 16,
            "reduced_chi2": 10.0 / 16.0,
            "chi2_p_value": 1.1,
        },
        {
            "chi2": 10.0,
            "chi2_dof": 16,
            "reduced_chi2": 10.0 / 16.0,
            "chi2_p_value": 0.5,
        },
    ),
)
def test_chi_square_assessment_rejects_inconsistent_metrics(
    changes: dict[str, object],
) -> None:
    profile_value = profile("arpls")
    selected_region = region()
    original = recommendation(selected_region.region_id)
    invalid_assessment = replace(original.assessments[0], **changes)

    with pytest.raises(
        ValueError,
        match="chi-square|chi2_|reduced_chi2",
    ):
        draft(
            "assessed",
            profile_value=profile_value,
            candidates=candidate_set(profile_value),
            selected_regions=(selected_region,),
            recommendations=(
                replace(
                    original,
                    assessments=(
                        invalid_assessment,
                        *original.assessments[1:],
                    ),
                ),
            ),
        )

def test_eligible_low_chi_square_p_value_validates_and_round_trips() -> None:
    profile_value = profile("arpls")
    selected_region = region()
    original = recommendation(
        selected_region.region_id,
        status="recommended",
    )
    low_p_assessment = replace(
        original.assessments[0],
        chi2=27.0,
        chi2_dof=16,
        reduced_chi2=27.0 / 16.0,
        chi2_p_value=float(gammaincc(8.0, 27.0 / 2.0)),
    )

    value = draft(
        "assessed",
        profile_value=profile_value,
        candidates=candidate_set(profile_value),
        selected_regions=(selected_region,),
        recommendations=(
            replace(
                original,
                assessments=(
                    low_p_assessment,
                    *original.assessments[1:],
                ),
                rationale="Pooled chi-square lack-of-fit evidence.",
            ),
        ),
    )

    serialized = analysis_plan_to_dict(value)
    restored = analysis_plan_from_dict(serialized)
    restored_assessment = restored.recommendations[0].assessments[0]

    assert restored_assessment.eligible
    assert restored_assessment.rejection_reasons == ()
    assert restored_assessment.chi2_p_value is not None
    assert restored_assessment.chi2_p_value < 0.05
    assert restored == value



def test_awaiting_decisions_allows_zero_decisions_and_rebuilds_exact_hash() -> None:
    value = profile("arpls")
    awaiting = draft(
        "awaiting_decisions",
        profile_value=value,
        candidates=candidate_set(value, ("candidate-a",)),
        selected_regions=(region(),),
        recommendations=(recommendation("region-1", status="review_required_no_finite_aicc"),),
        partial_decisions=(),
    )

    assert awaiting.lifecycle == "awaiting_decisions"
    assert awaiting.partial_decisions == ()
    assert awaiting.content_sha256 == analysis_plan_content_sha256(awaiting)
    assert analysis_plan_from_dict(analysis_plan_to_dict(awaiting)) == awaiting


def test_needs_baseline_review_requires_migration_asls_and_empty_evidence() -> None:
    asls = profile("asls")
    invalid_profile = profile("arpls")

    with pytest.raises(ValueError, match="needs_baseline_review.*AsLS"):
        draft("needs_baseline_review", profile_value=invalid_profile)
    with pytest.raises(ValueError, match="needs_baseline_review.*empty"):
        draft(
            "needs_baseline_review",
            profile_value=asls,
            candidates=candidate_set(asls),
        )


def test_draft_lifecycle_rejects_missing_and_extra_evidence() -> None:
    value = profile()
    candidates = candidate_set(value)
    selected = (region(),)

    invalid_cases = (
        ("needs_discovery", {"candidates": candidates}),
        ("discovered", {"candidates": None}),
        ("discovered", {"candidates": candidates, "recommendations": (recommendation("region-1"),)}),
        ("regions_selected", {"candidates": candidates, "selected_regions": ()}),
        ("assessed", {"candidates": candidates, "selected_regions": selected}),
        (
            "awaiting_decisions",
            {
                "candidates": candidate_set(value, ("candidate-a", "candidate-b")),
                "selected_regions": (region(0), region(1)),
                "recommendations": (recommendation("region-1"), recommendation("region-2")),
                "partial_decisions": (decision("region-1"), decision("region-2")),
            },
        ),
    )
    for lifecycle, values in invalid_cases:
        with pytest.raises(ValueError):
            draft(lifecycle, profile_value=value, **values)


def test_draft_rejects_duplicate_ids_dangling_references_and_ineligible_partial_decisions() -> None:
    value = profile()
    candidates = candidate_set(value)
    duplicate_region = replace(region(), region_id="region-1")
    with pytest.raises(ValueError, match="duplicate.*region"):
        draft(
            "regions_selected",
            profile_value=value,
            candidates=candidates,
            selected_regions=(region(), duplicate_region),
        )

    with pytest.raises(ValueError, match="candidate"):
        draft(
            "regions_selected",
            profile_value=value,
            candidates=candidates,
            selected_regions=(replace(region(), candidate_ids=("missing",)),),
        )

    with pytest.raises(ValueError, match="fitted"):
        draft(
            "awaiting_decisions",
            profile_value=value,
            candidates=candidates,
            selected_regions=(region(),),
            recommendations=(recommendation("region-1"),),
            partial_decisions=(decision("region-1", ModelChoice("pseudo_voigt", 2)),),
        )


def test_promotion_requires_one_eligible_final_choice_per_region_and_canonical_hash() -> None:
    value = profile()
    candidates = candidate_set(value)
    selected = (region(),)
    accepted = draft(
        "assessed",
        profile_value=value,
        candidates=candidates,
        selected_regions=selected,
        recommendations=(recommendation("region-1"),),
    )
    resolved = resolve_analysis_plan(
        draft(
            "assessed",
            profile_value=value,
            candidates=candidates,
            selected_regions=selected,
            recommendations=(recommendation("region-1"),),
            partial_decisions=(decision("region-1"),),
        )
    )

    assert isinstance(resolved, ResolvedAnalysisPlan)
    assert resolved.final_decisions == (decision("region-1"),)
    assert len(resolved.content_sha256) == 64
    assert analysis_plan_from_dict(analysis_plan_to_dict(resolved)) == resolved

    with pytest.raises(ValueError, match="final decision"):
        resolve_analysis_plan(accepted)
    with pytest.raises(ValueError, match="fitted"):
        draft(
            "assessed",
            profile_value=value,
            candidates=candidates,
            selected_regions=selected,
            recommendations=(recommendation("region-1"),),
            partial_decisions=(decision("region-1", ModelChoice("pseudo_voigt", 2)),),
        )


def test_promotion_rejects_failed_models_and_requires_reason_for_fitted_override() -> None:
    value = profile()
    candidates = candidate_set(value)
    selected = (region(),)
    failed = recommendation("region-1", status="fit_failed")
    for final_decision in (
        decision("region-1"),
        replace(decision("region-1", reason="Reviewed fitting failure."), origin="analyst_override"),
    ):
        with pytest.raises(ValueError, match="fitted"):
            draft(
                "assessed", profile_value=value, candidates=candidates,
                selected_regions=selected, recommendations=(failed,),
                partial_decisions=(final_decision,),
            )

    fitted = recommendation("region-1", status="review_required_no_finite_aicc")
    with pytest.raises(ValueError, match="overrides require a reason"):
        draft(
            "assessed", profile_value=value, candidates=candidates,
            selected_regions=selected, recommendations=(fitted,),
            partial_decisions=(decision("region-1"),),
        )
    chosen = replace(decision("region-1", reason="Reviewed finite solution."), origin="analyst_override")
    assert resolve_analysis_plan(draft(
        "assessed", profile_value=value, candidates=candidates,
        selected_regions=selected, recommendations=(fitted,), partial_decisions=(chosen,),
    )).final_decisions == (chosen,)


def test_hash_tampering_fails_before_a_plan_can_be_used() -> None:
    value = draft("needs_discovery")
    payload = analysis_plan_to_dict(value)
    payload["content_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="content_sha256"):
        analysis_plan_from_dict(payload)


def _assessed_draft() -> AnalysisPlanDraft:
    value = profile()
    return draft(
        "assessed",
        profile_value=value,
        candidates=candidate_set(value),
        selected_regions=(region(),),
        recommendations=(recommendation("region-1"),),
    )


def _resolved_plan() -> ResolvedAnalysisPlan:
    accepted = _assessed_draft()
    decision_draft = draft(
        "assessed",
        profile_value=accepted.acquisition_profile,
        candidates=accepted.candidates,
        selected_regions=accepted.selected_regions,
        recommendations=accepted.recommendations,
        partial_decisions=(decision("region-1"),),
    )
    return resolve_analysis_plan(decision_draft)


def test_promotion_rejects_a_stale_or_tampered_draft_hash() -> None:
    accepted = _assessed_draft()
    tampered = replace(
        accepted,
        preprocessing_provenance=freeze_json_mapping(
            {"normalization": "background_match", "despike": False}
        ),
        partial_decisions=(decision("region-1"),),
    )

    with pytest.raises(ValueError, match="content_sha256"):
        resolve_analysis_plan(tampered)


def test_asls_baseline_review_rejects_a_stale_or_tampered_draft_hash() -> None:
    review = draft("needs_baseline_review", profile_value=profile("asls"))
    tampered = replace(
        review,
        preprocessing_provenance=freeze_json_mapping({"normalization": "background_match"}),
    )
    replacement, _ = baseline_spec("arpls")

    with pytest.raises(ValueError, match="content_sha256"):
        replace_migration_baseline(tampered, replacement)


def _nested_payload_mapping(payload: dict[str, object], path: tuple[object, ...]) -> dict[str, object]:
    current: object = payload
    for segment in path:
        current = current[segment]  # type: ignore[index]
    assert isinstance(current, dict)
    return current


def test_plan_deserialization_rejects_unknown_artifact_type() -> None:
    payload = analysis_plan_to_dict(draft("needs_discovery"))
    payload["artifact_type"] = "unknown-analysis-plan"

    with pytest.raises(ValueError, match="artifact_type"):
        analysis_plan_from_dict(payload)


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("acquisition_profile",),
        ("acquisition_profile", "discovery"),
        ("acquisition_profile", "discovery", "baseline"),
        ("candidates",),
        ("candidates", "candidates", 0),
        ("selected_regions", 0),
        ("recommendations", 0),
        ("recommendations", 0, "assessments", 0),
        ("final_decisions", 0),
    ],
)
def test_plan_deserialization_rejects_unknown_keys_at_every_nested_object(
    path: tuple[object, ...],
) -> None:
    payload = copy.deepcopy(analysis_plan_to_dict(_resolved_plan()))
    _nested_payload_mapping(payload, path)["unexpected"] = "must not be ignored"

    with pytest.raises(ValueError, match="unknown"):
        analysis_plan_from_dict(payload)


def test_only_resolved_plans_cross_the_execution_boundary() -> None:
    unresolved = draft("needs_discovery")
    assert validate_analysis_plan_draft(unresolved) == unresolved
    with pytest.raises(ValueError, match="lifecycle"):
        resolve_analysis_plan(unresolved)


def test_partial_decisions_are_hashed_and_stale_decision_changes_are_rejected() -> None:
    value = profile()
    primary = ModelChoice("pseudo_voigt", 1)
    alternate = ModelChoice("asymmetric_pseudo_voigt", 1)
    first_recommendation = ComponentRecommendation(
        region_id="region-1",
        status="recommended",
        recommendation=primary,
        assessments=tuple(
            replace(
                assessment,
                eligible=assessment.choice in {primary, alternate},
                rejection_reasons=(
                    () if assessment.choice in {primary, alternate} else assessment.rejection_reasons
                ),
            )
            for assessment in assessments(eligible_choice=primary)
        ),
        rationale="Both fixture alternatives are eligible.",
        assessment_input_sha256="a" * 64,
    )
    second_recommendation = recommendation("region-2")
    common = {
        "profile_value": value,
        "candidates": candidate_set(value, ("candidate-a", "candidate-b")),
        "selected_regions": (region(0), region(1)),
        "recommendations": (first_recommendation, second_recommendation),
    }
    accepted = draft(
        "awaiting_decisions",
        partial_decisions=(decision("region-1", primary),),
        **common,
    )
    alternate_decision = replace(
        decision(
            "region-1",
            alternate,
            reason="Analyst selected the eligible alternative.",
        ),
        origin="analyst_override",
    )
    replacement = draft(
        "awaiting_decisions",
        partial_decisions=(alternate_decision,),
        **common,
    )
    stale = replace(
        accepted,
        partial_decisions=(alternate_decision,),
    )

    assert replacement.content_sha256 != accepted.content_sha256
    with pytest.raises(ValueError, match="content_sha256"):
        validate_analysis_plan_draft(stale)


def test_resolve_rejects_assessed_draft_with_injected_eligible_decision_and_stale_hash() -> None:
    assessed = _assessed_draft()
    injected = replace(
        assessed,
        partial_decisions=(decision("region-1"),),
    )

    with pytest.raises(ValueError, match="content_sha256"):
        resolve_analysis_plan(injected)


def test_suggested_region_can_be_selected_and_promoted_without_duplicate_identity() -> None:
    value = profile()
    candidates = candidate_set(value)
    suggested = region()
    selected_draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=value,
        candidates=candidates,
        suggested_regions=(suggested,),
        selected_regions=(suggested,),
        recommendations=(recommendation(suggested.region_id),),
        partial_decisions=(decision(suggested.region_id),),
        preprocessing_provenance=freeze_json_mapping({"normalization": "minmax"}),
    )

    resolved = resolve_analysis_plan(selected_draft)

    assert resolved.selected_regions == (suggested,)


@pytest.mark.parametrize("mutation", ("candidate_config", "dangling_candidate_reference"))
def test_resolved_plan_rejects_rehashed_candidate_integrity_mismatches(
    mutation: str,
) -> None:
    value = profile()
    resolved = resolve_analysis_plan(
        draft(
            "assessed",
            profile_value=value,
            candidates=candidate_set(value),
            selected_regions=(region(),),
            recommendations=(recommendation("region-1"),),
            partial_decisions=(decision("region-1"),),
        )
    )
    if mutation == "candidate_config":
        changed = replace(
            resolved,
            candidates=replace(
                resolved.candidates,
                config=replace(
                    value.discovery,
                    minimum_support_records=value.discovery.minimum_support_records
                    + 1,
                ),
            ),
        )
    else:
        changed = replace(
            resolved,
            selected_regions=(
                replace(resolved.selected_regions[0], candidate_ids=("missing",)),
            ),
        )
    rehashed = replace(
        changed,
        content_sha256=analysis_plan_content_sha256(changed),
    )

    with pytest.raises(ValueError, match="CandidateSet|candidate"):
        validate_resolved_analysis_plan(rehashed)


@pytest.mark.parametrize(
    "mutation",
    (
        "observation_record",
        "decision_origin",
        "selection_origin",
    ),
)
def test_resolved_plan_rejects_rehashed_invalid_observations_and_enums(
    mutation: str,
) -> None:
    value = profile()
    resolved = resolve_analysis_plan(
        draft(
            "assessed",
            profile_value=value,
            candidates=candidate_set(value),
            selected_regions=(region(),),
            recommendations=(recommendation("region-1"),),
            partial_decisions=(decision("region-1"),),
        )
    )
    if mutation == "observation_record":
        candidate = resolved.candidates.candidates[0]
        changed = replace(
            resolved,
            candidates=replace(
                resolved.candidates,
                candidates=(
                    replace(
                        candidate,
                        observations=(
                            replace(candidate.observations[0], record_id="outside-set"),
                        ),
                    ),
                ),
            ),
        )
    elif mutation == "decision_origin":
        changed = replace(
            resolved,
            final_decisions=(
                replace(resolved.final_decisions[0], origin="unsupported"),  # type: ignore[arg-type]
            ),
        )
    else:
        changed = replace(
            resolved,
            selected_regions=(
                replace(
                    resolved.selected_regions[0],
                    selection_origin="unsupported",
                ),
            ),
        )
    rehashed = replace(
        changed,
        content_sha256=analysis_plan_content_sha256(changed),
    )

    with pytest.raises(ValueError):
        validate_resolved_analysis_plan(rehashed)
