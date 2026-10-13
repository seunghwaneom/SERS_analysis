from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
import re
import json
import xml.etree.ElementTree as ET
from typing import Callable

import matplotlib
import numpy as np
import pytest
from scipy.stats import chi2 as chi2_distribution

matplotlib.use("Agg", force=True)

from sers_core.config import (
    built_in_acquisition_profile,
    build_analysis_plan_draft,
    validate_acquisition_profile,
)
from sers_core.explorer_redesign import (
    StagedAssessmentCard,
    StagedCandidateCard,
    StagedDecisionCard,
    StagedExplorerController,
    StagedExplorerScenario,
    _analysis_config,
    build_staged_assessment_cards,
    build_staged_assessment_table_html,
    build_staged_candidate_cards,
    build_staged_decision_cards,
    build_staged_explorer_controller,
    build_staged_scenario_plan,
    restore_staged_explorer_workspace,
)
from sers_core.scenarios import ExplorerWorkspaceState, workspace_state_to_dict
from sers_core.types import (
    AcquisitionProfile,
    AnalysisPlanDraft,
    AnalysisResult,
    BaselineChallengeSpec,
    BaselineSpec,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    PeakObservation,
    RegionAnalysisResult,
    ResidualDiagnostics,
    ResolvedAnalysisPlan,
    SelectedRegion,
    SpectralRecord,
    freeze_json_mapping,
)


AssessmentRunner = Callable[[tuple[str, ...], AnalysisPlanDraft], tuple[ComponentRecommendation, ...]]
DiscoveryRunner = Callable[[tuple[str, ...], AcquisitionProfile], CandidateSet | AnalysisPlanDraft]


def _spectral_record(filepath: str) -> SpectralRecord:
    wavenumbers = np.linspace(2200.0, 2280.0, 161)
    return SpectralRecord(
        filepath=filepath,
        datetime=None,
        voltage=0.0,
        suffix=0,
        spot_folder="spot-a",
        spot_letter="A",
        wavenumbers=wavenumbers,
        intensities=10.0 + np.exp(-0.5 * ((wavenumbers - 2220.0) / 2.0) ** 2),
    )


def _final_region_results(plan: ResolvedAnalysisPlan) -> tuple[RegionAnalysisResult, ...]:
    recommendations = {item.region_id: item for item in plan.recommendations}
    decisions = {item.region_id: item for item in plan.final_decisions}
    return tuple(
        RegionAnalysisResult(
            region=region,
            recommendation=recommendations[region.region_id],
            final_decision=decisions[region.region_id],
            fits=(),
            summaries={},
        )
        for region in plan.selected_regions
    )


def _profile(*, method: str = "arpls") -> AcquisitionProfile:
    base = built_in_acquisition_profile("nir-cn-v1")
    if method == "arpls":
        return base
    parameters = (
        {"lam": 1e5, "p": 0.001, "max_iter": 50, "tol": 1e-6, "diff_order": 2}
        if method == "asls"
        else {}
    )
    baseline = BaselineSpec(
        method=method,
        parameters=freeze_json_mapping(parameters),
        context_pad_cm1=25.0,
        provider="pybaselines" if method == "asls" else "project_endpoint",
        provider_version="1.2.1" if method == "asls" else "project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    return validate_acquisition_profile(
        replace(
            base,
            discovery=replace(
                base.discovery,
                baseline=baseline,
                challengers=BaselineChallengeSpec(
                    enabled=False,
                    methods=(),
                    center_drift_cm1=1.0,
                    width_relative_drift=0.25,
                    count_mismatch_is_sensitive=True,
                ),
            ),
        )
    )


def _candidate_set(profile: AcquisitionProfile) -> CandidateSet:
    candidates = tuple(
        PeakCandidate(
            candidate_id=candidate_id,
            center_cm1=center,
            prominence=12.0,
            width_cm1=None if candidate_id == "candidate-a" else 4.0,
            support_record_count=2,
            total_record_count=2,
            support_fraction=1.0,
            observations=(
                PeakObservation(
                    record_id="record-a",
                    sample_index=index,
                    center_cm1=center,
                    prominence=12.0,
                    width_cm1=None if candidate_id == "candidate-a" else 4.0,
                    left_base_cm1=center - 2.0,
                    right_base_cm1=center + 2.0,
                    plateau_width_cm1=None,
                    flags=("width_unavailable", "baseline_sensitive")
                    if candidate_id == "candidate-a"
                    else (),
                ),
            ),
            flags=("width_unavailable", "baseline_sensitive")
            if candidate_id == "candidate-a"
            else (),
        )
        for index, (candidate_id, center) in enumerate(
            (("candidate-a", 2220.0), ("candidate-b", 2230.0), ("candidate-c", 2240.0))
        )
    )
    return CandidateSet(
        search_range_cm1=(2200.0, 2280.0),
        candidates=candidates,
        config=profile.discovery,
        record_ids=("record-a", "record-b"),
    )


def _assessment(
    choice: ModelChoice,
    *,
    eligible: bool,
    reduced_chi2: float = 1.0,
    aicc: float = 22.0,
    bic: float = 24.0,
) -> ModelAssessment:
    chi2_dof = 36
    chi2 = reduced_chi2 * chi2_dof
    return ModelAssessment(
        choice=choice,
        record_count=2,
        n_points=40,
        n_parameters=4,
        neg2_log_likelihood=12.0,
        aic=20.0,
        aicc=aicc,
        bic=bic,
        covariance_condition=10.0,
        eligible=eligible,
        rejection_reasons=() if eligible else ("fixture_ineligible",),
        residuals=(),
        chi2=chi2,
        chi2_dof=chi2_dof,
        reduced_chi2=reduced_chi2,
        chi2_p_value=float(chi2_distribution.sf(chi2, chi2_dof)),
    )


def _recommendation(
    region_id: str,
    *,
    selected_peak_count: int = 1,
) -> ComponentRecommendation:
    if selected_peak_count == 0:
        choices = (
            ModelChoice("pseudo_voigt", 1),
            ModelChoice("asymmetric_pseudo_voigt", 1),
            ModelChoice("pseudo_voigt", 2),
            ModelChoice("asymmetric_pseudo_voigt", 2),
        )
        assessment_input_sha256 = None
    else:
        choices = tuple(
            ModelChoice(family, count)
            for count in range(1, selected_peak_count + 1)
            for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
        )
        assessment_input_sha256 = "a" * 64
    return ComponentRecommendation(
        region_id=region_id,
        status="recommended",
        recommendation=choices[0],
        assessments=tuple(
            replace(
                _assessment(
                    choice,
                    eligible=True,
                    reduced_chi2=1.0 + 0.1 * index,
                    aicc=20.0 + index,
                ),
                warning_codes=("active_parameter_bound",) if index >= 2 else (),
                fit_status=(
                    "fit_success" if assessment_input_sha256 is not None else None
                ),
            )
            for index, choice in enumerate(choices)
        ),
        rationale="Minimum finite AICc among fitted models.",
        assessment_input_sha256=assessment_input_sha256,
    )


def _controller(
    *,
    profile: AcquisitionProfile | None = None,
    discover: DiscoveryRunner | None = None,
    assess: AssessmentRunner | None = None,
    mode: str = "advanced",
) -> StagedExplorerController:
    effective_profile = profile or _profile()
    return build_staged_explorer_controller(
        mode=mode,
        acquisition_profile=effective_profile,
        discover_candidates=discover or (lambda _records, current: _candidate_set(current)),
        assess_regions=assess
        or (
            lambda _records, draft: tuple(
                _recommendation(
                    region.region_id,
                    selected_peak_count=len(region.candidate_ids),
                )
                for region in draft.selected_regions
            )
        ),
    )


def _widget_descendants(widget):
    pending = list(getattr(widget, "children", ()))
    descendants = []
    while pending:
        item = pending.pop()
        descendants.append(item)
        pending.extend(getattr(item, "children", ()))
    return descendants


def test_preview_draft_is_provisional_and_formal_assessment_replaces_it_with_full_records() -> None:
    discovered_record_sets: list[tuple[str, ...]] = []
    assessed_record_sets: list[tuple[str, ...]] = []

    def discover(records: tuple[str, ...], profile: AcquisitionProfile) -> CandidateSet:
        discovered_record_sets.append(records)
        return _candidate_set(profile)

    def assess(records: tuple[str, ...], draft: AnalysisPlanDraft) -> tuple[ComponentRecommendation, ...]:
        assessed_record_sets.append(records)
        return tuple(
            _recommendation(
                region.region_id,
                selected_peak_count=len(region.candidate_ids),
            )
            for region in draft.selected_regions
        )

    controller = _controller(discover=discover, assess=assess)
    preview = controller.preview(("sample-record",))

    assert preview.lifecycle == "discovered"
    assert discovered_record_sets == [("sample-record",)]
    with pytest.raises(ValueError, match="provisional"):
        controller.promote()

    controller.select_regions(candidate_ids=("candidate-a",))
    formal = controller.assess(("record-a", "record-b"))

    assert formal.lifecycle == "assessed"
    assert formal is not preview
    assert assessed_record_sets == [("record-a", "record-b")]
    assert controller.draft is formal


def test_candidate_cards_keep_exact_width_and_baseline_sensitivity_evidence_and_region_membership() -> None:
    controller = _controller()
    preview = controller.preview(("sample-record",))

    cards = build_staged_candidate_cards(preview)

    first = cards[0]
    assert isinstance(first, StagedCandidateCard)
    assert first.candidate_id == "candidate-a"
    assert first.width_cm1 is None
    assert first.width_state == "unavailable"
    assert first.baseline_sensitive is True
    assert first.flags == ("width_unavailable", "baseline_sensitive")
    assert first.region_ids == ()

    selected = controller.select_regions(candidate_ids=("candidate-a",))
    selected_card = build_staged_candidate_cards(selected)[0]
    assert selected_card.region_ids == (selected.selected_regions[0].region_id,)


def test_region_selection_supports_candidate_selection_merging_and_manual_bounds() -> None:
    profile = _profile()
    profile = replace(profile, region_search=replace(profile.region_search, suggested_region_width_cm1=8.0))
    controller = _controller(profile=profile)
    controller.preview(("sample-record",))

    previous = controller.draft
    with pytest.raises(ValueError, match="non-empty"):
        controller.select_regions(
            merged_candidate_groups=((),),
        )
    assert controller.draft is previous
    assert controller.last_valid_draft is previous

    selected = controller.select_regions(
        candidate_ids=("candidate-a",),
        merged_candidate_groups=(("candidate-b", "candidate-c"),),
        manual_bounds=((2250.0, 2260.0),),
    )

    assert selected.lifecycle == "regions_selected"
    assert [region.candidate_ids for region in selected.selected_regions] == [
        ("candidate-a",),
        ("candidate-b", "candidate-c"),
        (),
    ]
    assert [region.selection_origin for region in selected.selected_regions] == [
        "automatic",
        "automatic",
        "manual",
    ]
    assert selected.selected_regions[-1].bounds_cm1 == (2250.0, 2260.0)


@pytest.mark.parametrize(
    ("selection", "expected_regions"),
    [
        ({"candidate_ids": ("candidate-a", "candidate-b")}, ("region-1", "region-2")),
        ({"candidate_ids": ("candidate-a",), "manual_bounds": ((2230.0, 2250.0),)},
         ("region-1", "region-2")),
        ({"manual_bounds": ((2200.0, 2220.0), (2220.0, 2240.0))},
         ("region-1", "region-2")),
    ],
)
def test_overlapping_replacement_regions_refuse_without_publication(selection, expected_regions) -> None:
    from sers_core.config import RegionSelectionConflict

    controller = _controller()
    controller.preview(("sample-record",))
    before = controller.draft
    with pytest.raises(RegionSelectionConflict) as error:
        controller.select_regions(**selection)
    assert error.value.reason_code == "overlap"
    assert error.value.region_ids == expected_regions
    assert controller.draft is before
    assert controller.draft.content_sha256 == before.content_sha256


def test_explicit_duplicate_precedes_overlap_and_manual_center_is_member() -> None:
    from sers_core.config import (
        RegionProposal, RegionSelectionConflict, assert_region_selection_allowed,
        region_candidate_membership,
    )

    candidates = _candidate_set(_profile()).candidates
    manual = SelectedRegion("manual", (2220.0, 2230.0), (), "manual", "test")
    assert region_candidate_membership((manual,), candidates)["candidate-a"] == ("manual",)
    assert region_candidate_membership((manual,), candidates)["candidate-b"] == ("manual",)
    proposed = SelectedRegion("new", (2225.0, 2245.0), ("candidate-b",), "automatic", "test")
    proposal = RegionProposal(kind="candidates", candidate_ids=("candidate-b",))
    with pytest.raises(RegionSelectionConflict) as error:
        assert_region_selection_allowed((manual,), (proposed,), candidates=candidates, proposal=proposal)
    assert error.value.reason_code == "duplicate"
    assert error.value.candidate_ids == ("candidate-b",)
    assert error.value.region_ids == ("manual",)
    assert error.value.proposal == proposal


def test_full_candidate_domain_controls_automatic_region_bounds() -> None:
    profile = _profile()
    candidate = PeakCandidate(
        candidate_id="candidate-full-domain",
        center_cm1=1800.0,
        prominence=12.0,
        width_cm1=4.0,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
    )
    candidates = CandidateSet(
        search_range_cm1=(1700.0, 2600.0),
        candidates=(candidate,),
        config=profile.discovery,
        record_ids=("record-a",),
    )
    controller = _controller(
        profile=profile,
        discover=lambda _records, _profile: candidates,
    )
    controller.preview(("record-a",))

    selected = controller.select_regions(
        candidate_ids=(candidate.candidate_id,)
    )
    region = selected.selected_regions[0]

    assert profile.region_search.search_range_cm1 == (2200.0, 2280.0)
    assert region.bounds_cm1 == (1780.0, 1820.0)
    assert region.bounds_cm1[0] <= candidate.center_cm1 <= region.bounds_cm1[1]


def test_manual_region_can_use_full_candidate_domain_outside_profile_range() -> None:
    profile = _profile()
    candidates = CandidateSet(
        search_range_cm1=(1700.0, 2600.0),
        candidates=(),
        config=profile.discovery,
        record_ids=("record-a",),
    )
    controller = _controller(
        profile=profile,
        discover=lambda _records, _profile: candidates,
    )
    controller.preview(("record-a",))

    selected = controller.select_regions(
        manual_bounds=((1720.0, 1760.0),)
    )

    assert selected.selected_regions[0].bounds_cm1 == (1720.0, 1760.0)


def test_plan_rejects_candidate_center_outside_referenced_region_bounds() -> None:
    profile = _profile()
    candidate = PeakCandidate(
        candidate_id="candidate-mismatched",
        center_cm1=1800.0,
        prominence=12.0,
        width_cm1=4.0,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
    )
    candidates = CandidateSet(
        search_range_cm1=(1700.0, 2600.0),
        candidates=(candidate,),
        config=profile.discovery,
        record_ids=("record-a",),
    )
    mismatched = SelectedRegion(
        region_id="region-mismatched",
        bounds_cm1=(2200.0, 2240.0),
        candidate_ids=(candidate.candidate_id,),
        selection_origin="automatic",
        rationale="Intentionally mismatched region fixture.",
    )

    with pytest.raises(ValueError, match="candidate center"):
        build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=(mismatched,),
            preprocessing_provenance=freeze_json_mapping({}),
        )




def test_warning_bearing_fitted_choice_is_selectable_without_finite_aicc() -> None:
    controller = _controller()
    controller.preview(("sample-record",))
    controller.select_regions(candidate_ids=("candidate-a",))
    assessed = controller.assess(("record-a", "record-b"))
    original = assessed.recommendations[0]
    warned = replace(original.assessments[1], eligible=True, fit_status="fit_success",
                     aicc=None, rejection_reasons=(), warning_codes=("aicc_undefined",))
    recommendation = replace(original, status="review_required_no_finite_aicc",
                             recommendation=None, warning_codes=("baseline_sensitive",),
                             assessments=(replace(original.assessments[0], aicc=None,
                                                  warning_codes=("aicc_undefined",)), warned))
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=assessed.acquisition_profile,
        candidates=assessed.candidates, selected_regions=assessed.selected_regions,
        recommendations=(recommendation,), preprocessing_provenance=assessed.preprocessing_provenance,
    )
    cards = build_staged_decision_cards(draft)
    assert cards[0].status == "review_required_no_finite_aicc"
    assert cards[0].recommendation is None
    assert cards[0].choices == tuple(item.choice for item in recommendation.assessments)
    assert cards[0].warning_codes == (("aicc_undefined",), ("aicc_undefined",))
    assert build_staged_assessment_cards(draft)[0].status == "review_required_no_finite_aicc"
    assert build_staged_assessment_cards(draft)[0].warning_codes == ("baseline_sensitive",)


def test_assessment_and_decision_cards_expose_peak_count_alternatives_and_reasoned_override() -> None:
    controller = _controller()
    controller.preview(("sample-record",))
    controller.select_regions(candidate_ids=("candidate-a",))
    assessed = controller.assess(("record-a", "record-b"))

    assessment_cards = build_staged_assessment_cards(assessed)
    decision_cards = build_staged_decision_cards(assessed)

    assert len(assessment_cards) == 1
    assert isinstance(assessment_cards[0], StagedAssessmentCard)
    assert [
        (assessment.choice.family, assessment.choice.component_count)
        for assessment in assessment_cards[0].assessments
    ] == [
        ("pseudo_voigt", 1),
        ("asymmetric_pseudo_voigt", 1),
    ]
    assert assessment_cards[0].sensitivity_reasons == ("baseline_sensitive",)
    assert assessment_cards[0].warning_codes == ()
    assert len(decision_cards) == 1
    assert isinstance(decision_cards[0], StagedDecisionCard)
    assert decision_cards[0].choices == (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
    )
    assert not hasattr(decision_cards[0], "eligible_choices")
    assert decision_cards[0].warning_codes == ((), ())

    override_choice = ModelChoice("asymmetric_pseudo_voigt", 1)
    with pytest.raises(ValueError, match="overrides require a reason"):
        controller.decide("region-1", override_choice)
    decided = controller.decide(
        "region-1",
        override_choice,
        override_reason="Prefer the eligible asymmetric global fit.",
    )
    decision = decided.partial_decisions[0]
    assert decision.choice == override_choice
    assert decision.origin == "analyst_override"
    assert decision.override_reason == "Prefer the eligible asymmetric global fit."


def test_controller_rejects_failed_model_choice() -> None:
    controller = _controller()
    controller.preview(("sample-record",))
    controller.select_regions(candidate_ids=("candidate-a",))
    controller.assess(("record-a", "record-b"))

    with pytest.raises(ValueError, match="fitted|assessment"):
        controller.decide("region-1", ModelChoice("pseudo_voigt", 2))


def test_assessment_table_ranks_models_and_exposes_decision_evidence_safely() -> None:
    recommended_choice = ModelChoice("pseudo_voigt", 1)
    alternate_choice = ModelChoice("asymmetric_pseudo_voigt", 1)
    rejected_choice = ModelChoice("asymmetric_pseudo_voigt", 2)
    recommended = replace(
        _assessment(
            recommended_choice,
            eligible=True,
            reduced_chi2=0.8,
            aicc=30.0,
            bic=31.0,
        ),
        residuals=(
            ResidualDiagnostics(
                mean_standardized=0.0,
                std_standardized=1.0,
                lag1_autocorrelation=0.03,
                max_abs_standardized=1.8,
                unresolved_peak_count=0,
                flags=("white_residuals",),
            ),
        ),
    )
    alternate = _assessment(
        alternate_choice,
        eligible=True,
        reduced_chi2=1.1,
        aicc=10.0,
        bic=11.0,
    )
    rejected = replace(
        _assessment(
            rejected_choice,
            eligible=False,
            reduced_chi2=0.5,
            aicc=5.0,
            bic=6.0,
        ),
        rejection_reasons=("covariance_condition",),
        residuals=(
            ResidualDiagnostics(
                mean_standardized=0.1,
                std_standardized=1.4,
                lag1_autocorrelation=0.42,
                max_abs_standardized=3.1,
                unresolved_peak_count=1,
                flags=("autocorrelated_residuals",),
            ),
        ),
    )
    card = StagedAssessmentCard(
        region_id="region-<unsafe>",
        status="recommended",
        recommendation=recommended_choice,
        assessments=(rejected, alternate, recommended),
        rationale="<script>unsafe()</script> lowest eligible reduced chi-square.",
        sensitivity_reasons=("baseline_sensitive",),
    )
    override = FinalRegionDecision(
        region_id=card.region_id,
        choice=recommended_choice,
        origin="analyst_override",
        override_reason="Observed asymmetric shoulder.",
        decided_by="test",
        decided_at="2026-08-29T00:00:00Z",
    )
    decision_card = StagedDecisionCard(
        region_id=card.region_id,
        status="recommended",
        recommendation=recommended_choice,
        choices=(recommended_choice,),
        warning_codes=((),),
        decision=override,
        override_reason=override.override_reason,
        rationale=card.rationale,
    )

    rendered = build_staged_assessment_table_html((card,), (decision_card,))

    assert '<table aria-label="Model comparison">' in rendered
    assert '<th scope="col">Reduced χ²</th>' in rendered
    assert '<th scope="col">AICc</th>' in rendered
    assert '<th scope="col">BIC</th>' in rendered
    assert rendered.index("pseudo-Voigt · 1 component") < rendered.index(
        "asymmetric pseudo-Voigt · 1 component"
    )
    assert rendered.index("asymmetric pseudo-Voigt · 1 component") < rendered.index(
        "asymmetric pseudo-Voigt · 2 components"
    )
    assert "Lowest AICc (not an approval)" in rendered
    assert "<strong>Confirmed model:</strong>" in rendered
    assert 'data-recommended="true"' in rendered
    assert 'data-recommended="false"' in rendered
    # Unknown codes stay visible as raw text rather than disappearing.
    assert "covariance_condition" in rendered
    assert "autocorrelated_residuals" in rendered
    assert "analyst_override" in rendered
    assert "Observed asymmetric shoulder." in rendered
    assert "region-&lt;unsafe&gt;" in rendered
    assert "<script>" not in rendered


def test_assessment_table_signal_reflects_aicc_bic_consensus_not_reduced_chi2() -> None:
    # Reproduces a real screen: the AICc/BIC winner was NOT the reduced-chi2
    # minimum, yet the table called it "Lowest eligible reduced chi-square".
    winner_choice = ModelChoice("pseudo_voigt", 3)
    lower_chi2_choice = ModelChoice("asymmetric_pseudo_voigt", 3)
    rejected_choice = ModelChoice("pseudo_voigt", 2)
    winner = replace(
        _assessment(
            winner_choice, eligible=True, reduced_chi2=0.0636, aicc=32.8951, bic=122.81
        ),
        residuals=(
            ResidualDiagnostics(
                mean_standardized=0.0,
                std_standardized=0.4,
                lag1_autocorrelation=0.5,
                max_abs_standardized=2.0,
                unresolved_peak_count=0,
                flags=("residual_lag1_autocorrelation", "residual_std"),
            ),
        ),
    )
    lower_chi2 = _assessment(
        lower_chi2_choice, eligible=True, reduced_chi2=0.0631, aicc=39.5001, bic=140.136
    )
    rejected = replace(
        _assessment(
            rejected_choice, eligible=False, reduced_chi2=42.1875, aicc=14632.4, bic=14693.2
        ),
        rejection_reasons=("multi_start_no_common_basin",),
    )
    card = StagedAssessmentCard(
        region_id="region-1",
        status="ambiguous",
        recommendation=winner_choice,
        assessments=(lower_chi2, rejected, winner),
        rationale="At least one eligible alternative has residual warnings.",
        sensitivity_reasons=(),
    )

    rendered = build_staged_assessment_table_html((card,))

    assert "Lowest AICc (not an approval)" in rendered
    assert '<th scope="col">ΔAICc</th>' in rendered
    # Recommended row first, then the other eligible row by AICc, rejected last.
    assert rendered.index("pseudo-Voigt · 3 components") < rendered.index(
        "asymmetric pseudo-Voigt · 3 components"
    )
    assert rendered.index("asymmetric pseudo-Voigt · 3 components") < rendered.index(
        "pseudo-Voigt · 2 components"
    )
    # The signal names the real criterion and its margins.
    assert 'data-recommended="true"' in rendered
    assert rendered.count('data-recommended="false"') == 2
    # Rejection reason is rendered from the catalogue, not as a raw code.
    assert "multi_start_no_common_basin" in rendered
    # Residual flags likewise.
    assert "residual_lag1_autocorrelation" in rendered
    assert "residual_std" in rendered


def test_f10_assessment_compacts_catalog_warnings_without_losing_reasons() -> None:
    from sers_core.workspace_ux import format_rejection_ko

    choice = ModelChoice("asymmetric_pseudo_voigt", 3)
    codes = (
        "active_parameter_bound",
        "covariance_unavailable",
        "multi_start_no_common_basin",
        "baseline_sensitive",
        "aicc_undefined",
        "residual_std",
        "unknown:<script>unsafe</script>",
    )
    assessment = replace(
        _assessment(choice, eligible=True),
        warning_codes=codes,
        rejection_reasons=("active_parameter_bound",),
        residuals=(
            ResidualDiagnostics(
                mean_standardized=0.0,
                std_standardized=1.0,
                lag1_autocorrelation=0.1,
                max_abs_standardized=2.0,
                unresolved_peak_count=0,
                flags=("white_residuals", "residual_std"),
            ),
        ),
    )
    card = StagedAssessmentCard(
        "region-<unsafe>", "recommended", choice, (assessment,),
        "raw:<rationale>", (), ("baseline_sensitive",),
    )
    rendered = build_staged_assessment_table_html((card,))
    root = ET.fromstring("<root>" + rendered + "</root>")
    row, = root.findall(".//tr[@data-recommended]")
    identity = row.find("th")
    warnings = row.find("td[@class='sers-assessment__warnings']")
    status = row.find("td[@class='sers-assessment__status-cell']")
    assert identity is not None and warnings is not None and status is not None
    assert identity.get("scope") == "row"
    assert identity.get("data-model-family") == choice.family
    assert identity.get("data-component-count") == str(choice.component_count)
    assert identity.find("span[@class='sers-assessment__model']") is not None
    assert status.get("data-fit-status") == "fit_success"
    assert status.find("details") is None
    assert int(warnings.get("data-warning-count")) == len(codes)
    categories = {
        item.get("data-warning-category"): int(item.get("data-warning-count"))
        for item in warnings.findall("span[@data-warning-category]")
    }
    assert categories == {
        "quality": 2, "numerical": 1, "data": 1,
        "structural": 1, "residual": 1, "unknown": 1,
    }
    fold = warnings.find("details")
    assert fold is not None and fold.find("summary") is not None
    reasons = {
        item.get("data-warning-code"): "".join(item.itertext())
        for item in fold.findall("ul/li")
    }
    assert set(reasons) == set(codes)
    for code in codes:
        assert format_rejection_ko(code).detail_ko in reasons[code]
    original = fold.find("pre")
    assert original is not None
    payload = json.loads(original.text)
    assert payload["warnings"] == list(codes)
    assert payload["rationale"] == card.rationale
    assert payload["recommendation_warnings"] == list(card.warning_codes)
    readable = "".join(
        "".join(item.itertext()) for item in warnings.findall("span")
    )
    assert all(code not in readable for code in codes)
    assert "<script>" not in rendered

    style = root.find("style")
    assert style is not None and style.text is not None
    rules = {}
    for selectors, declarations in re.findall(r"([^{}]+)\{([^{}]*)\}", style.text):
        properties = dict(
            declaration.strip().split(":", 1)
            for declaration in declarations.split(";") if declaration.strip()
        )
        for selector in selectors.split(","):
            rules[selector.strip()] = properties
    assert rules[".sers-assessment__model"]["white-space"] == "nowrap"
    assert rules[".sers-assessment__status-cell"]["white-space"] == "nowrap"
    assert rules[".sers-assessment__table"]["overflow-x"] == "auto"
    assert rules[".sers-assessment pre"]["white-space"] == "pre-wrap"
    assert rules[".sers-assessment pre"]["overflow-wrap"] == "anywhere"


def test_assessment_table_explains_unavailable_aicc_point_requirement() -> None:
    choice = ModelChoice("pseudo_voigt", 1)
    other_choice = ModelChoice("asymmetric_pseudo_voigt", 1)
    unavailable = replace(
        _assessment(choice, eligible=False),
        n_points=5,
        n_parameters=4,
        aicc=None,
        rejection_reasons=("aicc_undefined",),
    )
    other_failure = replace(
        _assessment(other_choice, eligible=False),
        aicc=None,
        rejection_reasons=("aicc_undefined",),
    )
    card = StagedAssessmentCard(
        region_id="region-small-roi",
        status="no_eligible_model",
        recommendation=None,
        assessments=(unavailable, other_failure),
        rationale="The region is too narrow for corrected model comparison.",
        sensitivity_reasons=(),
    )

    rendered = build_staged_assessment_table_html((card,))

    assert unavailable.n_points == 5
    assert unavailable.n_parameters + 2 == 6
    assert re.search(r"<td>not computable[^<]*(?<!\d)5(?!\d)[^<]*(?<!\d)6(?!\d)[^<]*</td>", rendered)
    assert ">not computable<" in rendered
    assert rendered.count('data-recommended="false"') == 2
    assert '<tr data-recommended="true"' not in rendered
    assert "aicc_undefined" in rendered


def test_assessment_table_keeps_the_korean_wording(korean_interface) -> None:
    from sers_core.rejection_catalog import CATEGORY_LABEL_KO

    recommended_choice = ModelChoice("pseudo_voigt", 1)
    small_choice = ModelChoice("asymmetric_pseudo_voigt", 2)
    recommended = _assessment(recommended_choice, eligible=True)
    small = replace(
        _assessment(small_choice, eligible=False),
        n_points=5, n_parameters=4, aicc=None, rejection_reasons=("aicc_undefined",),
    )
    card = StagedAssessmentCard(
        region_id="region-1",
        status="recommended",
        recommendation=recommended_choice,
        assessments=(small, recommended),
        rationale="fixture",
        sensitivity_reasons=("baseline_sensitive",),
    )

    rendered = build_staged_assessment_table_html((card,))

    assert '<table aria-label="모델 비교">' in rendered
    assert all(f'<th scope="col">{name}</th>' in rendered for name in
               ("모델", "축소 χ²", "AICc", "BIC", "ΔAICc", "경고", "상태"))
    assert "AICc 최저 (승인 아님)" in rendered
    assert "pseudo-Voigt · 1개 성분" in rendered
    assert "asymmetric pseudo-Voigt · 2개 성분" in rendered
    assert re.search(r"<td>계산 불가[^<]*ROI 5점, 최소 6점 필요</td>", rendered)
    assert f"{CATEGORY_LABEL_KO['data']} 1" in rendered
    assert "<strong>모델 확정 대기 중</strong>" in rendered


def test_asls_baseline_review_resets_evidence_to_a_new_needs_discovery_draft() -> None:
    controller = _controller(profile=_profile(method="asls"))

    assert controller.draft.lifecycle == "needs_baseline_review"
    reviewed = controller.review_baseline(method="endpoint")

    assert reviewed.lifecycle == "needs_discovery"
    assert reviewed.candidates is None
    assert reviewed.selected_regions == ()
    assert reviewed.recommendations == ()
    assert reviewed.partial_decisions == ()
    assert reviewed.acquisition_profile.discovery.baseline.method == "endpoint"
    assert reviewed.acquisition_profile.profile_id != "nir-cn-v1"


def test_basic_profile_source_and_advanced_override_create_distinct_immutable_drafts() -> None:
    basic = _controller(mode="basic")

    assert basic.profile_source_kind == "built_in"
    assert basic.draft.acquisition_profile.profile_id == "nir-cn-v1"

    advanced = basic.with_advanced_overrides({"minimum_width_cm1": 0.75})

    assert advanced.profile_source_kind == "ui_override"
    assert advanced.draft.lifecycle == "needs_discovery"
    assert advanced.draft is not basic.draft
    assert advanced.draft.acquisition_profile.profile_id.startswith("nir-cn-v1@")
    assert advanced.draft.acquisition_profile.discovery.minimum_width_cm1 == 0.75
    assert basic.draft.acquisition_profile.discovery.minimum_width_cm1 == 0.5


@pytest.mark.parametrize(
    "source_kind",
    ("built_in", "file", "workspace", "ui_override"),
)
def test_advanced_profile_source_kind_is_preserved_in_controller_and_provenance(
    source_kind: str,
) -> None:
    controller = build_staged_explorer_controller(
        mode="advanced",
        acquisition_profile=_profile(),
        profile_source_kind=source_kind,
        discover_candidates=lambda _records, profile: _candidate_set(profile),
        assess_regions=lambda _records, draft: tuple(
            _recommendation(
                region.region_id,
                selected_peak_count=len(region.candidate_ids),
            )
            for region in draft.selected_regions
        ),
    )

    assert controller.profile_source_kind == source_kind
    assert dict(controller.draft.preprocessing_provenance)["profile_source_kind"] == source_kind


@pytest.mark.parametrize(
    ("overrides", "field_name"),
    (
        ({"baseline": {"method": "endpoint"}}, "baseline"),
        (
            {
                "challengers": {
                    "enabled": True,
                    "methods": ("iarpls",),
                    "center_drift_cm1": 1.0,
                    "width_relative_drift": 0.25,
                    "count_mismatch_is_sensitive": True,
                }
            },
            "challenger",
        ),
    ),
)
def test_advanced_nested_baseline_and_challenger_overrides_are_typed_or_actionable(
    overrides: dict[str, object],
    field_name: str,
) -> None:
    controller = _controller()

    with pytest.raises(ValueError, match=field_name):
        controller.with_advanced_overrides(overrides)


def test_manual_regions_are_finite_and_limited_to_the_candidate_domain() -> None:
    controller = _controller()
    controller.preview(("sample-record",))

    selected = controller.select_regions(manual_bounds=((2205.0, 2210.0),))
    assert selected.selected_regions[0].bounds_cm1 == (2205.0, 2210.0)

    for bounds in ((0.0, 1.0), (float("nan"), 2220.0), (2220.0, float("inf"))):
        controller = _controller()
        controller.preview(("sample-record",))
        with pytest.raises(ValueError, match="Manual region bounds"):
            controller.select_regions(manual_bounds=(bounds,))


def test_scenarios_store_independent_immutable_drafts_and_resolved_replacements() -> None:
    controller = _controller()
    preview = controller.preview(("sample-record",))
    controller.select_regions(candidate_ids=("candidate-a",))
    controller.assess(("record-a", "record-b"))
    controller.decide("region-1", ModelChoice("pseudo_voigt", 1))
    resolved = controller.promote()

    left = build_staged_scenario_plan("left", preview)
    right = build_staged_scenario_plan("right", preview)
    replaced_left = left.with_plan(resolved)

    assert isinstance(left, StagedExplorerScenario)
    assert isinstance(right, StagedExplorerScenario)
    assert left is not right
    assert left.analysis_plan is preview
    assert right.analysis_plan is preview
    assert replaced_left is not left
    assert replaced_left.analysis_plan is resolved
    assert right.analysis_plan is preview


def test_workspace_v3_restore_validates_plan_hash_and_marks_workspace_profile_source() -> None:
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=_profile(),
        preprocessing_provenance=freeze_json_mapping({"normalization": "none"}),
    )
    payload = workspace_state_to_dict(
        ExplorerWorkspaceState(name="staged explorer", setting_source="saved staged workspace"),
        draft,
    )

    restored = restore_staged_explorer_workspace(payload)

    assert restored.workspace_state.name == "staged explorer"
    assert restored.analysis_plan == draft
    assert restored.profile_source_kind == "workspace"

    tampered = {
        **payload,
        "analysis_plan": {**payload["analysis_plan"], "content_sha256": "0" * 64},
    }
    with pytest.raises(ValueError, match="content_sha256"):
        restore_staged_explorer_workspace(tampered)


def test_explorer_fresh_profile_provenance_defaults_to_native_intensity() -> None:
    controller = _controller()
    preview = controller.preview(("sample-record",))

    provenance = dict(preview.preprocessing_provenance)
    despike = dict(provenance["despike"])

    assert provenance["normalization"] == "none"
    assert despike["enabled"] is True
    assert despike["threshold"] == 8.0
    assert despike["max_passes"] == 3
    assert despike["max_width_cm1"] == 2.0


def test_explorer_preserves_executed_full_range_policy_from_saved_profile() -> None:
    import numpy as np

    from sers_core.pipeline import run_analysis_on_records
    from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict

    profile = _profile(method="endpoint")
    profile = replace(profile, discovery=replace(profile.discovery, smoothing_window_cm1=12.0))
    pipeline_drafts: list[AnalysisPlanDraft] = []
    x = np.linspace(2200.0, 2280.0, 321)
    records = [
        SpectralRecord(
            filepath=record_id,
            datetime=None,
            voltage=float(index),
            suffix=index,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x.copy(),
            intensities=10.0 + 0.02 * (x - x[0])
            + 20.0 * np.exp(-0.5 * ((x - 2230.0) / 3.0) ** 2),
            metadata={},
        )
        for index, record_id in enumerate(("record-a", "record-b"))
    ]

    def discover(paths: tuple[str, ...], active_profile: AcquisitionProfile) -> AnalysisPlanDraft:
        result = run_analysis_on_records(
            records,
            _analysis_config(
                paths[0], active_profile, source_kind=controller.profile_source_kind,
                provenance=controller.draft.preprocessing_provenance,
            ),
            controller.draft,
        )
        assert result.draft is not None
        pipeline_drafts.append(result.draft)
        return result.draft

    controller = _controller(profile=profile, discover=discover)
    preview = controller.preview(tuple(record.filepath for record in records))
    assert preview.candidates is not None and preview.candidates.candidates
    selected = controller.select_regions(candidate_ids=(preview.candidates.candidates[0].candidate_id,))
    payload = analysis_plan_to_dict(selected)
    restored = analysis_plan_from_dict(payload)
    assessed = controller.assess(tuple(record.filepath for record in records))

    assert restored == selected
    assert restored.preprocessing_provenance == preview.preprocessing_provenance
    pipeline_provenance = analysis_plan_to_dict(pipeline_drafts[0])["preprocessing_provenance"]
    expected_execution = pipeline_provenance["discovery_execution"]
    assert all(record["despike"]["rejection_reasons"] == {}
               for record in expected_execution["primary_records"])
    for stage in (preview, selected, restored, assessed):
        stage_provenance = analysis_plan_to_dict(stage)["preprocessing_provenance"]
        assert stage_provenance["discovery_execution"] == expected_execution
        for key in ("schema", "processing_order", "normalization", "despike", "endpoint_leveling", "fitting"):
            assert stage_provenance[key] == pipeline_provenance[key]
    assessed_provenance = analysis_plan_to_dict(assessed)["preprocessing_provenance"]
    assert assessed_provenance["explorer_stage"] == "formal_assessment"
    assert assessed_provenance["provisional"] is False
    provenance = payload["preprocessing_provenance"]
    assert provenance["explorer_stage"] == "preview"
    assert provenance["provisional"] is True
    assert provenance["despike"]["enabled"] is True
    execution = provenance["discovery_execution"]
    assert execution["signal_policy"] == "full_range_despike_endpoint_level_then_background/v2"
    assert execution["normalization"] == "none"
    assert len(execution["primary_records"]) == 2
    for record in execution["primary_records"]:
        assert record["despike"]["enabled"] is True
        assert record["endpoint_leveling"]["enabled"] is True
        assert record["smoothing"]["requested_window_cm1"] == 12.0
        assert record["smoothing"]["applied"] is False


def test_explorer_analysis_config_falls_back_to_native_intensity_without_provenance() -> None:
    config = _analysis_config(
        "/workspace",
        _profile(),
        source_kind="built_in",
        provenance=(),
    )

    assert config.spectrum_normalization == "none"
    assert config.despike_enabled is True
    assert config.despike_threshold == 8.0
    assert config.despike_max_passes == 3
    assert config.despike_max_width_cm1 == 2.0


def test_cancellation_keeps_last_valid_draft_and_publishes_no_partial_resolution_or_result() -> None:
    def cancel_assessment(_records: tuple[str, ...], _draft: AnalysisPlanDraft) -> tuple[ComponentRecommendation, ...]:
        raise CancelledError("assessment cancelled")

    controller = _controller(assess=cancel_assessment)
    controller.preview(("sample-record",))
    selected = controller.select_regions(candidate_ids=("candidate-a",))

    with pytest.raises(CancelledError, match="assessment cancelled"):
        controller.assess(("record-a", "record-b"))

    assert controller.draft is selected
    assert controller.resolved_plan is None
    assert controller.result is None


def test_explorer_default_draft_provenance_reaches_real_pipeline() -> None:
    from datetime import datetime
    from unittest.mock import patch

    import numpy as np

    from sers_core.config import AnalysisConfig, acquisition_profile_sha256
    from sers_core.pipeline import run_analysis_on_records

    controller = _controller(mode="basic")
    profile = controller.draft.acquisition_profile
    config = AnalysisConfig(
        base_dir="/explorer",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind=controller.profile_source_kind,
        profile_base_id=profile.profile_id.split("@", 1)[0],
    )
    x = np.linspace(2200.0, 2280.0, 81)
    records = [
        SpectralRecord(
            filepath=record_id,
            datetime=datetime(2026, 1, 1),
            voltage=float(index),
            suffix=index,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x.copy(),
            intensities=np.linspace(1.0, 2.0, x.size),
            metadata={},
        )
        for index, record_id in enumerate(("record-a", "record-b"))
    ]

    with patch(
        "sers_core.pipeline.discover_peak_candidates_from_background",
        autospec=True,
        return_value=_candidate_set(profile),
    ):
        result = run_analysis_on_records(records, config, controller.draft)

    assert result.draft is not None
    assert result.draft.lifecycle == "discovered"


def test_explorer_basic_reset_discards_derived_advanced_profile() -> None:
    advanced = _controller(mode="advanced").with_advanced_overrides(
        {"minimum_width_cm1": 0.75}
    )

    basic = build_staged_explorer_controller(
        mode="basic",
        acquisition_profile=advanced.draft.acquisition_profile,
        discover_candidates=lambda _records, profile: _candidate_set(profile),
        assess_regions=lambda _records, _draft: (),
    )

    assert basic.profile_source_kind == "built_in"
    assert basic.draft.acquisition_profile == built_in_acquisition_profile()
    assert basic.draft.lifecycle == "needs_discovery"


def test_explorer_source_change_invalidates_draft_and_resolved_plan() -> None:
    controller = _controller()
    controller.preview(("source-a",))
    controller.select_regions(candidate_ids=("candidate-a",))
    assessed = controller.assess(("source-a",))
    recommendation = assessed.recommendations[0]
    assert recommendation.recommendation is not None
    controller.decide(
        recommendation.region_id,
        recommendation.recommendation,
    )
    controller.promote()

    replacement = controller.invalidate_for_source_change(("source-b",))

    assert replacement.lifecycle == "needs_discovery"
    assert replacement.candidates is None
    assert controller.resolved_plan is None
    assert controller.result is None


def test_public_explorer_advanced_controls_apply_profile_override() -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui
    from sers_core.types import (
        MANDATORY_GALLERY_FIGURE_NAMES,
        OPTIONAL_GALLERY_FIGURE_NAMES,
    )

    app = build_explorer_gui("/explorer")
    pending = list(app.children)
    descendants = []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))

    mode = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Dropdown) and widget.description == "Mode"
    )
    override = next(
        (
            widget
            for widget in descendants
            if isinstance(widget, (widgets.Text, widgets.Textarea))
            and "override" in widget.description.casefold()
        ),
        None,
    )
    apply = next(
        (
            widget
            for widget in descendants
            if isinstance(widget, widgets.Button)
            and "apply" in widget.description.casefold()
            and "advanced" in widget.description.casefold()
        ),
        None,
    )
    profile = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.HTML) and "Profile:" in widget.value
    )

    assert override is not None
    assert apply is not None
    mode.value = "advanced"
    override.value = '{"minimum_width_cm1": 0.75}'
    apply.click()

    assert "ui_override" in profile.value
    assert "nir-cn-v1@" in profile.value


def test_public_explorer_escapes_dynamic_profile_label(monkeypatch) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign

    malicious_id = '<img src=x onerror="alert(1)">'
    malicious_profile = replace(
        built_in_acquisition_profile("nir-cn-v1"),
        profile_id=malicious_id,
    )

    monkeypatch.setattr(
        explorer_redesign,
        "built_in_acquisition_profile",
        lambda *_args, **_kwargs: malicious_profile,
    )

    app = explorer_redesign.build_explorer_gui("/explorer")
    profile = next(
        widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.HTML) and "Profile:" in widget.value
    )

    assert malicious_id not in profile.value
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in profile.value


def test_public_explorer_surfaces_complete_promotion_value_error(
    monkeypatch,
    capsys,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    def records_for_sources(paths: tuple[str, ...], *, cancel_check=None) -> list[SpectralRecord]:
        if cancel_check is not None:
            cancel_check()
        return [_spectral_record(paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        if plan is None or (
            isinstance(plan, AnalysisPlanDraft)
            and plan.lifecycle == "needs_discovery"
        ):
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance={},
            ), plan=None, region_results=(), diagnostics={})
        return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates,
            suggested_regions=plan.suggested_regions,
            selected_regions=plan.selected_regions,
            recommendations=(
                _recommendation(
                    plan.selected_regions[0].region_id,
                    selected_peak_count=len(
                        plan.selected_regions[0].candidate_ids
                    ),
                ),
            ),
            preprocessing_provenance=plan.preprocessing_provenance,
        ), plan=None, region_results=(), diagnostics={})

    def broken_promote(self):
        raise ValueError("resolved plan failed validation")

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    monkeypatch.setattr(
        explorer_redesign.StagedExplorerController,
        "promote",
        broken_promote,
    )

    app = explorer_redesign.build_explorer_gui("source-a")
    descendants = _widget_descendants(app)
    candidates = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.SelectMultiple)
        and widget.description == "Candidates"
    )
    region = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Dropdown) and widget.description == "Region"
    )
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    select = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Select regions"
    )
    assess = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Assess models"
    )
    decide = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Save decision"
    )
    run = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Run final analysis"
    )

    preview.click()
    candidates.value = ("candidate-a",)
    select.click()
    assess.click()
    region.value = "region-1"
    decide.click()

    captured = capsys.readouterr()
    assert "ERROR: resolved plan failed validation" in captured.out + captured.err
    assert run.disabled


def test_public_explorer_publishes_final_result_without_eager_figures(monkeypatch) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline, plotting

    published = []

    def records_for_sources(paths: tuple[str, ...], *, cancel_check=None) -> list[SpectralRecord]:
        if cancel_check is not None:
            cancel_check()
        return [_spectral_record(paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        if isinstance(plan, ResolvedAnalysisPlan):
            return AnalysisResult(
                records=_records,
                raw_records=_records,
                draft=None,
                plan=plan,
                region_results=_final_region_results(plan),
                diagnostics={},
            )
        if plan is None or (
            isinstance(plan, AnalysisPlanDraft)
            and plan.lifecycle == "needs_discovery"
        ):
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance={},
            ), plan=None, region_results=(), diagnostics={})
        return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates,
            suggested_regions=plan.suggested_regions,
            selected_regions=plan.selected_regions,
            recommendations=(
                _recommendation(
                    plan.selected_regions[0].region_id,
                    selected_peak_count=len(
                        plan.selected_regions[0].candidate_ids
                    ),
                ),
            ),
            preprocessing_provenance=plan.preprocessing_provenance,
        ), plan=None, region_results=(), diagnostics={})

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    def build_gallery(_result, **_kwargs):
        raise AssertionError("Notebook final publication must not build every figure.")

    monkeypatch.setattr(plotting, "build_analysis_gallery_result", build_gallery)
    monkeypatch.setattr(
        explorer_redesign._NotebookResultGallery,
        "set_result",
        lambda _gallery, result: published.append(result),
    )

    app = explorer_redesign.build_explorer_gui("source-a")
    descendants = _widget_descendants(app)
    candidates = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.SelectMultiple)
        and widget.description == "Candidates"
    )
    region = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Dropdown) and widget.description == "Region"
    )
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    select = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Select regions"
    )
    assess = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Assess models"
    )
    decide = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Save decision"
    )
    run = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Run final analysis"
    )

    preview.click()
    app.manual_qa_wait_idle()
    candidates.value = ("candidate-a",)
    select.click()
    assess.click()
    app.manual_qa_wait_idle()
    region.value = "region-1"
    decide.click()
    run.click()
    app.manual_qa_wait_idle()

    assert len(published) == 1
    assert published[0].plan.final_decisions[0].origin == "analyst_accept"
    assert getattr(published[0], "gallery_result", None) is None
    app.close()


def test_public_explorer_final_cancellation_uses_cancelled_path(
    monkeypatch,
    capsys,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign

    calls: list[object] = []

    def records_for_sources(_sources, **_kwargs):
        return (_spectral_record(_sources[0]),)

    def run_pipeline(_records, config, plan, **_kwargs):
        if plan is None or plan.lifecycle == "needs_discovery":
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance={},
            ),
            plan=None,
            region_results=[],
            diagnostics={},)
        if (
            isinstance(plan, AnalysisPlanDraft)
            and plan.lifecycle == "regions_selected"
        ):
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates,
                suggested_regions=plan.suggested_regions,
                selected_regions=plan.selected_regions,
                recommendations=(
                    _recommendation(
                        plan.selected_regions[0].region_id,
                        selected_peak_count=len(
                            plan.selected_regions[0].candidate_ids
                        ),
                    ),
                ),
                preprocessing_provenance=plan.preprocessing_provenance,
            ),
            plan=None,
            region_results=[],
            diagnostics={},)
        calls.append(plan)
        raise CancelledError("final worker cancelled")

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", run_pipeline)

    app = explorer_redesign.build_explorer_gui("source-a")
    descendants = _widget_descendants(app)
    candidates = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.SelectMultiple)
        and widget.description == "Candidates"
    )
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    select = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Select regions"
    )
    assess = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Assess models"
    )
    run = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Run final analysis"
    )

    preview.click()
    app.manual_qa_wait_idle()
    candidates.value = ("candidate-a",)
    select.click()
    assess.click()
    app.manual_qa_wait_idle()
    assert app.manual_qa_snapshot()["draft_lifecycle"] == "assessed"
    region = _explorer_control(app, widgets.Dropdown, "Region")
    region.value = "region-1"
    assert run.disabled
    decide = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Save decision"
    )
    assert not decide.disabled
    decide.click()
    assert not run.disabled

    run.click()
    app.manual_qa_wait_idle()

    captured = capsys.readouterr()
    assert "Cancelled staged operation." in captured.out + captured.err
    assert "ERROR: Final analysis gallery generation failed." not in captured.out + captured.err
    assert len(calls) == 1
    assert calls[0].final_decisions[0].origin == "analyst_accept"
    app.close()


def test_public_explorer_multi_peak_group_removes_members_and_assesses_one_joint_region(
    monkeypatch,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign

    assessed_plans: list[AnalysisPlanDraft] = []

    def records_for_sources(_sources, **_kwargs):
        return (_spectral_record(_sources[0]),)

    def run_pipeline(_records, config, plan, **_kwargs):
        if plan is None or plan.lifecycle == "needs_discovery":
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance={},
            ),
            plan=None,
            region_results=[],
            diagnostics={},)
        if isinstance(plan, AnalysisPlanDraft) and plan.lifecycle == "regions_selected":
            assessed_plans.append(plan)
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates,
                suggested_regions=plan.suggested_regions,
                selected_regions=plan.selected_regions,
                recommendations=tuple(
                    _recommendation(
                        region.region_id,
                        selected_peak_count=len(region.candidate_ids),
                    )
                    for region in plan.selected_regions
                ),
                preprocessing_provenance=plan.preprocessing_provenance,
            ),
            plan=None,
            region_results=[],
            diagnostics={},)
        raise AssertionError(f"Unexpected plan lifecycle: {plan!r}")

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", run_pipeline)

    app = explorer_redesign.build_explorer_gui("source-a")
    descendants = _widget_descendants(app)
    candidates = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.SelectMultiple)
        and widget.description == "Candidates"
    )
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    merge = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Merge as multi-peak group"
    )
    select = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Select regions"
    )
    assess = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Assess models"
    )

    preview.click()
    candidates.value = ("candidate-b", "candidate-c")
    merge.click()

    available_ids = tuple(value for _label, value in candidates.options)
    assert available_ids == ("candidate-a",)
    assert candidates.value == ()

    select.click()
    assess.click()

    assert len(assessed_plans) == 1
    assert [region.candidate_ids for region in assessed_plans[0].selected_regions] == [
        ("candidate-b", "candidate-c")
    ]


def test_public_explorer_fit_failure_requires_new_region_not_widen_or_refit(monkeypatch) -> None:
    from threading import Event

    import ipywidgets as widgets
    from sers_core import explorer_redesign

    preview_ready = Event()
    assessed_ready = Event()
    assessed_bounds: list[tuple[float, float]] = []

    def records_for_sources(_sources, **_kwargs):
        return (_spectral_record(_sources[0]),)

    def run_pipeline(_records, config, plan, **_kwargs):
        if plan is None or plan.lifecycle == "needs_discovery":
            discovered = build_analysis_plan_draft(
                lifecycle="discovered", acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance={},
            )
            preview_ready.set()
            return AnalysisResult(_records, _records, discovered, None, (), {})
        assert plan.lifecycle == "regions_selected"
        region = plan.selected_regions[0]
        assessed_bounds.append(region.bounds_cm1)
        recommendation = _recommendation(region.region_id, selected_peak_count=len(region.candidate_ids))
        recommendation = replace(
            recommendation, status="fit_failed", recommendation=None,
            assessments=tuple(replace(assessment, fit_status="fit_failed", eligible=False,
                                      aicc=None, rejection_reasons=())
                              for assessment in recommendation.assessments),
        )
        assessed = build_analysis_plan_draft(
            lifecycle="assessed", acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates, selected_regions=plan.selected_regions,
            recommendations=(recommendation,), preprocessing_provenance=plan.preprocessing_provenance,
        )
        assessed_ready.set()
        return AnalysisResult(_records, _records, assessed, None, (), {})

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", run_pipeline)
    app = explorer_redesign.build_explorer_gui("source-a")
    descendants = _widget_descendants(app)
    assert not any(isinstance(item, widgets.Button) and
                   ("Widen" in item.description or "Refit" in item.description)
                   for item in descendants)
    candidates = _explorer_control(app, widgets.SelectMultiple, "Candidates")
    _explorer_control(app, widgets.Button, "Discover candidates").click()
    assert preview_ready.wait(5)
    app.manual_qa_wait_idle()
    candidates.value = ("candidate-b",)
    _explorer_control(app, widgets.Button, "Select regions").click()
    _explorer_control(app, widgets.Button, "Assess models").click()
    assert assessed_ready.wait(5)
    app.manual_qa_wait_idle()
    assert assessed_bounds == [(2210.0, 2250.0)]
    assert not any(isinstance(item, widgets.Button) and
                   ("Widen" in item.description or "Refit" in item.description)
                   for item in _widget_descendants(app))
    app.close()


@pytest.mark.parametrize("center_cm1,bounds_cm1", [
    (2220.0, (2200.0, 2240.0)), (2260.0, (2240.0, 2280.0)),
])
def test_public_explorer_has_no_widen_action_at_region_boundary(
    center_cm1: float, bounds_cm1: tuple[float, float],
) -> None:
    import json
    import ipywidgets as widgets
    from sers_core import explorer_redesign

    profile = _profile()
    template = _candidate_set(profile).candidates[0]
    candidate = replace(template, center_cm1=center_cm1,
                        observations=(replace(template.observations[0], center_cm1=center_cm1,
                                              left_base_cm1=center_cm1 - 2,
                                              right_base_cm1=center_cm1 + 2),))
    region = SelectedRegion("region-1", bounds_cm1, (candidate.candidate_id,),
                            "automatic", "Boundary fixture region.")
    recommendation = _recommendation(region.region_id)
    recommendation = replace(
        recommendation, status="fit_failed", recommendation=None,
        assessments=tuple(replace(item, eligible=False, fit_status="fit_failed",
                                  aicc=None, rejection_reasons=())
                          for item in recommendation.assessments),
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile,
        candidates=replace(_candidate_set(profile), candidates=(candidate,)),
        selected_regions=(region,), recommendations=(recommendation,),
    )
    payload = workspace_state_to_dict(ExplorerWorkspaceState(name="boundary state"), draft)
    app = explorer_redesign.build_explorer_gui("/boundary")
    _explorer_control(app, widgets.Textarea, "Workspace payload").value = json.dumps(payload)
    _explorer_control(app, widgets.Button, "Restore workspace").click()
    assert not any(isinstance(item, widgets.Button) and "Widen" in item.description
                   for item in _widget_descendants(app))
    app.close()


def test_public_explorer_model_checks_reset_per_region_and_save_without_reason(
    monkeypatch,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign

    profile = _profile()
    monkeypatch.setattr(
        explorer_redesign, "built_in_acquisition_profile",
        lambda *_: replace(profile, region_search=replace(profile.region_search, suggested_region_width_cm1=8.0)),
    )
    final_plans: list[object] = []
    first_choice = ModelChoice("pseudo_voigt", 1)
    second_choice = ModelChoice("asymmetric_pseudo_voigt", 1)

    def records_for_sources(_sources, **_kwargs):
        return (_spectral_record(_sources[0]),)

    def run_pipeline(_records, config, plan, **_kwargs):
        if plan is None or plan.lifecycle == "needs_discovery":
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance={},
            ),
            plan=None,
            region_results=[],
            diagnostics={},)
        if isinstance(plan, AnalysisPlanDraft) and plan.lifecycle == "regions_selected":
            recommendations = tuple(
                replace(
                    _recommendation(
                        region.region_id,
                        selected_peak_count=len(region.candidate_ids),
                    ),
                    recommendation=first_choice if index == 0 else second_choice,
                    assessments=tuple(replace(item, aicc=(
                        19.0 if index == 1 and item.choice == second_choice else
                        21.0 if index == 1 else item.aicc
                    )) for item in _recommendation(
                        region.region_id, selected_peak_count=len(region.candidate_ids)
                    ).assessments),
                )
                for index, region in enumerate(plan.selected_regions)
            )
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates,
                suggested_regions=plan.suggested_regions,
                selected_regions=plan.selected_regions,
                recommendations=recommendations,
                preprocessing_provenance=plan.preprocessing_provenance,
            ),
            plan=None,
            region_results=[],
            diagnostics={},)
        final_plans.append(plan)
        return AnalysisResult(
            records=_records,
            raw_records=_records,
            draft=None,
            plan=plan,
            region_results=_final_region_results(plan),
            diagnostics={},
        )

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", run_pipeline)

    app = explorer_redesign.build_explorer_gui("source-a")
    descendants = _widget_descendants(app)
    candidates = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.SelectMultiple)
        and widget.description == "Candidates"
    )
    region = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Dropdown) and widget.description == "Region"
    )
    buttons = {
        widget.description: widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
    }

    buttons["Discover candidates"].click()
    app.manual_qa_wait_idle()
    candidates.value = ("candidate-a", "candidate-b")
    buttons["Select regions"].click()
    buttons["Assess models"].click()
    app.manual_qa_wait_idle()

    region_values = tuple(value for _label, value in region.options)
    assert len(region_values) == 2
    first_checks = {
        widget.description: widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.Checkbox) and " / " in widget.description
    }
    assert len(first_checks) == 2
    assert first_checks["pseudo voigt / single peak"].value is True

    region.value = region_values[1]
    second_checks = {
        widget.description: widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.Checkbox) and " / " in widget.description
    }
    assert second_checks["asymmetric pseudo voigt / single peak"].value is True
    selected = second_checks["asymmetric pseudo voigt / single peak"]
    selected.value = False
    assert selected.value is True

    second_checks["pseudo voigt / single peak"].value = True
    assert sum(bool(widget.value) for widget in second_checks.values()) == 1
    reason = next(
        widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.Textarea)
        and "reason" in widget.description.casefold()
    )
    reason.value = "Prefer the alternate eligible global fit."
    buttons["Save decision"].click()

    region.value = region_values[0]
    first_region_checks = {
        widget.description: widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.Checkbox) and " / " in widget.description
    }
    assert first_region_checks["pseudo voigt / single peak"].value is True
    buttons["Save decision"].click()
    buttons["Run final analysis"].click()
    app.manual_qa_wait_idle()

    assert len(final_plans) == 1
    decisions = {
        decision.region_id: decision for decision in final_plans[0].final_decisions
    }
    second_decision = decisions[region_values[1]]
    assert second_decision.choice == first_choice
    assert second_decision.origin == "analyst_override"
    assert second_decision.override_reason == "Prefer the alternate eligible global fit."


def test_public_explorer_closes_uvvis_figure_before_displaying_png(monkeypatch) -> None:
    import ipywidgets as widgets
    from matplotlib import pyplot as plt

    from sers_core import explorer_redesign, uvvis

    figure = plt.figure()
    events: list[tuple[str, object]] = []

    monkeypatch.setattr(uvvis, "iter_uvvis_filepaths", lambda _path: ("sample.csv",))
    monkeypatch.setattr(uvvis, "load_uvvis_record", lambda _path: object())
    monkeypatch.setattr(uvvis, "plot_uvvis_summary", lambda _records: figure)
    monkeypatch.setattr(
        "IPython.display.display",
        lambda displayed: events.append(("display", displayed)),
    )
    monkeypatch.setattr(
        plt,
        "close",
        lambda closed: events.append(("close", closed)),
    )

    app = explorer_redesign.build_explorer_gui("source-a")
    descendants = _widget_descendants(app)
    modality = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Dropdown) and widget.description == "Type"
    )
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )

    modality.value = "uvvis"
    preview.click()
    app.manual_qa_wait_idle()

    assert events[0] == ("close", figure)
    assert events[1][0] == "display"
    assert events[1][1].data.startswith(b"\x89PNG\r\n\x1a\n")
    assert figure.axes == []
    app.close()


def test_public_explorer_uvvis_preview_uses_notebook_loop_and_closes_stale_figure(
    monkeypatch,
) -> None:
    import ipywidgets as widgets
    from matplotlib import pyplot as plt
    import threading

    from sers_core import explorer_redesign, uvvis

    figure = plt.figure()
    events: list[tuple[str, object]] = []
    scheduled: list[tuple[float, object]] = []
    scheduled_ready = threading.Condition()
    release = threading.Event()

    class FakeLoop:
        def call_later(self, delay, callback):
            with scheduled_ready:
                scheduled.append((delay, callback))
                scheduled_ready.notify_all()

    class FakeKernel:
        io_loop = FakeLoop()

    class FakeIPython:
        kernel = FakeKernel()

    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: FakeIPython())

    def fail_timer(*_args, **_kwargs):
        raise AssertionError("timer fallback used")

    monkeypatch.setattr(explorer_redesign.threading, "Timer", fail_timer)
    monkeypatch.setattr(uvvis, "iter_uvvis_filepaths", lambda _path: ("sample.csv",))
    monkeypatch.setattr(uvvis, "load_uvvis_record", lambda _path: object())
    def plot_uvvis_summary(_records):
        release.wait(1)
        return figure

    monkeypatch.setattr(uvvis, "plot_uvvis_summary", plot_uvvis_summary)
    monkeypatch.setattr(
        "IPython.display.display",
        lambda displayed: events.append(("display", displayed)),
    )
    monkeypatch.setattr(
        plt,
        "close",
        lambda closed: events.append(("close", closed)),
    )

    app = explorer_redesign.build_explorer_gui("source-a")
    modality = _explorer_control(app, widgets.Dropdown, "Type")
    preview = _explorer_control(app, widgets.Button, "Discover candidates")
    source = _explorer_control(app, widgets.Text, "Source")

    modality.value = "uvvis"
    preview.click()
    assert scheduled
    source.value = "source-b"
    release.set()
    while not events:
        with scheduled_ready:
            assert scheduled_ready.wait_for(lambda: bool(scheduled), timeout=5)
            _delay, callback = scheduled.pop(0)
        callback()

    assert events == [("close", figure)]


def test_public_explorer_source_edit_invalidates_and_final_run_uses_current_source(
    monkeypatch,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline, plotting

    preview_sources: list[tuple[str, ...]] = []
    assessment_calls: list[bool] = []
    final_run_sources: list[tuple[str, ...]] = []

    def records_for_sources(
        paths: tuple[str, ...],
        *,
        cancel_check=None,
    ) -> list[SpectralRecord]:
        if cancel_check is not None:
            cancel_check()
        return [_spectral_record(paths[0])]

    def run_pipeline(_records, config, plan=None, **kwargs):
        source_paths = tuple(record.filepath for record in _records)
        if isinstance(plan, ResolvedAnalysisPlan):
            final_run_sources.append(source_paths)
            return AnalysisResult(
                records=_records,
                raw_records=_records,
                draft=None,
                plan=plan,
                region_results=_final_region_results(plan),
                diagnostics={},
            )
        if plan is None or plan.lifecycle == "needs_discovery":
            preview_sources.append(source_paths)
            profile = config.acquisition_profile
            discovered = build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=profile,
                candidates=_candidate_set(profile),
                preprocessing_provenance=(
                    {} if plan is None else plan.preprocessing_provenance
                ),
            )
            return AnalysisResult(records=_records, raw_records=_records, draft=discovered, plan=None, region_results=(), diagnostics={})
        assert plan.lifecycle == "regions_selected"
        assessment_calls.append(kwargs.get("assessment_only") is True)
        recommendation = _recommendation(
            plan.selected_regions[0].region_id,
            selected_peak_count=len(plan.selected_regions[0].candidate_ids),
        )
        assessed = build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates,
            suggested_regions=plan.suggested_regions,
            selected_regions=plan.selected_regions,
            recommendations=(recommendation,),
            preprocessing_provenance=plan.preprocessing_provenance,
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=assessed, plan=None, region_results=(), diagnostics={})

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    monkeypatch.setattr(
        plotting,
        "build_staged_fit_overlay_figures",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        plotting,
        "build_staged_center_voltage_figures",
        lambda *_args, **_kwargs: {},
    )

    app = explorer_redesign.build_explorer_gui("source-a")
    pending = list(app.children)
    descendants = []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))

    source = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Text) and widget.description == "Source"
    )
    candidates = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.SelectMultiple) and widget.description == "Candidates"
    )
    region = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Dropdown) and widget.description == "Region"
    )
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    select = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Select regions"
    )
    assess = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Assess models"
    )
    decide = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button) and widget.description == "Save decision"
    )
    run = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Run final analysis"
    )

    preview.click()
    assert preview_sources == [("source-a",)]
    candidates.value = ("candidate-a",)
    select.click()
    assess.click()
    region.value = "region-1"
    decide.click()
    assert not run.disabled

    source.value = "source-b"
    assert run.disabled

    preview.click()
    candidates.value = ("candidate-a",)
    select.click()
    assess.click()
    region.value = "region-1"
    decide.click()
    run.click()

    assert preview_sources == [("source-a",), ("source-b",)]
    assert assessment_calls == [True, True]
    assert final_run_sources == [("source-b",)]


def test_public_explorer_resets_model_checkboxes_to_the_current_region(
    monkeypatch,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    profile = _profile()
    monkeypatch.setattr(
        explorer_redesign, "built_in_acquisition_profile",
        lambda *_: replace(profile, region_search=replace(profile.region_search, suggested_region_width_cm1=8.0)),
    )
    first_alternative: ModelChoice | None = None
    second_region_choice: ModelChoice | None = None

    def records_for_sources(_paths, *, cancel_check=None):
        if cancel_check is not None:
            cancel_check()
        return [_spectral_record(_paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        nonlocal first_alternative, second_region_choice
        if plan is None or plan.lifecycle == "needs_discovery":
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance=(
                    {} if plan is None else plan.preprocessing_provenance
                ),
            ), plan=None, region_results=(), diagnostics={})

        recommendations = []
        for index, region in enumerate(plan.selected_regions):
            recommendation = _recommendation(
                region.region_id,
                selected_peak_count=len(region.candidate_ids),
            )
            if index == 0:
                first_alternative = recommendation.assessments[1].choice
            else:
                second_region_choice = recommendation.assessments[0].choice
            recommendations.append(recommendation)
        return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates,
            selected_regions=plan.selected_regions,
            recommendations=tuple(recommendations),
            preprocessing_provenance=plan.preprocessing_provenance,
        ), plan=None, region_results=(), diagnostics={})

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    app = explorer_redesign.build_explorer_gui("/checkbox-regions")
    candidates = _explorer_control(app, widgets.SelectMultiple, "Candidates")
    preview = _explorer_control(app, widgets.Button, "Discover candidates")
    select = _explorer_control(app, widgets.Button, "Select regions")
    assess = _explorer_control(app, widgets.Button, "Assess models")
    region = _explorer_control(app, widgets.Dropdown, "Region")

    preview.click()
    app.manual_qa_wait_idle()
    candidates.value = ("candidate-a", "candidate-b")
    select.click()
    assess.click()
    app.manual_qa_wait_idle()
    region.value = "region-1"
    first_checkboxes = [
        widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.Checkbox) and " / " in widget.description
    ]
    assert len(first_checkboxes) == 2
    alternative_checkbox = next(
        item
        for item in first_checkboxes
        if item.description == "asymmetric pseudo voigt / single peak"
    )
    alternative_checkbox.value = True
    assert first_alternative is not None
    assert alternative_checkbox.value is True

    region.value = "region-2"

    current_checkboxes = [
        widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.Checkbox) and " / " in widget.description
    ]
    assert second_region_choice == ModelChoice("pseudo_voigt", 1)
    assert len(current_checkboxes) == 2
    assert {item.description for item in current_checkboxes} == {
        "pseudo voigt / single peak", "asymmetric pseudo voigt / single peak",
    }
    assert next(item.value for item in current_checkboxes
                if item.description == "pseudo voigt / single peak") is True


@pytest.mark.parametrize("peak_count", (2, 3))
def test_public_explorer_hides_pending_multi_peak_members_before_region_selection(
    monkeypatch, capsys, peak_count,
) -> None:
    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    assessed_region_groups: list[tuple[tuple[str, ...], ...]] = []

    def records_for_sources(_paths, *, cancel_check=None):
        if cancel_check is not None:
            cancel_check()
        return [_spectral_record(_paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        if plan is None or plan.lifecycle == "needs_discovery":
            return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
                lifecycle="discovered",
                acquisition_profile=config.acquisition_profile,
                candidates=_candidate_set(config.acquisition_profile),
                preprocessing_provenance=(
                    {} if plan is None else plan.preprocessing_provenance
                ),
            ), plan=None, region_results=(), diagnostics={})
        assert plan.lifecycle == "regions_selected"
        assessed_region_groups.append(
            tuple(region.candidate_ids for region in plan.selected_regions)
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates,
            selected_regions=plan.selected_regions,
            recommendations=tuple(
                _recommendation(
                    region.region_id,
                    selected_peak_count=len(region.candidate_ids),
                )
                for region in plan.selected_regions
            ),
            preprocessing_provenance=plan.preprocessing_provenance,
        ), plan=None, region_results=(), diagnostics={})

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    app = explorer_redesign.build_explorer_gui("/multi-peak-group")
    candidates = _explorer_control(app, widgets.SelectMultiple, "Candidates")
    preview = _explorer_control(app, widgets.Button, "Discover candidates")
    merge = _explorer_control(app, widgets.Button, "Merge as multi-peak group")
    select = _explorer_control(app, widgets.Button, "Select regions")
    assess = _explorer_control(app, widgets.Button, "Assess models")

    preview.click()
    app.manual_qa_wait_idle()
    group = ("candidate-a", "candidate-b", "candidate-c")[-peak_count:]
    candidates.value = group
    merge.click()

    assert f"Multi-peak group ({peak_count} peaks)" in capsys.readouterr().out
    assert tuple(value for _label, value in candidates.options) == (
        ("candidate-a",) if peak_count == 2 else ()
    )
    assert candidates.value == ()
    assert app.manual_qa_snapshot()["draft_lifecycle"] == "discovered"

    select.click()
    assess.click()
    app.manual_qa_wait_idle()

    assert assessed_region_groups == [(group,)]
    model_choices = [
        widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widgets.Checkbox) and " / " in widget.description
    ]
    assert len(model_choices) == 2 * peak_count
    assert all(not choice.disabled for choice in model_choices)
    assert sum(choice.value for choice in model_choices) == 1
    # All fitted one-through-N models remain selectable inside the candidate pool.
    decide = _explorer_control(app, widgets.Button, "Save decision")
    assert not decide.disabled
    decide.click()
    assert app.manual_qa_snapshot()["final_ready"]



def test_public_explorer_exposes_operational_merge_cancel_scenario_restore_and_export_controls() -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    app = build_explorer_gui("/explorer")
    pending = list(app.children)
    descriptions: list[str] = []
    while pending:
        widget = pending.pop()
        descriptions.append(str(getattr(widget, "description", "")))
        pending.extend(getattr(widget, "children", ()))

    for words in (
        ("merge",),
        ("cancel",),
        ("scenario",),
        ("restore", "workspace"),
        ("report",),
    ):
        assert any(
            all(word in description.casefold() for word in words)
            for description in descriptions
        ), descriptions


def test_workspace_restore_replays_frozen_runtime_settings_into_next_preview(
    monkeypatch,
) -> None:
    import json

    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline
    from sers_core.scenarios import workspace_state_to_dict
    from sers_core.types import freeze_json_mapping

    profile = _profile(method="endpoint")
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile,
        preprocessing_provenance=freeze_json_mapping(
            {
                "profile_id": profile.profile_id,
                "profile_sha256": "ignored-by-runtime-fixture",
                "profile_source_kind": "workspace",
                "profile_base_id": "nir-cn-v1",
                "normalization": "background_match",
                "despike": {
                    "enabled": False,
                    "threshold": 7.0,
                    "max_passes": 2,
                    "max_width_cm1": 0.8,
                },
                "fitting": {
                    "fit_attempts": 5,
                    "fit_maxfev": 4321,
                    "random_seed": 17,
                    "likelihood": "estimated_noise_gaussian",
                },
            }
        ),
    )
    payload = workspace_state_to_dict(
        ExplorerWorkspaceState(name="frozen runtime"),
        draft,
    )
    configs = []

    def run_pipeline(_records, config, plan=None, **_kwargs):
        configs.append(config)
        discovered = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=plan.acquisition_profile,
            candidates=_candidate_set(plan.acquisition_profile),
            preprocessing_provenance=plan.preprocessing_provenance,
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=discovered, plan=None, region_results=(), diagnostics={})

    monkeypatch.setattr(
        explorer_redesign,
        "_records_for_sources",
        lambda _paths, *, cancel_check=None: [
            _spectral_record("/workspace.asc")
        ],
    )
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    app = explorer_redesign.build_explorer_gui("/workspace")
    pending = list(app.children)
    descendants = []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))
    workspace = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Textarea)
        and widget.description == "Workspace payload"
    )
    restore = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Restore workspace"
    )
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    profile_label = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.HTML) and "Profile:" in widget.value
    )

    workspace.value = json.dumps(payload)
    restore.click()
    preview.click()

    assert "workspace" in profile_label.value
    assert len(configs) == 1
    config = configs[0]
    assert config.spectrum_normalization == "background_match"
    assert config.despike_enabled is False
    assert config.despike_threshold == 7.0
    assert config.despike_max_passes == 2
    assert config.despike_max_width_cm1 == 0.8
    assert config.fit_attempts == 5
    assert config.fit_maxfev == 4321
    assert config.random_seed == 17


def test_public_explorer_preview_runs_in_background_and_cancel_is_cooperative(
    monkeypatch,
) -> None:
    import threading
    from concurrent.futures import CancelledError

    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    started = threading.Event()
    cancelled = threading.Event()
    finished = threading.Event()
    release = threading.Event()
    loading_checks = []
    pipeline_checks = []

    def records_for_sources(_paths, *, cancel_check=None):
        loading_checks.append(cancel_check)
        started.set()
        try:
            assert release.wait(5)
            if cancel_check is not None:
                cancel_check()
        except CancelledError:
            cancelled.set()
            raise
        finally:
            finished.set()
        return [_spectral_record(_paths[0])]

    def run_pipeline(_records, config, plan=None, *, cancel_check=None, **_kwargs):
        pipeline_checks.append(cancel_check)
        discovered = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=config.acquisition_profile,
            candidates=_candidate_set(config.acquisition_profile),
            preprocessing_provenance=(
                {} if plan is None else plan.preprocessing_provenance
            ),
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=discovered, plan=None, region_results=(), diagnostics={})

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    app = explorer_redesign.build_explorer_gui("/cancel")
    pending = list(app.children)
    descendants = []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    cancel = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Cancel staged changes"
    )

    try:
        preview.click()
        assert started.wait(5)
        cancel.click()
        release.set()
        assert cancelled.wait(5)
    finally:
        release.set()

    assert finished.wait(5)
    assert loading_checks[0] is not None
    assert pipeline_checks == []


def test_public_explorer_cancel_discards_already_queued_success(monkeypatch) -> None:
    import threading

    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    started = threading.Event()
    release = threading.Event()
    preview_finished = threading.Event()

    def records_for_sources(_paths, *, cancel_check=None):
        del cancel_check
        started.set()
        release.wait(1.0)
        return [_spectral_record(_paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        discovered = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=config.acquisition_profile,
            candidates=_candidate_set(config.acquisition_profile),
            preprocessing_provenance=plan.preprocessing_provenance,
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=discovered, plan=None, region_results=(), diagnostics={})

    original_preview = explorer_redesign.StagedExplorerController.preview

    def tracked_preview(self, records):
        try:
            return original_preview(self, records)
        finally:
            preview_finished.set()


    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    monkeypatch.setattr(
        explorer_redesign.StagedExplorerController,
        "preview",
        tracked_preview,
    )
    app = explorer_redesign.build_explorer_gui("/cancel-race")

    pending = list(app.children)
    descendants = []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    cancel = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Cancel staged changes"
    )
    profile_label = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.HTML) and "Profile:" in widget.value
    )

    preview.click()
    assert started.wait(0.2)
    assert "needs_discovery" in profile_label.value
    release.set()
    assert preview_finished.wait(0.5)

    cancel.click()
    assert "needs_discovery" in profile_label.value
    app.manual_qa_wait_idle()
    assert "needs_discovery" in profile_label.value
    assert "discovered" not in profile_label.value


def test_invalidated_worker_cannot_overwrite_new_advanced_profile(monkeypatch) -> None:
    import threading

    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    started = threading.Event()
    release = threading.Event()
    preview_finished = threading.Event()

    def records_for_sources(_paths, *, cancel_check=None):
        del cancel_check
        started.set()
        release.wait(1.0)
        return [_spectral_record(_paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        discovered = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=config.acquisition_profile,
            candidates=_candidate_set(config.acquisition_profile),
            preprocessing_provenance=plan.preprocessing_provenance,
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=discovered, plan=None, region_results=(), diagnostics={})

    original_preview = explorer_redesign.StagedExplorerController.preview

    def tracked_preview(self, records):
        try:
            return original_preview(self, records)
        finally:
            preview_finished.set()

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    monkeypatch.setattr(
        explorer_redesign.StagedExplorerController,
        "preview",
        tracked_preview,
    )
    app = explorer_redesign.build_explorer_gui("/cancel-override")

    pending = list(app.children)
    descendants = []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    mode = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Dropdown) and widget.description == "Mode"
    )
    overrides = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Textarea)
        and widget.description == "Advanced overrides"
    )
    apply_overrides = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Apply Advanced Overrides"
    )
    profile_label = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.HTML) and "Profile:" in widget.value
    )

    preview.click()
    assert started.wait(0.2)
    assert "needs_discovery" in profile_label.value
    mode.value = "advanced"
    overrides.value = '{"minimum_width_cm1": 0.75}'
    apply_overrides.click()
    expected_profile = profile_label.value
    assert "ui_override" in expected_profile

    release.set()
    assert preview_finished.wait(0.5)
    app.manual_qa_wait_idle()
    assert profile_label.value == expected_profile


def test_stale_queue_is_drained_before_new_preview_success(monkeypatch) -> None:
    import threading

    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    first_started = threading.Event()
    first_release = threading.Event()
    first_finished = threading.Event()
    second_finished = threading.Event()
    load_count = 0
    preview_count = 0

    def records_for_sources(_paths, *, cancel_check=None):
        nonlocal load_count
        del cancel_check
        load_count += 1
        if load_count == 1:
            first_started.set()
            first_release.wait(1.0)
        return [_spectral_record(_paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        discovered = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=config.acquisition_profile,
            candidates=_candidate_set(config.acquisition_profile),
            preprocessing_provenance=plan.preprocessing_provenance,
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=discovered, plan=None, region_results=(), diagnostics={})

    original_preview = explorer_redesign.StagedExplorerController.preview

    def tracked_preview(self, records):
        nonlocal preview_count
        try:
            return original_preview(self, records)
        finally:
            preview_count += 1
            if preview_count == 1:
                first_finished.set()
            else:
                second_finished.set()

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    monkeypatch.setattr(
        explorer_redesign.StagedExplorerController,
        "preview",
        tracked_preview,
    )
    app = explorer_redesign.build_explorer_gui("/stale-queue")

    pending = list(app.children)
    descendants = []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))
    preview = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Discover candidates"
    )
    cancel = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.Button)
        and widget.description == "Cancel staged changes"
    )
    profile_label = next(
        widget
        for widget in descendants
        if isinstance(widget, widgets.HTML) and "Profile:" in widget.value
    )

    preview.click()
    assert first_started.wait(0.2)
    assert "needs_discovery" in profile_label.value
    first_release.set()
    assert first_finished.wait(0.5)
    cancel.click()
    assert "needs_discovery" in profile_label.value

    preview.click()
    assert second_finished.wait(0.5)
    app.manual_qa_wait_idle()
    assert load_count == 2
    assert "discovered" in profile_label.value


def _explorer_control(app, widget_type, description: str):
    return next(
        widget
        for widget in _widget_descendants(app)
        if isinstance(widget, widget_type) and widget.description == description
    )


def test_public_explorer_uses_captured_kernel_loop_for_delayed_publication(monkeypatch) -> None:
    import threading

    import ipywidgets as widgets

    from sers_core import explorer_redesign, pipeline

    class FakeIOLoop:
        def __init__(self) -> None:
            self.scheduled: list[tuple[float, Callable[[], None]]] = []
            self.condition = threading.Condition()

        def call_later(self, delay: float, callback: Callable[[], None]) -> None:
            with self.condition:
                self.scheduled.append((delay, callback))
                self.condition.notify_all()

        def run_all(self) -> None:
            while not finished.is_set():
                with self.condition:
                    assert self.condition.wait_for(lambda: bool(self.scheduled), timeout=5)
                    _delay, callback = self.scheduled.pop(0)
                callback()

    class TimerMustNotRun:
        def __init__(self, *_args, **_kwargs) -> None:
            raise AssertionError("Notebook polling must not fall back to threading.Timer.")

    loop = FakeIOLoop()
    shell = type("Shell", (), {"kernel": type("Kernel", (), {"io_loop": loop})()})()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    published_threads: list[threading.Thread] = []
    created_controllers = []

    def records_for_sources(_paths, *, cancel_check=None):
        del cancel_check
        started.set()
        release.wait(1.0)
        return [_spectral_record(_paths[0])]

    def run_pipeline(_records, config, plan=None, **_kwargs):
        discovered = build_analysis_plan_draft(
            lifecycle="discovered",
            acquisition_profile=config.acquisition_profile,
            candidates=_candidate_set(config.acquisition_profile),
            preprocessing_provenance=plan.preprocessing_provenance,
        )
        return AnalysisResult(records=_records, raw_records=_records, draft=discovered, plan=None, region_results=(), diagnostics={})

    original_build_controller = explorer_redesign.build_staged_explorer_controller

    def tracked_build_controller(*args, **kwargs):
        controller = original_build_controller(*args, **kwargs)
        created_controllers.append(controller)
        return controller

    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: shell)
    monkeypatch.setattr(
        explorer_redesign,
        "build_staged_explorer_controller",
        tracked_build_controller,
    )
    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)
    app = explorer_redesign.build_explorer_gui("/captured-loop")
    public_controller = created_controllers[-1]
    original_publish = explorer_redesign.StagedExplorerController._publish

    def track_publication(self, draft):
        result = original_publish(self, draft)
        if self is public_controller:
            published_threads.append(threading.current_thread())
            finished.set()
        return result

    monkeypatch.setattr(
        explorer_redesign.StagedExplorerController,
        "_publish",
        track_publication,
    )
    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: None)
    monkeypatch.setattr(explorer_redesign.threading, "Timer", TimerMustNotRun)

    preview = _explorer_control(app, widgets.Button, "Discover candidates")
    preview.click()

    assert started.wait(0.2)
    assert loop.scheduled
    assert all(delay == pytest.approx(0.02) for delay, _callback in loop.scheduled)

    release.set()
    loop.run_all()

    assert finished.wait(0.2)
    assert published_threads == [threading.current_thread()]


def test_public_explorer_cancel_closes_queued_uvvis_figure_without_display(monkeypatch) -> None:
    import threading

    import ipywidgets as widgets
    from matplotlib import pyplot as plt

    from sers_core import explorer_redesign, uvvis

    class FakeIOLoop:
        def __init__(self) -> None:
            self.scheduled: list[Callable[[], None]] = []

        def call_later(self, _delay: float, callback: Callable[[], None]) -> None:
            self.scheduled.append(callback)

        def run_all(self) -> None:
            while self.scheduled:
                self.scheduled.pop(0)()

    loop = FakeIOLoop()
    shell = type("Shell", (), {"kernel": type("Kernel", (), {"io_loop": loop})()})()
    summary_started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    figure = plt.figure()
    displayed: list[object] = []
    original_close = plt.close

    def plot_summary(_records):
        summary_started.set()
        release.wait(1.0)
        return figure

    def tracked_close(value=None) -> None:
        if value is figure:
            closed.set()
        original_close(value)

    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: shell)
    monkeypatch.setattr(uvvis, "iter_uvvis_filepaths", lambda _path: ("sample.csv",))
    monkeypatch.setattr(uvvis, "load_uvvis_record", lambda _path: object())
    monkeypatch.setattr(uvvis, "plot_uvvis_summary", plot_summary)
    monkeypatch.setattr("IPython.display.display", displayed.append)
    monkeypatch.setattr(plt, "close", tracked_close)
    app = explorer_redesign.build_explorer_gui("/uvvis-cancel")
    modality = _explorer_control(app, widgets.Dropdown, "Type")
    preview = _explorer_control(app, widgets.Button, "Discover candidates")
    cancel = _explorer_control(app, widgets.Button, "Cancel staged changes")

    modality.value = "uvvis"
    preview.click()
    assert summary_started.wait(0.2)
    assert loop.scheduled

    release.set()
    cancel.click()
    loop.run_all()

    assert closed.wait(0.2)
    assert displayed == []
    assert not plt.fignum_exists(figure.number)


def test_public_explorer_source_invalidation_closes_queued_uvvis_figure(monkeypatch) -> None:
    import threading

    import ipywidgets as widgets
    from matplotlib import pyplot as plt

    from sers_core import explorer_redesign, uvvis

    class FakeIOLoop:
        def __init__(self) -> None:
            self.scheduled: list[Callable[[], None]] = []

        def call_later(self, _delay: float, callback: Callable[[], None]) -> None:
            self.scheduled.append(callback)

        def run_all(self) -> None:
            while self.scheduled:
                self.scheduled.pop(0)()

    loop = FakeIOLoop()
    shell = type("Shell", (), {"kernel": type("Kernel", (), {"io_loop": loop})()})()
    summary_started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    figure = plt.figure()
    displayed: list[object] = []
    original_close = plt.close

    def plot_summary(_records):
        summary_started.set()
        release.wait(1.0)
        return figure

    def tracked_close(value=None) -> None:
        if value is figure:
            closed.set()
        original_close(value)

    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: shell)
    monkeypatch.setattr(uvvis, "iter_uvvis_filepaths", lambda _path: ("sample.csv",))
    monkeypatch.setattr(uvvis, "load_uvvis_record", lambda _path: object())
    monkeypatch.setattr(uvvis, "plot_uvvis_summary", plot_summary)
    monkeypatch.setattr("IPython.display.display", displayed.append)
    monkeypatch.setattr(plt, "close", tracked_close)
    app = explorer_redesign.build_explorer_gui("/uvvis-source-change")
    modality = _explorer_control(app, widgets.Dropdown, "Type")
    source = _explorer_control(app, widgets.Text, "Source")
    preview = _explorer_control(app, widgets.Button, "Discover candidates")

    modality.value = "uvvis"
    preview.click()
    assert summary_started.wait(0.2)
    assert loop.scheduled

    release.set()
    source.value = "/new-source"
    loop.run_all()

    assert closed.wait(0.2)
    assert displayed == []
    assert not plt.fignum_exists(figure.number)


def test_public_explorer_cancellation_after_uvvis_allocation_closes_figure(monkeypatch) -> None:
    import threading

    import ipywidgets as widgets
    from matplotlib import pyplot as plt

    from sers_core import explorer_redesign, uvvis

    class FakeIOLoop:
        def __init__(self) -> None:
            self.scheduled: list[Callable[[], None]] = []

        def call_later(self, _delay: float, callback: Callable[[], None]) -> None:
            self.scheduled.append(callback)

        def run_all(self) -> None:
            while self.scheduled:
                self.scheduled.pop(0)()

    loop = FakeIOLoop()
    shell = type("Shell", (), {"kernel": type("Kernel", (), {"io_loop": loop})()})()
    allocated = threading.Event()
    allow_return = threading.Event()
    closed = threading.Event()
    figure = plt.figure()
    displayed: list[object] = []
    original_close = plt.close

    def plot_summary(_records):
        allocated.set()
        allow_return.wait(1.0)
        return figure

    def tracked_close(value=None) -> None:
        if value is figure:
            closed.set()
        original_close(value)

    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: shell)
    monkeypatch.setattr(uvvis, "iter_uvvis_filepaths", lambda _path: ("sample.csv",))
    monkeypatch.setattr(uvvis, "load_uvvis_record", lambda _path: object())
    monkeypatch.setattr(uvvis, "plot_uvvis_summary", plot_summary)
    monkeypatch.setattr("IPython.display.display", displayed.append)
    monkeypatch.setattr(plt, "close", tracked_close)
    app = explorer_redesign.build_explorer_gui("/uvvis-cancel-after-allocation")
    modality = _explorer_control(app, widgets.Dropdown, "Type")
    preview = _explorer_control(app, widgets.Button, "Discover candidates")
    cancel = _explorer_control(app, widgets.Button, "Cancel staged changes")

    modality.value = "uvvis"
    preview.click()
    assert allocated.wait(0.2)
    assert loop.scheduled

    cancel.click()
    allow_return.set()
    assert closed.wait(0.2)
    loop.run_all()

    assert displayed == []
    assert not plt.fignum_exists(figure.number)


def test_widget_peak_first_global_happy_path_enables_final_only_after_allowed_decision(tmp_path) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    app = build_explorer_gui(str(tmp_path))
    assess = _explorer_control(
        app, widgets.Button, "3  Build matrices & assess globally"
    )
    decide = _explorer_control(app, widgets.Button, "4  Save decision")
    run = _explorer_control(app, widgets.Button, "5  Run final analysis")
    reason = _explorer_control(app, widgets.Textarea, "Decision reason")

    app.load_manual_qa_scenario(
        "manual_ambiguous_recommendation",
        {
            "fixture": "ambiguous",
            "selected_peak_count": 1,
            "override_reason": "manual QA ambiguity",
        },
        tmp_path,
    )
    assess.click()
    assert run.disabled
    assert "Ambiguous recommendation" in _explorer_control(
        app, widgets.HTML, "Manual QA fixture status"
    ).value
    reason.value = ""
    decide.click()
    assert run.disabled
    reason.value = "manual QA ambiguity"
    decide.click()

    assert not run.disabled
    snapshot = app.manual_qa_snapshot()
    assert snapshot["recommendation_status"] == "ambiguous"
    assert snapshot["decision_provenance"] == "analyst_override"
    assert snapshot["final_ready"] is True


def test_widget_global_states_cover_ambiguous_no_eligible_failure_cancel_and_stale(tmp_path) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    scenarios = (
        ("manual_no_eligible_status_panels", "recommendation_status", "no_eligible_model"),
        ("manual_candidate_matrix_failure", "operation_status", "failed"),
        ("manual_stale_assessment_rejected_after_input_hash_change", "operation_status", "stale_discarded"),
        ("manual_cancel_during_assessment", "operation_status", "cancelled"),
    )
    for scenario, status_key, status in scenarios:
        output = tmp_path / scenario
        output.mkdir()
        app = build_explorer_gui(str(tmp_path))
        app.load_manual_qa_scenario(
            scenario,
            {"fixture": scenario, "selected_peak_count": 1},
            output,
        )
        _explorer_control(
            app, widgets.Button, "3  Build matrices & assess globally"
        ).click()
        if status == "stale_discarded":
            generated = {path.name for path in output.glob("*.png")}
            assert generated == {
                f"{scenario}-voltage-matrix-qc.png",
                f"{scenario}-global-model-evidence.png",
            }
            _explorer_control(app, widgets.Button, "2  Confirm regions").click()
            assert app.manual_qa_snapshot()["artifact_paths"] == {}
            assert tuple(output.glob("*.png")) == ()
            save_decision = _explorer_control(
                app, widgets.Button, "4  Save decision"
            )
            assert save_decision.disabled
            before_rejected_decision = app.manual_qa_snapshot()
            save_decision.click()
            after_rejected_decision = app.manual_qa_snapshot()
            assert after_rejected_decision["draft_lifecycle"] == "regions_selected"
            assert after_rejected_decision["final_ready"] is False
            assert after_rejected_decision == before_rejected_decision
            _explorer_control(app, widgets.Button, "5  Run final analysis").click()
        elif status == "cancelled":
            _explorer_control(app, widgets.Button, "Cancel operation").click()
        app.manual_qa_wait_idle()
        snapshot = app.manual_qa_snapshot()
        assert snapshot[status_key] == status
        marker = {
            "no_eligible_model": "No eligible model",
            "failed": "Matrix build failed",
            "stale_discarded": "Stale assessment discarded",
            "cancelled": "Operation cancelled",
        }[status]
        assert marker in _explorer_control(
            app, widgets.HTML, "Manual QA fixture status"
        ).value
        assert snapshot["final_ready"] is False
        if status == "stale_discarded":
            assert snapshot["figure_keys"] == ()
            assert snapshot["artifact_paths"] == {}
            assert tuple(output.glob("*.png")) == ()
        assert _explorer_control(
            app, widgets.Button, "5  Run final analysis"
        ).disabled
        app.close()


def test_tk_and_widget_surfaces_publish_same_global_payload_and_figure_keys(tmp_path) -> None:
    from sers_core.explorer_redesign import build_explorer_gui
    from sers_core.types import (
        MANDATORY_GALLERY_FIGURE_NAMES,
        OPTIONAL_GALLERY_FIGURE_NAMES,
    )

    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        "manual_happy_one_peak_global_fit",
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )
    for description in (
        "3  Build matrices & assess globally",
        "4  Save decision",
        "5  Run final analysis",
    ):
        import ipywidgets as widgets

        _explorer_control(app, widgets.Button, description).click()
    app.manual_qa_wait_idle()

    snapshot = app.manual_qa_snapshot()
    payload = app.global_presentation_payload()
    assert payload["operation_status"] == snapshot["operation_status"]
    assert tuple(payload["figure_keys"]) == tuple(snapshot["figure_keys"])
    assert tuple(snapshot["figure_keys"]) == (
        MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES
    )


def test_widget_manual_qa_projects_post_action_markers_and_real_png_gallery(tmp_path) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        "manual_happy_one_peak_global_fit",
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )
    for description in (
        "3  Build matrices & assess globally",
        "4  Save decision",
        "5  Run final analysis",
    ):
        _explorer_control(app, widgets.Button, description).click()

    html_values = " ".join(
        str(item.value)
        for item in _widget_descendants(app)
        if isinstance(item, widgets.HTML)
    )
    images = tuple(
        item for item in _widget_descendants(app) if isinstance(item, widgets.Image) and item.value
    )
    snapshot = app.manual_qa_snapshot()

    assert "Fixture / non-scientific manual QA" in html_values
    assert "Eligible recommendation" in html_values
    assert "Final analysis complete" in html_values
    assert len(images) == len(snapshot["figure_keys"])
    assert all(image.format == "png" and len(image.value) > 1000 for image in images)
    assert all(
        tuple(int.from_bytes(image.value[offset : offset + 4], "big") for offset in (16, 20))
        == (640, 320)
        for image in images
    )
    assert all(
        str(path).endswith(".png")
        for path in snapshot["artifact_paths"].values()
    )
    app.close()


def test_widget_manual_qa_no_eligible_uses_status_panel_semantics(
    tmp_path, monkeypatch
) -> None:
    import ipywidgets as widgets

    from sers_core import plotting
    from sers_core.explorer_redesign import build_explorer_gui

    monkeypatch.setattr(
        plotting,
        "_draw_manual_qa_fixture_family",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("no-eligible projection rendered scientific fixture evidence")
        ),
    )
    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        "manual_no_eligible_status_panels",
        {"fixture": "no_eligible", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )
    _explorer_control(app, widgets.Button, "3  Build matrices & assess globally").click()

    html_values = " ".join(
        str(item.value)
        for item in _widget_descendants(app)
        if isinstance(item, widgets.HTML)
    )
    images = tuple(
        item for item in _widget_descendants(app) if isinstance(item, widgets.Image) and item.value
    )
    snapshot = app.manual_qa_snapshot()
    assert tuple(snapshot["figure_keys"]) == (
        "voltage-matrix-qc",
        "global-model-evidence",
        "spot-slope-small-multiples",
        "aggregate-slope-forest",
    )
    assert len(images) == 4
    assert html_values.count("Status panel:") == 4
    assert "Gallery figure:" not in html_values
    assert all(
        tuple(int.from_bytes(image.value[offset : offset + 4], "big") for offset in (16, 20))
        == (640, 320)
        for image in images
    )
    app.close()


def test_widget_manual_qa_fixture_footer_is_separated_from_axis_content(
    tmp_path, monkeypatch
) -> None:
    import ipywidgets as widgets
    from matplotlib.figure import Figure

    from sers_core.explorer_redesign import build_explorer_gui

    original_savefig = Figure.savefig
    geometry_by_title = {}
    signature_by_title = {}

    def capture_geometry(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        footer = tuple(
            text
            for text in figure.texts
            if text.get_text() == "Fixture / non-scientific manual QA"
        )
        assert len(footer) == 1
        main_axis = figure.axes[0]
        axes_list = []
        for axis in figure.axes:
            if axis not in axes_list:
                axes_list.append(axis)
            for child_axis in axis.child_axes:
                if child_axis not in axes_list:
                    axes_list.append(child_axis)
        axes = tuple(axes_list)
        axis_content = tuple(
            artist
            for axis in axes
            for artist in (axis.xaxis.label, *axis.get_xticklabels())
            if artist.get_visible()
        )
        geometry_by_title[main_axis.get_title()] = (
            footer[0].get_window_extent(renderer).y1,
            min(
                artist.get_window_extent(renderer).y0
                for artist in axis_content
            ),
        )
        signature_by_title[main_axis.get_title()] = (
            sum(len(axis.patches) for axis in axes),
            sum(len(axis.collections) for axis in axes),
            sum(len(axis.images) for axis in axes),
            tuple(
                sorted(
                    line.get_label()
                    for axis in axes
                    for line in axis.lines
                    if not line.get_label().startswith("_")
                )
            ),
            " ".join(
                (
                    *(axis.get_xlabel() for axis in axes),
                    *(axis.get_ylabel() for axis in axes),
                    *(label.get_text() for axis in axes for label in axis.get_xticklabels()),
                    *(label.get_text() for axis in axes for label in axis.get_yticklabels()),
                    *(text.get_text() for axis in axes for text in axis.texts),
                )
            ),
        )
        return original_savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_geometry)
    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        "manual_happy_one_peak_global_fit",
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )
    for description in (
        "3  Build matrices & assess globally",
        "4  Save decision",
        "5  Run final analysis",
    ):
        _explorer_control(app, widgets.Button, description).click()

    assert all(
        footer_top + 2 <= axis_content_bottom
        for footer_top, axis_content_bottom in geometry_by_title.values()
    )
    assert "OBS" in signature_by_title["Voltage Matrix QC"][-1]
    assert "MISS" in signature_by_title["Voltage Matrix QC"][-1]
    assert signature_by_title["Global Model Evidence"][0] >= 2
    assert "slope:" in signature_by_title["Spot Slope Small Multiples"][-1]
    assert "aggregate" in signature_by_title["Aggregate Slope Forest"][-1]
    assert "zero residual" in signature_by_title["Representative Fit Residual"][3]
    assert "RMSE" in signature_by_title["Global Fit Voltage Set"][-1]
    assert len(set(signature_by_title.values())) == len(signature_by_title)
    app.close()


def test_widget_manual_qa_rejects_cross_instance_matching_fixture_pngs(
    tmp_path, caplog
) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    scenario = "manual_stale_assessment_rejected_after_input_hash_change"
    payload = {"fixture": scenario, "selected_peak_count": 1}
    seeded = build_explorer_gui(str(tmp_path))
    seeded.load_manual_qa_scenario(scenario, payload, tmp_path)
    _explorer_control(
        seeded, widgets.Button, "3  Build matrices & assess globally"
    ).click()
    seeded_paths = tuple(sorted(tmp_path.glob(f"{scenario}-*.png")))
    assert tuple(path.name for path in seeded_paths) == (
        f"{scenario}-global-model-evidence.png",
        f"{scenario}-voltage-matrix-qc.png",
    )
    seeded_bytes = {path.name: path.read_bytes() for path in seeded_paths}
    seeded.close()

    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(scenario, payload, tmp_path)
    _explorer_control(
        app, widgets.Button, "3  Build matrices & assess globally"
    ).click()
    assert {
        path.name: path.read_bytes()
        for path in sorted(tmp_path.glob(f"{scenario}-*.png"))
    } == seeded_bytes
    assert app.manual_qa_snapshot()["artifact_paths"] == {}
    assert any(
        "not this instance's matching output" in record.getMessage()
        for record in caplog.records
    )
    app.close()


def test_widget_manual_qa_rejects_untracked_different_fixture_png(tmp_path, caplog) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    scenario = "manual_happy_one_peak_global_fit"
    foreign = tmp_path / f"{scenario}-voltage-matrix-qc.png"
    foreign_bytes = b"foreign fixture png"
    foreign.write_bytes(foreign_bytes)

    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        scenario,
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )
    _explorer_control(
        app, widgets.Button, "3  Build matrices & assess globally"
    ).click()
    assert foreign.read_bytes() == foreign_bytes
    assert app.manual_qa_snapshot()["artifact_paths"] == {}
    assert any(
        "not this instance's matching output" in record.getMessage()
        for record in caplog.records
    )
    app.close()


def test_widget_manual_qa_same_instance_reuses_matching_fixture_pngs(tmp_path) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    scenario = "manual_happy_one_peak_global_fit"
    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        scenario,
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )
    assess = _explorer_control(app, widgets.Button, "3  Build matrices & assess globally")
    assess.click()
    before = {
        path.name: path.read_bytes()
        for path in sorted(tmp_path.glob(f"{scenario}-*.png"))
    }
    before_snapshot = app.manual_qa_snapshot()["artifact_paths"]

    assess.click()

    assert {
        path.name: path.read_bytes()
        for path in sorted(tmp_path.glob(f"{scenario}-*.png"))
    } == before
    assert app.manual_qa_snapshot()["artifact_paths"] == before_snapshot
    app.close()


def test_widget_manual_qa_shrink_removes_only_exact_owned_fixture_pngs(tmp_path) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    scenario = "manual_stale_assessment_rejected_after_input_hash_change"
    sentinel = tmp_path / "foreign.png"
    sentinel_bytes = b"foreign"
    sentinel.write_bytes(sentinel_bytes)
    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        scenario, {"fixture": scenario, "selected_peak_count": 1}, tmp_path
    )
    _explorer_control(
        app, widgets.Button, "3  Build matrices & assess globally"
    ).click()

    _explorer_control(app, widgets.Button, "2  Confirm regions").click()

    assert app.manual_qa_snapshot()["artifact_paths"] == {}
    assert tuple(tmp_path.glob(f"{scenario}-*.png")) == ()
    assert sentinel.read_bytes() == sentinel_bytes
    app.close()


def test_widget_manual_qa_preserves_tampered_stale_fixture_png(tmp_path, caplog) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    scenario = "manual_stale_assessment_rejected_after_input_hash_change"
    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        scenario, {"fixture": scenario, "selected_peak_count": 1}, tmp_path
    )
    _explorer_control(
        app, widgets.Button, "3  Build matrices & assess globally"
    ).click()
    tampered = tmp_path / f"{scenario}-voltage-matrix-qc.png"
    tampered_bytes = b"tampered fixture png"
    tampered.write_bytes(tampered_bytes)

    _explorer_control(app, widgets.Button, "2  Confirm regions").click()

    assert tampered.read_bytes() == tampered_bytes
    assert len(tuple(tmp_path.glob(f"{scenario}-*.png"))) == 2
    assert len(app.manual_qa_snapshot()["artifact_paths"]) == 2
    assert any(
        "stale fixture artifact changed" in record.getMessage()
        for record in caplog.records
    )
    app.close()


@pytest.mark.parametrize("failure", ("render", "savefig", "widget"))
def test_widget_manual_qa_failure_paths_clear_figures_without_writing(
    tmp_path, monkeypatch, caplog, failure: str
) -> None:
    import ipywidgets as widgets
    from matplotlib import pyplot as plt
    from matplotlib.figure import Figure

    from sers_core import plotting
    from sers_core.explorer_redesign import build_explorer_gui

    app = build_explorer_gui(str(tmp_path))
    cleared: list[Figure] = []
    original_clear = Figure.clear

    def track_clear(figure, *args, **kwargs):
        cleared.append(figure)
        return original_clear(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "clear", track_clear)
    if failure == "render":
        monkeypatch.setattr(
            plotting,
            "_draw_manual_qa_fixture_family",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("render failed")),
        )
    elif failure == "savefig":
        monkeypatch.setattr(
            Figure,
            "savefig",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("save failed")),
        )
    else:
        monkeypatch.setattr(
            widgets,
            "Image",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("widget failed")),
        )

    scenario = "manual_happy_one_peak_global_fit"
    app.load_manual_qa_scenario(
        scenario,
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )
    figure_numbers_before = tuple(plt.get_fignums())
    _explorer_control(
        app, widgets.Button, "3  Build matrices & assess globally"
    ).click()

    assert cleared
    assert tuple(plt.get_fignums()) == figure_numbers_before
    assert tuple(tmp_path.glob(f"{scenario}-*.png")) == ()
    assert app.manual_qa_snapshot()["artifact_paths"] == {}
    assert any(
        f"{failure.split('fig')[0]}" in record.getMessage()
        and "failed" in record.getMessage()
        for record in caplog.records
    )
    app.close()


def test_widget_manual_qa_exports_self_contained_post_action_html(tmp_path) -> None:
    import base64
    import re

    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    output = tmp_path / "offline-browser"
    output.mkdir()
    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        "manual_happy_one_peak_global_fit",
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        output,
    )
    with pytest.raises(RuntimeError, match="actions are incomplete"):
        app.manual_qa_export_html(output / "preloaded.html", "Preloaded state")
    for description in (
        "3  Build matrices & assess globally",
        "4  Save decision",
        "5  Run final analysis",
    ):
        _explorer_control(app, widgets.Button, description).click()

    destination = output / "happy.html"
    assert Path(app.manual_qa_export_html(destination, "Happy widget QA")) == destination
    document = destination.read_text(encoding="utf-8")
    assert "https://" not in document and "http://" not in document
    assert "require.js" not in document and "@jupyter-widgets" not in document
    assert "Eligible recommendation" in document
    assert "Final analysis complete" in document
    assert document.index("Eligible recommendation") < document.index("Workflow controls")
    assert document.count("data:image/png;base64,") == 8
    embedded_pngs = tuple(
        base64.b64decode(encoded)
        for encoded in re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", document)
    )
    assert len(embedded_pngs) == 8
    assert all(
        tuple(int.from_bytes(png[offset : offset + 4], "big") for offset in (16, 20))
        == (640, 320)
        for png in embedded_pngs
    )
    labels = (
        "1  Discover spectra",
        "2  Confirm regions",
        "3  Build matrices &amp; assess globally",
        "4  Save decision",
        "5  Run final analysis",
        "Save resolved result…",
        "Cancel operation",
    )
    positions = tuple(document.index(label) for label in labels)
    assert positions == tuple(sorted(positions))
    with pytest.raises(FileExistsError):
        app.manual_qa_export_html(destination, "Must not overwrite")
    with pytest.raises(ValueError, match="inside owned output"):
        app.manual_qa_export_html(tmp_path / "outside.html", "Outside")
    app.close()


def test_widget_manual_qa_rejects_path_like_scenario_before_figure_write(tmp_path) -> None:
    from sers_core.explorer_redesign import build_explorer_gui

    output = tmp_path / "owned"
    output.mkdir()
    escaped = tmp_path / "escaped-voltage-matrix-qc.png"
    app = build_explorer_gui(str(tmp_path))
    with pytest.raises(ValueError, match="scenario id must be a plain name"):
        app.load_manual_qa_scenario(
            "../escaped",
            {"fixture": "happy", "selected_peak_count": 1},
            output,
        )
    assert not escaped.exists()
    app.close()


def test_widget_manual_qa_visible_markers_cover_voltage_qc_cancel_and_collision(tmp_path) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    cases = (
        (
            "manual_less_than_two_global_voltages",
            {"fixture": "insufficient_global_voltage", "voltage_count": 1},
            ("3  Build matrices & assess globally",),
            ("Insufficient voltage", "global fit"),
        ),
        (
            "manual_less_than_three_slope_voltages",
            {"fixture": "insufficient_slope_voltage", "voltage_count": 2},
            (
                "3  Build matrices & assess globally",
                "4  Save decision",
                "5  Run final analysis",
            ),
            ("Insufficient voltage", "slope", "Final analysis complete"),
        ),
        (
            "manual_replicate_and_missing_voltage_status",
            {"fixture": "replicate_missing_voltage"},
            (
                "3  Build matrices & assess globally",
                "4  Save decision",
                "5  Run final analysis",
            ),
            ("Replicate", "missing voltage", "Final analysis complete"),
        ),
        (
            "manual_cancel_during_gallery_export",
            {"fixture": "cancel_gallery_export"},
            ("5  Run final analysis", "Cancel operation"),
            ("Operation cancelled",),
        ),
    )
    for scenario, state, actions, markers in cases:
        output = tmp_path / scenario
        output.mkdir()
        app = build_explorer_gui(str(tmp_path))
        app.load_manual_qa_scenario(
            scenario,
            {**state, "selected_peak_count": 1},
            output,
        )
        for description in actions:
            _explorer_control(app, widgets.Button, description).click()
        visible = _explorer_control(
            app, widgets.HTML, "Manual QA fixture status"
        ).value
        assert all(marker in visible for marker in markers)
        app.close()

    output = tmp_path / "collision"
    output.mkdir()
    export_dir = output / "export"
    export_dir.mkdir()
    app = build_explorer_gui(str(tmp_path))
    app.load_manual_qa_scenario(
        "manual_export_collision_no_overwrite",
        {
            "fixture": "export_collision",
            "selected_peak_count": 1,
            "collision_filename": "result.json",
        },
        output,
    )
    app.manual_qa_set_export_destination(export_dir)
    collision_target = Path(app.manual_qa_collision_target())
    sentinel = b"existing-result"
    collision_target.write_bytes(sentinel)
    collision_only_html = output / "collision-only.html"

    _explorer_control(app, widgets.Button, "Save resolved result…").click()
    with pytest.raises(RuntimeError, match="actions are incomplete"):
        app.manual_qa_export_html(collision_only_html, "Collision-only export")

    assert not collision_only_html.exists()
    assert collision_target.read_bytes() == sentinel
    assert app.manual_qa_snapshot()["draft_lifecycle"] == "regions_selected"

    for description in (
        "3  Build matrices & assess globally",
        "4  Save decision",
        "5  Run final analysis",
    ):
        _explorer_control(app, widgets.Button, description).click()
    _explorer_control(app, widgets.Button, "Save resolved result…").click()

    assert collision_target.read_bytes() == sentinel
    assert "Export collision rejected" in _explorer_control(
        app, widgets.HTML, "Manual QA fixture status"
    ).value
    app.close()
