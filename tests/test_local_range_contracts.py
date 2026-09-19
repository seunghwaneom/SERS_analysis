from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest

from sers_core import pipeline
from sers_core.candidate_discovery import record_content_digests
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
    validate_acquisition_profile,
)
from sers_core.types import (
    AcquisitionProfile,
    AnalysisPlanDraft,
    BaselineSpec,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    PeakObservation,
    SelectedRegion,
    SpectralRecord,
    canonical_sha256,
    freeze_json_mapping,
)


def _profile(
    requested: tuple[float, float],
    fallback: tuple[float, float] = (2180.0, 2280.0),
    candidate_filter: tuple[float, float] | None = None,
) -> AcquisitionProfile:
    base = built_in_acquisition_profile()
    return validate_acquisition_profile(replace(
        base,
        region_search=replace(
            base.region_search,
            search_range_cm1=requested,
            fallback_region_cm1=fallback,
            candidate_filter_cm1=candidate_filter,
        ),
    ))


def _candidate(center: float, candidate_id: str = "candidate") -> PeakCandidate:
    return PeakCandidate(
        candidate_id=candidate_id,
        center_cm1=center,
        prominence=1.0,
        width_cm1=2.0,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
    )


def _candidate_set(
    profile: AcquisitionProfile,
    candidates: tuple[PeakCandidate, ...] = (),
    native: tuple[float, float] = (2200.0, 2280.0),
) -> CandidateSet:
    return CandidateSet(
        search_range_cm1=native,
        candidates=candidates,
        config=profile.discovery,
        record_ids=("sample.asc",),
    )


def _suggestions_and_reason(
    profile: AcquisitionProfile,
    candidates: CandidateSet,
) -> tuple[tuple[SelectedRegion, ...], object]:
    suggestions = pipeline._suggest_staged_regions(profile, candidates)
    draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=candidates,
        suggested_regions=suggestions,
        preprocessing_provenance={},
    )
    result = pipeline._staged_draft_result([], draft)
    return suggestions, result.diagnostics.get("region_suggestion_empty_reason")


@pytest.mark.parametrize(
    ("requested", "center", "expected"),
    [
        ((2180.0, 2240.0), 2220.0, (2200.0, 2240.0)),
        ((2240.0, 2300.0), 2260.0, (2240.0, 2280.0)),
        ((2225.0, 2255.0), 2240.0, (2225.0, 2255.0)),
        ((2180.0, 2300.0), 2240.0, (2220.0, 2260.0)),
        ((2220.0, 2260.0), 2220.0, (2220.0, 2240.0)),
        ((2220.0, 2260.0), 2260.0, (2240.0, 2260.0)),
    ],
)
def test_candidate_windows_stay_inside_requested_native_intersection(
    requested: tuple[float, float],
    center: float,
    expected: tuple[float, float],
) -> None:
    profile = _profile(requested)
    candidates = _candidate_set(profile, (_candidate(center),))

    suggestions, reason = _suggestions_and_reason(profile, candidates)

    assert len(suggestions) == 1
    assert suggestions[0].bounds_cm1 == expected
    assert suggestions[0].candidate_ids == ("candidate",)
    assert reason is None


@pytest.mark.parametrize(
    "requested",
    [(2140.0, 2180.0), (2160.0, 2200.0), (2280.0, 2320.0), (2300.0, 2340.0)],
)
@pytest.mark.parametrize("has_candidates", [False, True])
def test_disjoint_or_touching_domain_has_no_suggestion_or_fallback(
    requested: tuple[float, float],
    has_candidates: bool,
) -> None:
    profile = _profile(requested)
    candidates = _candidate_set(
        profile, (_candidate(2240.0),) if has_candidates else (),
    )

    suggestions, reason = _suggestions_and_reason(profile, candidates)

    assert suggestions == ()
    assert reason == "empty_native_request_intersection"


def test_outside_only_candidates_do_not_activate_fallback() -> None:
    profile = _profile((2220.0, 2260.0), fallback=(2230.0, 2250.0))
    candidates = _candidate_set(profile, (
        _candidate(2210.0, "left"), _candidate(2270.0, "right"),
    ))

    suggestions, reason = _suggestions_and_reason(profile, candidates)

    assert suggestions == ()
    assert reason == "no_candidate_in_intersection"


def test_suggestion_filter_preserves_full_candidate_evidence() -> None:
    profile = _profile((2220.0, 2260.0))
    candidates = _candidate_set(profile, (
        _candidate(2270.0, "right"), _candidate(2240.0, "middle"),
        _candidate(2210.0, "left"),
    ))
    original_candidates = asdict(candidates)
    profile_hash = acquisition_profile_sha256(profile)

    suggestions, reason = _suggestions_and_reason(profile, candidates)

    assert len(suggestions) == 1
    assert suggestions[0].candidate_ids == ("middle",)
    assert asdict(candidates) == original_candidates
    assert acquisition_profile_sha256(profile) == profile_hash
    assert reason is None


def test_broad_overlap_merge_is_clamped_without_losing_member_ids() -> None:
    profile = _profile((1970.0, 2120.0))
    broad = replace(_candidate(2060.0, "broad"), width_cm1=40.0, flags=("suspected_overlap",))
    candidates = _candidate_set(
        profile,
        (_candidate(1990.0, "left"), _candidate(2040.0, "middle"), broad),
        native=(1700.0, 2600.0),
    )

    suggestions, reason = _suggestions_and_reason(profile, candidates)

    assert len(suggestions) == 1
    assert suggestions[0].bounds_cm1 == (1970.0, 2120.0)
    assert suggestions[0].candidate_ids == ("left", "middle", "broad")
    assert reason is None


def test_observation_driven_growth_stops_at_the_intersection() -> None:
    profile = _profile((2215.0, 2265.0))
    candidate = replace(_candidate(2240.0), observations=(PeakObservation(
        record_id="sample.asc", sample_index=40, center_cm1=2240.0,
        prominence=1.0, width_cm1=2.0, left_base_cm1=2190.0,
        right_base_cm1=2290.0, plateau_width_cm1=None,
    ),))
    candidates = _candidate_set(profile, (candidate,))

    suggestions, reason = _suggestions_and_reason(profile, candidates)

    assert len(suggestions) == 1
    assert suggestions[0].bounds_cm1 == (2215.0, 2265.0)
    assert reason is None


@pytest.mark.parametrize(
    ("fallback", "expected"),
    [
        ((2230.0, 2250.0), (2230.0, 2250.0)),
        ((2180.0, 2240.0), (2220.0, 2240.0)),
        ((2240.0, 2300.0), (2240.0, 2260.0)),
        ((2180.0, 2300.0), (2220.0, 2260.0)),
    ],
)
def test_zero_candidate_fallback_keeps_only_positive_intersection(
    fallback: tuple[float, float],
    expected: tuple[float, float],
) -> None:
    profile = _profile((2220.0, 2260.0), fallback=fallback)
    candidates = _candidate_set(profile)

    suggestions, reason = _suggestions_and_reason(profile, candidates)

    assert len(suggestions) == 1
    region = suggestions[0]
    assert region.bounds_cm1 == expected
    assert region.candidate_ids == ()
    payload = {
        "profile_id": profile.profile_id,
        "bounds_cm1": expected,
        "candidate_ids": (),
        "origin": "no_candidate_fallback",
    }
    assert region.region_id == f"fallback-{canonical_sha256(payload)[:12]}"
    assert reason is None


@pytest.mark.parametrize("fallback", [(2100.0, 2180.0), (2180.0, 2220.0), (2260.0, 2300.0)])
def test_disjoint_or_touching_fallback_has_an_explicit_empty_reason(
    fallback: tuple[float, float],
) -> None:
    profile = _profile((2220.0, 2260.0), fallback=fallback)

    suggestions, reason = _suggestions_and_reason(profile, _candidate_set(profile))

    assert suggestions == ()
    assert reason == "no_usable_fallback"


def test_empty_explicit_filter_still_forbids_a_contained_fallback() -> None:
    profile = _profile(
        (2220.0, 2260.0), fallback=(2230.0, 2250.0),
        candidate_filter=(2230.0, 2250.0),
    )

    suggestions, reason = _suggestions_and_reason(profile, _candidate_set(profile))

    assert suggestions == ()
    assert reason == "no_candidate_in_intersection"


def test_explicit_selection_is_not_reported_as_a_range_failure() -> None:
    base = _profile((2300.0, 2340.0))
    profile = replace(base, region_search=replace(base.region_search, selection_policy="explicit"))

    suggestions, reason = _suggestions_and_reason(profile, _candidate_set(profile))

    assert suggestions == ()
    assert reason is None


def _stale_assessment_case(
    *, recommended: bool,
) -> tuple[list[SpectralRecord], AnalysisConfig, AnalysisPlanDraft]:
    base = _profile((1900.0, 2350.0))
    profile = validate_acquisition_profile(replace(
        base,
        discovery=replace(
            base.discovery,
            baseline=BaselineSpec(
                method="endpoint", parameters=freeze_json_mapping({}),
                context_pad_cm1=25.0, provider="project_endpoint",
                provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            ),
            challengers=replace(base.discovery.challengers, enabled=False, methods=()),
        ),
    ))
    config = AnalysisConfig(
        base_dir="C:/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        spectrum_normalization="none", despike_enabled=False, verbose=False,
    )
    x = np.linspace(1905.0, 2125.0, 251)
    records = [
        SpectralRecord(
            f"C:/synthetic/SPOTA1/{index}.asc", None, index * 0.1,
            index, "SPOTA1", "A", x,
            600.0 + 100.0 * np.exp(-0.5 * ((x - 2015.0 - index * 0.02) / 14.0) ** 2),
            {},
        )
        for index in range(3)
    ]
    candidate = _candidate(2015.0)
    region = SelectedRegion(
        "band", (1930.0, 2100.0), (candidate.candidate_id,), "manual", "Selected band.",
    )
    choice = ModelChoice("pseudo_voigt", 1)
    assessment = ModelAssessment(
        choice, len(records), 100, 5, 10.0, 20.0, 21.0, 22.0, 10.0,
        recommended, () if recommended else ("component_width_outside_limits",), (),
        fit_status="fit_success",
    )
    recommendation = ComponentRecommendation(
        region.region_id, "recommended" if recommended else "no_eligible_model",
        choice if recommended else None,
        (
            assessment,
            replace(
                assessment, choice=ModelChoice("asymmetric_pseudo_voigt", 1),
                eligible=False, rejection_reasons=("component_width_outside_limits",),
            ),
        ),
        "Cached assessment.",
        assessment_input_sha256="f" * 64,
    )
    decisions = (
        FinalRegionDecision(
            region.region_id, choice, "analyst_accept", None,
            "reviewer", "2026-09-01T00:00:00Z",
        ),
    ) if recommended else ()
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile,
        candidates=CandidateSet(
            (1905.0, 2125.0), (candidate,), profile.discovery,
            tuple(record.filepath for record in records),
            record_digests=record_content_digests(records),
        ),
        selected_regions=(region,), recommendations=(recommendation,),
        partial_decisions=decisions,
        preprocessing_provenance=pipeline._staged_preprocessing_provenance(config),
    )
    return records, config, draft


@pytest.mark.parametrize("recommended", (False, True), ids=("independent_fallback", "final_fit"))
def test_stale_assessment_input_returns_authoritative_reason(
    monkeypatch: pytest.MonkeyPatch, recommended: bool,
) -> None:
    records, config, draft = _stale_assessment_case(recommended=recommended)

    def unexpected_fit(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A stale assessment must return before any model fitting.")

    monkeypatch.setattr(pipeline, "_run_staged_final_fits", unexpected_fit)
    monkeypatch.setattr(pipeline, "compare_voltage_independent_band", unexpected_fit)
    plan = resolve_analysis_plan(draft) if recommended else draft
    result = pipeline.run_analysis_on_records(records, config, plan)

    assert result.draft is not None
    assert result.draft.lifecycle == "regions_selected"
    assert result.draft.selected_regions == draft.selected_regions
    assert result.plan is None and not result.region_results
    assert not result.voltage_independent_results
    assert result.diagnostics["assessment_invalidation_reason"] == "assessment_input_mismatch"
    assert "region_suggestion_empty_reason" not in result.diagnostics


def test_ordinary_region_selection_does_not_report_stale_assessment() -> None:
    records, _, assessed = _stale_assessment_case(recommended=False)
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=assessed.acquisition_profile,
        candidates=assessed.candidates,
        selected_regions=assessed.selected_regions,
        preprocessing_provenance=assessed.preprocessing_provenance,
    )

    result = pipeline._staged_draft_result(records, selected)

    assert "assessment_invalidation_reason" not in result.diagnostics
