from dataclasses import replace

import pytest

import sers_core.config as plan_config
from sers_core.config import build_analysis_plan_draft
from tests.test_staged_plan import candidate_set, profile, recommendation, region


@pytest.mark.parametrize(
    "reasons",
    [
        (
            "width_out_of_bounds",
            "insufficient_component_separation",
            "multi_start_no_common_basin",
            "component_identity_ambiguous",
        ),
        (
            "multi_start_no_common_basin",
            "below_minimum_prominence",
            "center_at_or_outside_bound",
            "width_out_of_bounds",
            "ill_conditioned_covariance",
            "multi_start_excess_center_spread",
            "active_parameter_bound",
            "component_identity_ambiguous",
        ),
        (
            "below_minimum_prominence",
            "width_out_of_bounds",
            "insufficient_component_separation",
            "multi_start_excess_center_spread",
            "component_identity_ambiguous",
        ),
        (
            "below_minimum_prominence",
            "width_out_of_bounds",
            "insufficient_component_separation",
            "multi_start_excess_center_spread",
            "multi_start_excess_fwhm_spread",
        ),
    ],
)
def test_mixed_optimizer_and_quality_warnings_never_offer_refit(reasons: tuple[str, ...]) -> None:
    acquisition = profile()
    selected = region()
    current = recommendation(selected.region_id)
    warning = replace(current.assessments[0], warning_codes=reasons)
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=acquisition,
        candidates=candidate_set(acquisition), selected_regions=(selected,),
        recommendations=(replace(current, assessments=(warning, *current.assessments[1:])),),
    )
    assert warning.eligible and warning.fit_status == "fit_success"
    assert warning.rejection_reasons == ()
    assert all(
        not hasattr(plan_config, name)
        for name in (
            "_iterative_refit_requests",
            "iterative_refit_request",
            "iterative_refit_max_rounds",
            "can_iterative_refit_region",
            "iterative_refit_region",
        )
    )
    assert draft.content_sha256 and draft.recommendations[0].assessments[0].warning_codes == reasons


@pytest.mark.parametrize(
    "reasons",
    [
        ("width_out_of_bounds",),
        ("ill_conditioned_covariance",),
        ("possible_saturation", "multi_start_no_common_basin"),
        ("global_ineligible_insufficient_voltage", "multi_start_excess_center_spread"),
        ("unknown_numerical_reason", "multi_start_no_common_basin"),
    ],
)
def test_quality_only_or_acquisition_warnings_remain_fitted(
    reasons: tuple[str, ...],
) -> None:
    acquisition = profile()
    selected = region()
    current = recommendation(selected.region_id)
    warning = replace(current.assessments[0], warning_codes=reasons)
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=acquisition,
        candidates=candidate_set(acquisition), selected_regions=(selected,),
        recommendations=(replace(current, assessments=(warning, *current.assessments[1:])),),
    )
    assessment = draft.recommendations[0].assessments[0]
    assert assessment.eligible and assessment.fit_status == "fit_success"
    assert assessment.rejection_reasons == ()
    assert assessment.warning_codes == reasons
