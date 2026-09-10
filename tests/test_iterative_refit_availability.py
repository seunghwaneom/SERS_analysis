from dataclasses import replace

import pytest

from sers_core.config import (
    build_analysis_plan_draft,
    can_iterative_refit_region,
    iterative_refit_region,
)
from sers_core.types import is_numerically_recoverable
from test_local_gui_workflow import _numerically_recoverable_draft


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
def test_mixed_optimizer_and_quality_failures_can_request_refit(reasons: tuple[str, ...]) -> None:
    # Given the mixed failure classes observed in the saved user assessment.
    template = _numerically_recoverable_draft()
    recommendation = template.recommendations[0]
    assessment = replace(
        recommendation.assessments[0],
        fit_status="fit_success",
        rejection_reasons=reasons,
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=template.acquisition_profile,
        candidates=template.candidates,
        selected_regions=template.selected_regions,
        recommendations=(replace(
            recommendation,
            assessments=(assessment, *recommendation.assessments[1:]),
        ),),
        preprocessing_provenance=template.preprocessing_provenance,
    )

    # When requesting more numerical effort on the same rejected region.
    assert can_iterative_refit_region(draft, "region-1")
    requested = iterative_refit_region(draft, "region-1")

    # Then retry permission does not waive quality gates or confirm a model.
    assert requested.selected_regions == draft.selected_regions
    assert requested.candidates == draft.candidates
    assert requested.partial_decisions == ()
    assert requested.recommendations == ()
    assert requested.lifecycle == "regions_selected"
    assert not assessment.eligible
    assert assessment.rejection_reasons == reasons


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
def test_quality_only_or_acquisition_blockers_do_not_gain_retry_permission(
    reasons: tuple[str, ...],
) -> None:
    # Given no genuine numerical cause, or a separate immutable/unknown blocker.
    template = _numerically_recoverable_draft().recommendations[0].assessments[0]
    assessment = replace(template, fit_status="fit_success", rejection_reasons=reasons)

    # When the shared policy classifies the rejected fit.
    permitted = is_numerically_recoverable(assessment)

    # Then these exclusions retain the original bounded-recovery policy.
    assert not permitted
