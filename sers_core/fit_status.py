"""Display-only quantification status from published assessments and final fits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .types import FitResult, ModelAssessment, ModelChoice


@dataclass(frozen=True, slots=True)
class FitQuantificationStatus:
    model_comparison: Literal["lowest_finite_aicc", "not_lowest", "no_finite_aicc"]
    optimization: Literal[
        "repeat_convergence_confirmed", "repeat_convergence_not_confirmed"
    ]
    center_quantification: Literal["allowed", "withheld"]
    reasons: tuple[str, ...]


_OPTIMIZATION_WARNINGS = frozenset({
    "multi_start_no_common_basin",
    "budget_limited_best_finite",
    "multi_start_excess_center_spread",
    "multi_start_excess_fwhm_spread",
})
_CENTER_QUANTIFICATION_WARNINGS = frozenset({
    "multi_start_no_common_basin",
    "multi_start_excess_center_spread",
    "ill_conditioned_covariance",
    "covariance_unavailable",
    "insufficient_component_separation",
    "below_minimum_prominence",
    "nonpositive_height",
    "center_at_or_outside_bound",
    "width_out_of_bounds",
    "component_identity_ambiguous",
    "active_parameter_bound",
})


def assessment_status(
    assessment: ModelAssessment, recommendation: ModelChoice | None,
) -> FitQuantificationStatus:
    """Separate information-criterion ranking from permission to quantify centers."""
    comparison: Literal["lowest_finite_aicc", "not_lowest", "no_finite_aicc"]
    if assessment.aicc is None or not isfinite(assessment.aicc):
        comparison = "no_finite_aicc"
    elif assessment.choice == recommendation:
        comparison = "lowest_finite_aicc"
    else:
        comparison = "not_lowest"
    reasons = tuple(
        code for code in assessment.warning_codes
        if code in _CENTER_QUANTIFICATION_WARNINGS
    )
    if assessment.fit_status == "fit_failed":
        reasons += ("fit_failed",)
    return FitQuantificationStatus(
        model_comparison=comparison,
        optimization=(
            "repeat_convergence_not_confirmed"
            if _OPTIMIZATION_WARNINGS.intersection(assessment.warning_codes)
            else "repeat_convergence_confirmed"
        ),
        center_quantification="withheld" if reasons else "allowed",
        reasons=reasons,
    )


def final_fit_status(
    fits: Iterable[FitResult],
    assessment: ModelAssessment | None = None,
    recommendation: ModelChoice | None = None,
) -> FitQuantificationStatus:
    """Apply the existing warning policy to the caller's selected final fits.

    Assessment evidence remains valid, but a later final fit can add reasons
    to withhold quantification. Neither convergence nor available local SE
    removes those reasons. No fitted values or uncertainties are recomputed.
    """
    status = (
        assessment_status(assessment, recommendation)
        if assessment is not None else FitQuantificationStatus(
            "no_finite_aicc", "repeat_convergence_confirmed", "allowed", (),
        )
    )
    selected = tuple(fits)
    warnings = tuple(dict.fromkeys(code for fit in selected for code in fit.warnings))
    reasons = tuple(dict.fromkeys((
        *status.reasons,
        *(code for code in warnings if code in _CENTER_QUANTIFICATION_WARNINGS),
        *(("fit_failed",) if any(not fit.success for fit in selected) else ()),
    )))
    return FitQuantificationStatus(
        model_comparison=status.model_comparison,
        optimization=(
            "repeat_convergence_not_confirmed"
            if status.optimization == "repeat_convergence_not_confirmed"
            or _OPTIMIZATION_WARNINGS.intersection(warnings)
            else "repeat_convergence_confirmed"
        ),
        center_quantification="withheld" if reasons else "allowed",
        reasons=reasons,
    )
