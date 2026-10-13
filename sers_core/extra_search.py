"""Pure comparisons between an assessed plan and an explicit extra search."""

from __future__ import annotations

from math import isfinite

from .types import AnalysisPlanDraft, ComponentRecommendation, ModelAssessment, ModelChoice


EXTRA_SEARCH_SCHEMA = "sers-extra-search/v1"


def _finite_or_none(value: float | None) -> float | None:
    """Return a JSON-safe finite float, or ``None`` for unavailable values."""
    if value is None:
        return None
    number = float(value)
    return number if isfinite(number) else None


def _choice_payload(choice: ModelChoice | None) -> dict[str, object] | None:
    if choice is None:
        return None
    return {
        "family": choice.family,
        "component_count": choice.component_count,
    }


def _start_evidence(assessment: ModelAssessment) -> list[dict[str, object]]:
    """Project only the converged-start warning evidence for a model."""
    return [
        {
            "code": item.code,
            "subject": item.subject,
            "quantity": item.quantity,
            "observed": _finite_or_none(item.observed),
            "lower": _finite_or_none(item.lower),
            "upper": _finite_or_none(item.upper),
            "status": item.status,
        }
        for item in assessment.warning_evidence
        if item.code == "multi_start_no_common_basin"
    ]


def _assessment_payload(assessment: ModelAssessment | None) -> dict[str, object] | None:
    if assessment is None:
        return None
    return {
        "neg2_log_likelihood": _finite_or_none(assessment.neg2_log_likelihood),
        "aicc": _finite_or_none(assessment.aicc),
        "warning_codes": list(assessment.warning_codes),
        "start_evidence": _start_evidence(assessment),
    }


def _recommendations_by_region(
    plan: AnalysisPlanDraft,
) -> dict[str, ComponentRecommendation]:
    return {recommendation.region_id: recommendation for recommendation in plan.recommendations}


def _assessments_by_model(
    recommendation: ComponentRecommendation | None,
) -> dict[tuple[str, int], ModelAssessment]:
    if recommendation is None:
        return {}
    return {
        (assessment.choice.family, assessment.choice.component_count): assessment
        for assessment in recommendation.assessments
    }


def _ordered_region_ids(
    prior: AnalysisPlanDraft,
    new: AnalysisPlanDraft,
) -> list[str]:
    region_ids = [region.region_id for region in prior.selected_regions]
    seen = set(region_ids)
    for recommendation in (*prior.recommendations, *new.recommendations):
        if recommendation.region_id not in seen:
            region_ids.append(recommendation.region_id)
            seen.add(recommendation.region_id)
    return region_ids


def _ordered_model_keys(
    prior: ComponentRecommendation | None,
    new: ComponentRecommendation | None,
) -> list[tuple[str, int]]:
    model_keys: list[tuple[str, int]] = []
    for recommendation in (prior, new):
        if recommendation is None:
            continue
        for assessment in recommendation.assessments:
            key = (assessment.choice.family, assessment.choice.component_count)
            if key not in model_keys:
                model_keys.append(key)
    return model_keys


def _classification(
    prior: float | None,
    new: float | None,
) -> tuple[str, float | None]:
    if prior is None or new is None:
        return "not_comparable", None
    tolerance = 1e-6 * max(1.0, abs(prior))
    if new < prior - tolerance:
        classification = "improved"
    elif new > prior + tolerance:
        classification = "worse"
    else:
        classification = "unchanged"
    return classification, _finite_or_none(new - prior)


def compare_extra_search(
    prior: AnalysisPlanDraft,
    new: AnalysisPlanDraft,
    *,
    factor: int,
    prior_plan_sha256: str,
    prior_fit_attempts: int,
    prior_fit_maxfev: int,
) -> dict[str, object]:
    """Compare the assessment evidence before and after an extra search."""
    if factor < 2:
        raise ValueError("Extra-search factor must be at least 2.")

    prior_region_ids = {region.region_id for region in prior.selected_regions}
    new_region_ids = {region.region_id for region in new.selected_regions}
    if prior_region_ids != new_region_ids:
        raise ValueError("Extra-search plans must select the same region ids.")

    prior_recommendations = _recommendations_by_region(prior)
    new_recommendations = _recommendations_by_region(new)
    summary = {
        "improved": 0,
        "unchanged": 0,
        "worse": 0,
        "not_comparable": 0,
        "recommendations_changed": 0,
    }
    regions: list[dict[str, object]] = []

    for region_id in _ordered_region_ids(prior, new):
        prior_recommendation = prior_recommendations.get(region_id)
        new_recommendation = new_recommendations.get(region_id)
        prior_choice = (
            None if prior_recommendation is None else prior_recommendation.recommendation
        )
        new_choice = (
            None if new_recommendation is None else new_recommendation.recommendation
        )
        recommendation_changed = prior_choice != new_choice
        if recommendation_changed:
            summary["recommendations_changed"] += 1

        prior_models = _assessments_by_model(prior_recommendation)
        new_models = _assessments_by_model(new_recommendation)
        models: list[dict[str, object]] = []
        for family, component_count in _ordered_model_keys(
            prior_recommendation,
            new_recommendation,
        ):
            prior_assessment = prior_models.get((family, component_count))
            new_assessment = new_models.get((family, component_count))
            prior_neg2 = _finite_or_none(
                None
                if prior_assessment is None
                else prior_assessment.neg2_log_likelihood
            )
            new_neg2 = _finite_or_none(
                None if new_assessment is None else new_assessment.neg2_log_likelihood
            )
            classification, delta = _classification(prior_neg2, new_neg2)
            summary[classification] += 1
            models.append(
                {
                    "family": family,
                    "component_count": component_count,
                    "prior": _assessment_payload(prior_assessment),
                    "new": _assessment_payload(new_assessment),
                    "delta_neg2_log_likelihood": delta,
                    "classification": classification,
                }
            )

        regions.append(
            {
                "region_id": region_id,
                "prior_recommendation": _choice_payload(prior_choice),
                "new_recommendation": _choice_payload(new_choice),
                "recommendation_changed": recommendation_changed,
                "models": models,
            }
        )

    return {
        "schema": EXTRA_SEARCH_SCHEMA,
        "factor": factor,
        "prior_plan_sha256": prior_plan_sha256,
        "prior_plan_content_sha256": prior.content_sha256,
        "new_plan_content_sha256": new.content_sha256,
        "fit_attempts": {
            "prior": prior_fit_attempts,
            "new": prior_fit_attempts * factor,
        },
        "fit_maxfev": {
            "prior": prior_fit_maxfev,
            "new": prior_fit_maxfev * factor,
        },
        "regions": regions,
        "summary": summary,
    }
