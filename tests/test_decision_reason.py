from dataclasses import replace
import json

import pytest

from sers_core import config
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.types import AnalysisPlanDraft, ComponentRecommendation
from tests.test_staged_plan import _assessed_draft


def _recommendation() -> ComponentRecommendation:
    original = _assessed_draft().recommendations[0]
    chosen, other = original.assessments
    return replace(original, assessments=(
        replace(chosen, aicc=10.0),
        replace(other, aicc=14.0, eligible=True, fit_status="fit_success", rejection_reasons=(), warning_codes=()),
    ))


def test_build_decision_reason_records_assessment_fields() -> None:
    # Given eligible evidence with an underscore-containing model family.
    recommendation = _recommendation()
    # When an explicit acceptance is recorded.
    reason = config.build_decision_reason(recommendation, "pseudo_voigt_1", "analyst_accept")
    # Then machine-consumed fields record its provenance and evidence.
    tokens = reason.split("; ")
    assert tokens[:3] == ["auto-v2", "analyst_accept", "chosen pseudo_voigt_1 (recommended)"]
    assert tokens[3:] == ["delta_AICc_vs_best_other -4.00", "flags: none", "assessed aaaaaaaa"]


@pytest.mark.parametrize(("chosen", "other", "expected"), [(10.0, 14.0, "-4.00"), (14.0, 10.0, "+4.00"), (10.0, 10.0, "+0.00"), (9.999, 10.0, "+0.00")])
def test_build_decision_reason_uses_best_other_fitted_aicc(
    chosen: float, other: float, expected: str,
) -> None:
    # Given a failed competitor with a better AICc than fitted evidence.
    recommendation = _recommendation()
    first, second = recommendation.assessments
    rejected = replace(first, choice=replace(first.choice, component_count=2), aicc=-100.0, eligible=False, fit_status="fit_failed")
    weaker = replace(second, choice=replace(second.choice, component_count=2), aicc=other + 5.0)
    nonfinite = replace(second, choice=replace(second.choice, component_count=3), aicc=float("-inf"))
    recommendation = replace(recommendation, assessments=(weaker, replace(first, aicc=chosen), nonfinite, replace(second, aicc=other), rejected))
    # When the chosen reason is generated.
    reason = config.build_decision_reason(recommendation, "pseudo_voigt_1", "analyst_accept")
    # Then only fitted alternatives determine the delta and chosen flags.
    assert reason.split("; ")[3:5] == [f"delta_AICc_vs_best_other {expected}", "flags: none"]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), float("-inf")])
def test_build_decision_reason_marks_unavailable_evidence(value: float | None) -> None:
    # Given absent or nonfinite selected evidence and no legacy hash.
    recommendation = _recommendation()
    first, second = recommendation.assessments
    recommendation = replace(recommendation, assessment_input_sha256=None, assessments=(replace(first, aicc=value), second))
    # When generating the reason.
    tokens = config.build_decision_reason(recommendation, "pseudo_voigt_1", "analyst_accept").split("; ")
    # Then no numeric support or hash is fabricated.
    assert tokens[3] == "delta_AICc_vs_best_other unavailable"
    assert tokens[-1] == "assessed unavailable"


def test_build_decision_reason_is_order_independent() -> None:
    # Given reordered competitors and repeated chosen flags.
    recommendation = _recommendation()
    first, second = recommendation.assessments
    first = replace(first, warning_codes=("z", "a", "z"))
    recommendation = replace(recommendation, assessments=(first, second))
    reordered = replace(recommendation, assessments=(second, replace(first, warning_codes=("a", "z"))))
    # When both reasons are generated.
    reason = config.build_decision_reason(recommendation, "pseudo_voigt_1", "analyst_override")
    other = config.build_decision_reason(reordered, "pseudo_voigt_1", "analyst_override")
    # Then ordering and duplication cannot change provenance.
    assert reason == other
    assert reason.split("; ")[4] == "flags: a,z"


@pytest.mark.parametrize(("choice", "origin"), [("missing_1", "analyst_accept"), ("asymmetric_pseudo_voigt_1", "analyst_accept"), ("pseudo_voigt_1", "invalid")])
def test_build_decision_reason_rejects_unassessed_or_failed_choice(
    choice: str, origin: str,
) -> None:
    # Given an invalid boundary selection or origin.
    recommendation = _assessed_draft().recommendations[0]
    if choice == "asymmetric_pseudo_voigt_1":
        original, failed = recommendation.assessments
        recommendation = replace(recommendation, assessments=(original, replace(failed, eligible=False, fit_status="fit_failed")))
    # When recording it, then reject rather than invent evidence.
    with pytest.raises(ValueError):
        config.build_decision_reason(recommendation, choice, origin)


def test_accept_recommended_decisions_records_reason() -> None:
    # Given a draft ready for explicit bulk acceptance.
    draft = _assessed_draft()
    # When accepted.
    accepted = config.accept_recommended_decisions(draft, decided_by=None)
    # Then its sole eligible choice has no fabricated alternative delta.
    reason = accepted.partial_decisions[0].override_reason
    assert reason is not None
    assert reason.split("; ")[0:2] == ["auto-v2", "analyst_accept"]
    assert reason.split("; ")[3] == "delta_AICc_vs_best_other -2.00"


def test_generated_reason_round_trips_in_plan() -> None:
    # Given a newly accepted plan.
    accepted = config.accept_recommended_decisions(_assessed_draft(), decided_by=None)
    # When serialized through real plan JSON.
    restored = analysis_plan_from_dict(json.loads(json.dumps(analysis_plan_to_dict(accepted))))
    # Then decisions and semantic identity are unchanged.
    assert restored == accepted
    assert isinstance(restored, AnalysisPlanDraft)
    assert restored.partial_decisions[0].override_reason is not None
