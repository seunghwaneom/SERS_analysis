from __future__ import annotations

import re
from pathlib import Path

from sers_core.rejection_catalog import (
    REJECTION_CATALOG,
    RejectionInfo,
    describe_rejection,
)
from sers_core.types import (
    FAILED_FIT_DOWNSTREAM_REASONS,
    NUMERICAL_RECOVERY_REASONS,
)

_FITTERS = Path(__file__).resolve().parents[1] / "sers_core" / "fitters.py"
_LITERAL_CALL = re.compile(
    r'(?:reject|additional_rejections\.append|flags\.append)\("([a-z0-9_]+)"\)'
)


def _codes_emitted_by_fitters() -> frozenset[str]:
    source = _FITTERS.read_text(encoding="utf-8")
    return frozenset(_LITERAL_CALL.findall(source))


def test_every_code_emitted_by_fitters_is_catalogued() -> None:
    emitted = _codes_emitted_by_fitters()
    assert emitted, "regex found no rejection literals; check the pattern"
    missing = sorted(emitted - set(REJECTION_CATALOG))
    assert not missing, f"uncatalogued rejection codes: {missing}"


def test_recovery_policy_codes_are_catalogued() -> None:
    policy = NUMERICAL_RECOVERY_REASONS | FAILED_FIT_DOWNSTREAM_REASONS
    missing = sorted(policy - set(REJECTION_CATALOG))
    assert not missing


def test_numerical_category_matches_recovery_policy_exactly() -> None:
    numerical = {
        code for code, info in REJECTION_CATALOG.items() if info.category == "numerical"
    }
    assert numerical == set(NUMERICAL_RECOVERY_REASONS)


def test_every_entry_has_korean_label_explanation_and_action() -> None:
    for code, info in REJECTION_CATALOG.items():
        assert info.code == code
        assert info.label_ko.strip()
        assert info.explanation_ko.strip()
        assert info.suggested_action_ko.strip()
        assert info.label_en.strip()
        assert info.explanation_en.strip()
        assert info.suggested_action_en.strip()


def test_language_aware_properties_follow_the_active_language(request) -> None:
    from sers_core.rejection_catalog import (
        CATEGORY_LABEL_KO,
        category_label,
    )

    info = describe_rejection("width_out_of_bounds")
    assert info.label == info.label_en == "Width out of bounds"
    assert info.explanation == info.explanation_en
    assert info.suggested_action == info.suggested_action_en
    assert category_label("quality") == "Parameter quality"
    assert set(CATEGORY_LABEL_KO) == {
        "numerical", "quality", "downstream", "structural", "data", "residual", "unknown",
    }
    assert all(category_label(category) for category in CATEGORY_LABEL_KO)
    request.getfixturevalue("korean_interface")
    assert info.label == info.label_ko
    assert info.explanation == info.explanation_ko
    assert info.suggested_action == info.suggested_action_ko
    assert category_label("quality") == CATEGORY_LABEL_KO["quality"] == "매개변수 품질"


def test_v2_recommendation_and_record_warnings_have_korean_catalog_entries() -> None:
    from sers_core.fitters import recommend_region_model
    from sers_core.types import ModelAssessment, ModelChoice

    choices = (ModelChoice("pseudo_voigt", 1), ModelChoice("asymmetric_pseudo_voigt", 1))
    assessments = tuple(ModelAssessment(
        choice=choice, record_count=1, n_points=40, n_parameters=4,
        neg2_log_likelihood=10.0, aic=15.0, aicc=20.0 + index,
        bic=25.0 - index, covariance_condition=None, eligible=True,
        rejection_reasons=(), residuals=(), fit_status="fit_success",
        warning_codes=("active_parameter_bound", "covariance_unavailable"),
    ) for index, choice in enumerate(choices))
    recommendation = recommend_region_model("region-a", assessments, baseline_sensitive=True,
                                            near_crossing_warning=True)
    codes = set(recommendation.warning_codes)
    codes.update(code for assessment in assessments for code in assessment.warning_codes)
    assert codes <= set(REJECTION_CATALOG)
    assert all(describe_rejection(code).category != "unknown" for code in codes)
    assert all(describe_rejection(code).label_ko for code in codes)


def test_unknown_code_degrades_to_visible_raw_code() -> None:
    info = describe_rejection("fixture_ineligible")
    assert isinstance(info, RejectionInfo)
    assert info.code == "fixture_ineligible"
    assert info.category == "unknown"
    assert "fixture_ineligible" in info.label_en
    assert "fixture_ineligible" in info.label_ko
    assert "fixture_ineligible" in info.label
    assert info.explanation_en.strip() and info.suggested_action_en.strip()
