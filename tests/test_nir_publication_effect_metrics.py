from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Literal, assert_never

import pytest

from sers_core import pipeline

if TYPE_CHECKING:
    from sers_core.nir_publication_effect_types import (
        EffectScoringInput, EffectValidationScore,
    )


def _scorer() -> Callable[[EffectScoringInput], EffectValidationScore]:
    return pipeline.score_publication_voltage_effects


@pytest.mark.parametrize(
    ("fault", "expected"),
    (
        ("null_case", "analysis_case_mismatch"),
        ("known_case", "analysis_case_mismatch"),
        ("null_level", "analysis_interval_mismatch"),
        ("known_level", "analysis_interval_mismatch"),
        ("duplicate_null", "duplicate_cohort"),
        ("duplicate_known", "duplicate_cohort"),
        ("excess_null", "excess_cohorts"),
        ("excess_known", "excess_cohorts"),
        ("truth_count", "known_truth_count_mismatch"),
        ("duplicate_truth", "duplicate_known_truth"),
        ("unknown_prediction", "unknown_truth_cohort"),
    ),
)
def test_scoring_rejects_count_identity_or_level_violations(
    fault: Literal[
        "null_case", "known_case", "null_level", "known_level",
        "duplicate_null", "duplicate_known", "excess_null", "excess_known",
        "truth_count", "duplicate_truth", "unknown_prediction",
    ],
    expected: str,
) -> None:
    # Given: a valid request altered at exactly one scoring boundary.
    scorer = _scorer()
    infer = pipeline.infer_publication_voltage_effects
    from nir_publication_effect_fixture import observations, protocol, truth
    from sers_core.nir_publication_effect_types import (
        CohortId, EffectInputError, EffectScoringInput,
    )

    declared = protocol()
    null = infer(
        observations(effects=(0.0, 0.0, 0.0, 0.0)),
        declared.null_case,
        declared.interval_level,
    )
    known = infer(observations(), declared.known_case, declared.interval_level)
    truths = (truth(),)
    match fault:
        case "null_case":
            null = replace(null, case_id="other-null")
        case "known_case":
            known = replace(known, case_id="other-known")
        case "null_level":
            null = replace(null, interval_level=0.95)
        case "known_level":
            known = replace(known, interval_level=0.95)
        case "duplicate_null":
            null = replace(null, cohorts=(null.cohorts[0], null.cohorts[0]))
        case "duplicate_known":
            known = replace(known, cohorts=(known.cohorts[0], known.cohorts[0]))
        case "excess_null":
            extra = replace(null.cohorts[0], cohort_id=CohortId("null-extra"))
            null = replace(null, cohorts=(*null.cohorts, extra))
        case "excess_known":
            extra = replace(known.cohorts[0], cohort_id=CohortId("known-extra"))
            known = replace(known, cohorts=(*known.cohorts, extra))
        case "truth_count":
            truths = ()
        case "duplicate_truth":
            declared = protocol(known_cohorts=2)
            truths = (truth(), truth())
        case "unknown_prediction":
            unknown = replace(
                known.cohorts[0], cohort_id=CohortId("unknown-known"),
            )
            known = replace(known, cohorts=(unknown,))
        case unreachable:
            assert_never(unreachable)

    # When/Then: malformed scoring input is rejected rather than miscounted.
    with pytest.raises(EffectInputError) as raised:
        scorer(EffectScoringInput(null, known, truths, declared))
    assert raised.value.code == expected


def test_wrong_direction_unsupported_and_missing_effects_fail_recovery() -> None:
    # Given: estimates completed before truth is supplied to the scoring seam.
    scorer = _scorer()
    infer = pipeline.infer_publication_voltage_effects
    from nir_publication_effect_fixture import case, observations, protocol, truth
    from sers_core.nir_publication_effect_types import EffectScoringInput

    null = infer(
        observations(effects=(0.0, 0.0, 0.0, 0.0), spot_offsets=(0.0, 0.0, 0.0)),
        case("null_voltage_effect"), 0.9875,
    )
    known = infer(observations(effects=(-8.0, -4.0, -0.4, -0.8)), case(), 0.9875)
    rows = list(observations(cohort="missing", effects=(-8.0, -4.0, -0.4, -0.8)))
    rows[0] = replace(rows[0], values=replace(rows[0].values, area=None))
    missing = infer(tuple(rows), case(), 0.9875)
    combined = replace(known, cohorts=known.cohorts + missing.cohorts)

    # When: opposite truth and an unsupported required contrast are scored.
    score = scorer(EffectScoringInput(
        null,
        combined,
        (truth(), truth("missing"), truth("absent")),
        protocol(known_cohorts=3),
    ))

    # Then: wrong, unsupported, and absent predictions all fail retained truth.
    metric = score.metrics[2]
    assert metric.metric_id == "known_change_recovery_lower_min"
    assert all(item.successes == 0 for item in metric.denominators)
    center = next(item for item in metric.denominators if item.label == "center_cm1")
    area = next(item for item in metric.denominators if item.label == "area")
    assert (center.total, center.unsupported) == (3, 1)
    assert (area.total, area.unsupported) == (3, 2)
    assert metric.passed is False


def test_null_metrics_include_any_quantity_and_exact_sign_symmetry() -> None:
    # Given: ten null declarations balanced equally by sign.
    scorer = _scorer()
    infer = pipeline.infer_publication_voltage_effects
    from nir_publication_effect_fixture import case, observations, protocol, truth
    from sers_core.nir_publication_effect_types import EffectScoringInput

    cohorts = []
    for index in range(10):
        sign = -1.0 if index < 5 else 1.0
        result = infer(
            observations(
                cohort=f"null-{index}",
                effects=(8.0 * sign, 0.0, 0.0, 0.0),
                spot_offsets=(-0.2, 0.0, 0.2),
            ),
            case("null_voltage_effect", 10), 0.9875,
        )
        cohorts.extend(result.cohorts)
    null = replace(result, cohorts=tuple(cohorts))
    known = infer(observations(), case(), 0.9875)

    # When: the three and only three frozen metrics are calculated.
    score = scorer(EffectScoringInput(
        null, known, (truth(),), protocol(null_cohorts=10),
    ))

    # Then: exact binomial symmetry and cohort-level any-quantity accounting are explicit.
    assert tuple(item.metric_id for item in score.metrics) == (
        "null_effect_upper_max", "null_sign_symmetry_p",
        "known_change_recovery_lower_min",
    )
    assert score.metrics[1].value == 1.0
    null_denominators = score.metrics[0].denominators
    any_quantity = next(item for item in null_denominators if item.label == "any_quantity")
    assert (any_quantity.successes, any_quantity.total, any_quantity.unsupported) == (10, 10, 0)


def test_exact_frozen_protocol_drives_all_three_decisions() -> None:
    # Given: complete null and known-change denominators under the frozen protocol.
    scorer = _scorer()
    infer = pipeline.infer_publication_voltage_effects
    from pathlib import Path

    from nir_publication_effect_fixture import observations, truth
    from sers_core.nir_publication_effect_protocol import load_effect_protocol
    from sers_core.nir_publication_effect_types import EffectScoringInput

    protocol = load_effect_protocol(Path("artifacts/nir-publication/frozen-protocol.json"))
    null = infer(
        tuple(
            row
            for index in range(protocol.null_case.cohorts)
            for row in observations(
                cohort=f"null-{index}",
                effects=(0.0, 0.0, 0.0, 0.0),
                spot_offsets=(0.0, 0.0, 0.0),
                grid=protocol.null_case.voltage_grid_v,
            )
        ),
        protocol.null_case,
        protocol.interval_level,
    )
    known = infer(
        tuple(
            row
            for index in range(protocol.known_case.cohorts)
            for row in observations(
                cohort=f"known-{index}",
                grid=protocol.known_case.voltage_grid_v,
            )
        ),
        protocol.known_case,
        protocol.interval_level,
    )
    truths = tuple(
        truth(cohort=f"known-{index}")
        for index in range(protocol.known_case.cohorts)
    )

    # When: decisions consume the validated thresholds and levels.
    score = scorer(EffectScoringInput(null, known, truths, protocol))

    # Then: the three exact frozen acceptance comparisons pass.
    assert tuple(item.passed for item in score.metrics) == (True, True, True)
    assert tuple(item.threshold for item in score.metrics) == (0.08, 0.01, 0.8)
