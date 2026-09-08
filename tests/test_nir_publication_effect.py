from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, assert_never

import pytest

from sers_core import pipeline

if TYPE_CHECKING:
    from sers_core.nir_publication_effect_types import EffectAnalysis, EffectCase, EffectObservation


def _inferencer() -> Callable[[tuple[EffectObservation, ...], EffectCase, float], EffectAnalysis]:
    return pipeline.infer_publication_voltage_effects


def test_ordinary_span_contrast_has_analytic_effects_and_student_spot_df() -> None:
    # Given: the existing lazy pipeline seam before the fixture-only types.
    infer = _inferencer()
    from nir_publication_effect_fixture import case, observations

    # When: linear center/FWHM changes and relative intensity changes are estimated.
    result = infer(observations(), case(), 0.9875)

    # Then: slope times span is exact and spots, not scans, set Student df.
    quantities = {item.quantity: item for item in result.cohorts[0].quantities}
    assert quantities["center_cm1"].estimate == pytest.approx(8.0)
    assert quantities["fwhm_cm1"].estimate == pytest.approx(4.0)
    assert quantities["height"].estimate == pytest.approx(0.4)
    assert quantities["area"].estimate == pytest.approx(0.8)
    assert quantities["center_cm1"].student_df == 2
    assert len(quantities["center_cm1"].spot_effects) == 3
    assert all(len(item.scan_effects) == 2 for item in quantities["center_cm1"].spot_effects)
    assert quantities["center_cm1"].spot_effects[0].within_spot_scan_sd == pytest.approx(2**0.5 / 10)


def test_positive_and_negative_effects_use_the_same_interval_rule() -> None:
    # Given: mirrored effects with identical variation.
    infer = _inferencer()
    from nir_publication_effect_fixture import case, observations

    # When: both cohorts are estimated independently of truth.
    positive = infer(observations(effects=(8.0, 4.0, 0.4, 0.8)), case(), 0.9875)
    negative = infer(observations(effects=(-8.0, -4.0, -0.4, -0.8)), case(), 0.9875)

    # Then: every declaration mirrors sign and interval magnitude.
    for left, right in zip(positive.cohorts[0].quantities, negative.cohorts[0].quantities, strict=True):
        assert (left.direction, right.direction) == ("positive", "negative")
        assert left.interval == pytest.approx(tuple(-value for value in reversed(right.interval)))


def test_missing_value_retains_records_and_makes_only_quantity_unsupported() -> None:
    # Given: one missing area with all identities and other quantities available.
    infer = _inferencer()
    from nir_publication_effect_fixture import case, observations

    rows = list(observations())
    rows[0] = replace(rows[0], values=replace(rows[0].values, area=None))

    # When: the cohort is inferred.
    cohort = infer(tuple(rows), case(), 0.9875).cohorts[0]

    # Then: its denominator evidence remains while area is unsupported.
    quantities = {item.quantity: item for item in cohort.quantities}
    assert len(cohort.observations) == 18
    assert quantities["area"].direction == "unsupported"
    assert quantities["area"].unsupported_reasons == ("missing_or_unsupported_scan_contrast",)
    assert quantities["center_cm1"].direction == "positive"
    uncertainty = quantities["area"].fitting_uncertainty[0]
    assert uncertainty.record_id == rows[0].record_id
    assert uncertainty.reference_record_id == rows[0].reference_record_id


@pytest.mark.parametrize(
    "fault",
    ("duplicate_record", "inconsistent_scan_reference"),
)
def test_inference_rejects_duplicate_or_inconsistent_scan_input(
    fault: Literal["duplicate_record", "inconsistent_scan_reference"],
) -> None:
    # Given: one malformed identity or repeated within-scan reference.
    infer = _inferencer()
    from nir_publication_effect_fixture import case, observations
    from sers_core.nir_publication_effect_types import EffectInputError

    rows = list(observations())
    match fault:
        case "duplicate_record":
            rows.append(rows[0])
        case "inconsistent_scan_reference":
            rows[1] = replace(
                rows[1],
                reference_values=replace(
                    rows[1].reference_values,
                    center_cm1=101.0,
                ),
            )
        case unreachable:
            assert_never(unreachable)

    # When/Then: inference rejects the malformed boundary before estimation.
    with pytest.raises(EffectInputError) as raised:
        infer(tuple(rows), case(), 0.9875)
    assert raised.value.code == fault


def test_no_change_data_declares_no_effect() -> None:
    # Given: exact no-change values at every voltage and repeat.
    infer = _inferencer()
    from nir_publication_effect_fixture import case, observations

    # When: the simultaneous intervals are formed.
    cohort = infer(
        observations(effects=(0.0, 0.0, 0.0, 0.0), spot_offsets=(0.0, 0.0, 0.0)),
        case(), 0.9875,
    ).cohorts[0]

    # Then: zero is retained rather than forced into either direction.
    assert all(item.direction == "none" for item in cohort.quantities)
    assert all(item.interval == pytest.approx((0.0, 0.0)) for item in cohort.quantities)


def test_frozen_protocol_supplies_exact_levels_counts_and_thresholds() -> None:
    # Given: the existing pipeline seam and immutable published protocol.
    _inferencer()
    from sers_core.nir_publication_effect_protocol import load_effect_protocol

    # When: the effect cases are parsed through self-hash validation.
    protocol = load_effect_protocol(Path("artifacts/nir-publication/frozen-protocol.json"))

    # Then: no metric threshold, denominator, grid, or level is substituted.
    assert protocol.interval_level == 0.9875
    assert protocol.wilson_level == 0.95
    assert (protocol.null_case.cohorts, protocol.known_case.cohorts) == (400, 80)
    assert protocol.null_case.voltage_grid_v == tuple(value / 10 for value in range(-4, 5))
    assert {item.metric_id: item.threshold for item in protocol.metric_specs} == {
        "null_effect_upper_max": 0.08,
        "null_sign_symmetry_p": 0.01,
        "known_change_recovery_lower_min": 0.8,
    }
