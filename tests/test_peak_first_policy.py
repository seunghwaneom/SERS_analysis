from __future__ import annotations

import pytest

from sers_core.fitters import assessment_policy_for_selected_peaks
from sers_core.types import ModelChoice, SelectedRegion


def _region(count: int) -> SelectedRegion:
    return SelectedRegion(
        region_id="region-policy",
        bounds_cm1=(2218.0, 2252.0),
        candidate_ids=tuple(f"candidate-{index}" for index in range(count)),
        selection_origin="manual",
        rationale="Selected candidates bound the automatic component search.",
    )


@pytest.mark.parametrize("count", (1, 2, 3, 5, 8))
def test_candidate_pool_compares_every_count_and_family(count: int) -> None:
    operation, choices, _ = assessment_policy_for_selected_peaks(_region(count))

    assert operation == "ready"
    assert choices == tuple(
        ModelChoice(family, component_count)
        for component_count in range(1, count + 1)
        for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
    )


def test_zero_selected_candidates_block_assessment() -> None:
    operation, choices, _ = assessment_policy_for_selected_peaks(_region(0))

    assert operation == "peak_selection_required"
    assert choices == ()


@pytest.mark.parametrize("requested", (1, 2, 3))
def test_explicit_legacy_count_searches_only_requested_count(requested: int) -> None:
    operation, choices, _ = assessment_policy_for_selected_peaks(
        _region(3), legacy_component_count=requested,
    )

    assert operation == "ready"
    assert choices == (
        ModelChoice("pseudo_voigt", requested),
        ModelChoice("asymmetric_pseudo_voigt", requested),
    )


def test_legacy_count_above_candidate_pool_is_not_assessed() -> None:
    operation, choices, _ = assessment_policy_for_selected_peaks(
        _region(3), legacy_component_count=4,
    )

    assert operation == "unsupported_selection"
    assert choices == ()
