from __future__ import annotations

from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.types import CandidateSet, PeakCandidate, SelectedRegion
from sers_local_gui.cc_comparison import cc_candidate_choices


def _draft(*, selected: tuple[str, ...], centers: tuple[float, ...] = (2200.0, 2210.0, 2220.0)):
    profile = built_in_acquisition_profile()
    candidates = tuple(
        PeakCandidate(candidate_id=f"candidate-{index}", center_cm1=center,
                      prominence=10.0, width_cm1=2.0, support_record_count=1,
                      total_record_count=1, support_fraction=1.0, observations=())
        for index, center in enumerate(centers, 1)
    )
    return build_analysis_plan_draft(
        lifecycle="regions_selected" if selected else "discovered",
        acquisition_profile=profile,
        candidates=CandidateSet(
            search_range_cm1=profile.region_search.search_range_cm1,
            candidates=candidates, config=profile.discovery, record_ids=("record",)
        ),
        selected_regions=(SelectedRegion(
            region_id="region", bounds_cm1=(2190.0, 2230.0), candidate_ids=selected,
            selection_origin="manual", rationale="test",
        ),) if selected else (),
        preprocessing_provenance={},
    )


def test_choices_include_only_confirmed_candidates():
    assert cc_candidate_choices(_draft(selected=("candidate-1", "candidate-3"))) == (
        ("candidate-1", "P1 - 2200.0 cm^-1"),
        ("candidate-3", "P3 - 2220.0 cm^-1"),
    )


def test_choices_retain_discovery_numbering_and_canonical_ids():
    choices = cc_candidate_choices(_draft(selected=("candidate-3", "candidate-1")))
    assert choices == (("candidate-1", "P1 - 2200.0 cm^-1"), ("candidate-3", "P3 - 2220.0 cm^-1"))


def test_equal_or_rounded_centers_have_distinct_labels():
    choices = cc_candidate_choices(_draft(selected=("candidate-1", "candidate-2"), centers=(2200.04, 2200.049)))
    assert choices == (("candidate-1", "P1 - 2200.0 cm^-1"), ("candidate-2", "P2 - 2200.0 cm^-1"))
    assert choices[0][1] != choices[1][1]


def test_empty_draft_yields_no_choices():
    assert cc_candidate_choices(_draft(selected=())) == ()
