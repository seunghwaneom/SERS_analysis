from dataclasses import replace

import numpy as np
import pytest

from sers_core.config import built_in_acquisition_profile
from sers_core.session_workflow import SessionWorkflow
from sers_core.models import pseudo_voigt
from sers_core.types import CandidateSet, PeakCandidate, PeakObservation


def candidate_set():
    profile = built_in_acquisition_profile()
    observations = (
        PeakObservation("first", 0, 1000.0, 10.0, 20.0, None, None, None),
        PeakObservation("second", 0, 1010.0, 10.0, 40.0, None, None, None),
    )
    peaks = (
        PeakCandidate("selected", 1005.0, 10.0, 30.0, 2, 2, 1.0, observations),
        PeakCandidate("neighbor", 1200.0, 10.0, 10.0, 2, 2, 1.0, ()),
        PeakCandidate("outside", 1400.0, 10.0, 10.0, 2, 2, 1.0, ()),
    )
    return CandidateSet((700.0, 1600.0), peaks, profile.discovery, ("first", "second"))


def test_padding_uses_observed_width_envelope_and_keeps_neighbors():
    from sers_core.fit_window_review import padded_peak_region

    region, audit = padded_peak_region(candidate_set(), ("selected",))

    assert region.bounds_cm1 == (790.0, 1230.0)
    assert region.candidate_ids == ("selected", "neighbor")
    assert audit["additional_candidate_ids"] == ["neighbor"]
    assert audit["padding_cm1"] == 200.0


def test_padding_is_clipped_to_shared_native_coverage():
    from sers_core.fit_window_review import padded_peak_region

    candidates = replace(candidate_set(), search_range_cm1=(900.0, 1100.0))
    region, audit = padded_peak_region(candidates, ("selected",))

    assert region.bounds_cm1 == (900.0, 1100.0)
    assert audit["requested_bounds_cm1"] == [790.0, 1230.0]
    assert audit["clipped"] is True


@pytest.mark.parametrize("padding", [-1.0, float("nan"), float("inf"), True])
def test_invalid_padding_is_rejected(padding):
    from sers_core.fit_window_review import padded_peak_region

    with pytest.raises(ValueError):
        padded_peak_region(candidate_set(), ("selected",), padding_cm1=padding)


@pytest.mark.parametrize("ids", [(), ("missing",), ("selected", "selected")])
def test_invalid_peak_selection_is_rejected(ids):
    from sers_core.fit_window_review import padded_peak_region

    with pytest.raises(ValueError):
        padded_peak_region(candidate_set(), ids)


def test_padding_without_observed_width_records_center_fallback():
    from sers_core.fit_window_review import padded_peak_region

    candidates = candidate_set()
    peak = replace(candidates.candidates[0], observations=(), width_cm1=None)
    candidates = replace(candidates, candidates=(peak,))
    region, audit = padded_peak_region(candidates, ("selected",), padding_cm1=50.0)

    assert region.bounds_cm1 == (955.0, 1055.0)
    assert audit["width_unavailable_candidate_ids"] == ["selected"]


def test_session_padding_recovers_full_domain_neighbors_without_mutating_records(tmp_path):
    source = tmp_path / "A_0V.asc"
    x = np.linspace(1800, 2500, 1401)
    y = 80 + sum(pseudo_voigt(x, 160, center, 4, 0.45) for center in (2050, 2240, 2360))
    np.savetxt(source, np.c_[x, y])
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200, 2280, baseline="endpoint")
    workflow.discover()
    narrow = workflow.draft.candidates
    selected = min(narrow.candidates, key=lambda peak: abs(peak.center_cm1 - 2240))
    records = tuple(workflow.records)

    workflow.select_padded_candidates((selected.candidate_id,))

    assert workflow.draft.candidates.search_range_cm1 == (1800, 2500)
    region, = workflow.draft.selected_regions
    assert region.bounds_cm1[0] < 2050 < 2360 < region.bounds_cm1[1]
    assert len(region.candidate_ids) >= 3
    assert tuple(workflow.records) == records
    np.testing.assert_array_equal(workflow.records[0].wavenumbers, x)
    np.testing.assert_array_equal(workflow.records[0].intensities, y)
    assert workflow.draft.lifecycle == "regions_selected"
    workflow.assess()
    assert workflow.draft.lifecycle == "assessed"
    assert workflow.draft.selected_regions[0].bounds_cm1 == region.bounds_cm1
    assert workflow.draft.recommendations[0].assessments
    workflow.reset()
    with pytest.raises(ValueError):
        workflow.select_padded_candidates((selected.candidate_id,))


def test_padded_additions_keep_ids_and_append_audit_history(tmp_path):
    workflow = SessionWorkflow()
    workflow.configure(str(tmp_path), 700, 1600)
    controller = workflow.controller
    controller._discover_candidates = lambda _paths, _profile: candidate_set()
    controller.preview((str(tmp_path),))

    first = workflow.select_padded_candidates(("selected",), padding_cm1=50.0)
    first_region = first.selected_regions[0]
    assert first_region.candidate_ids == ("selected",)
    workflow.add_candidate_regions(("neighbor",))
    assert workflow.draft.selected_regions[0] is first_region
    second = workflow.select_padded_candidates(("outside",), padding_cm1=0.0)
    assert second.selected_regions[0] is first_region
    assert second.selected_regions[1].candidate_ids == ("neighbor",)
    assert second.selected_regions[2].candidate_ids == ("outside",)
    audits = dict(second.preprocessing_provenance)["fit_window_review"]
    assert len(audits) == 2
    assert tuple(dict(item)["selected_candidate_ids"] for item in audits) == (("selected",), ("outside",))


def test_session_endpoint_leveling_is_explicit_and_defaults_off(tmp_path):
    workflow = SessionWorkflow()
    workflow.configure(str(tmp_path), 2200, 2280)
    assert workflow.config.endpoint_leveling_enabled is False

    workflow.configure(str(tmp_path), 2200, 2280, endpoint_leveling=True)
    assert workflow.config.endpoint_leveling_enabled is True
