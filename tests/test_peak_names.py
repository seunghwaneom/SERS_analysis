from dataclasses import asdict, replace
import json
from threading import Event
from types import SimpleNamespace

import pytest

from sers_core.config import build_analysis_plan_draft
from sers_core.scenarios import (
    _staged_plain,
    analysis_plan_from_dict,
    analysis_plan_to_dict,
)
from sers_core.session_workflow import SessionWorkflow
from sers_core.types import FinalRegionDecision, ModelChoice
from tests.test_explorer_staged import _candidate_set, _recommendation


def _decision(names=()):
    return FinalRegionDecision(
        "region-a", ModelChoice("pseudo_voigt", 2), "analyst_accept",
        None, "Analyst", None, peak_names=names,
    )


@pytest.fixture
def workflow(tmp_path):
    current = SessionWorkflow()
    current.configure(str(tmp_path), 2200, 2280)
    controller = current.controller
    controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    controller._assess_regions = lambda _paths, draft: tuple(
        _recommendation(region.region_id, selected_peak_count=len(region.candidate_ids))
        for region in draft.selected_regions
    )
    controller.preview((str(tmp_path),))
    current.select_candidates(("candidate-a", "candidate-b"), merge=True)
    current.assess()
    region_id = current.draft.selected_regions[0].region_id
    current.decide(region_id, ModelChoice("pseudo_voigt", 2))
    yield current
    current.close()


def test_names_follow_component_ids_despite_reversed_center_order():
    decision = _decision(("first slot", "second slot"))
    # Fitted components may be returned in a different order as centers cross.
    fits = (
        SimpleNamespace(component_id="component-1-candidate-b", center=2210),
        SimpleNamespace(component_id="component-0-candidate-a", center=2240),
    )
    assert [decision.peak_name(fit.component_id) for fit in fits] == [
        "second slot", "first slot",
    ]
    for unknown in ("component-10-candidate", "component-01-candidate", "component-1",
                    "other-component-0-candidate", "candidate-a"):
        assert decision.peak_name(unknown) == ""
    assert _decision().peak_name("component-0-candidate-a") == ""


def test_partial_blanks_and_all_blank_normalization():
    assert _decision(["  C-N  ", " \t "]).peak_names == ("C-N", "")
    assert _decision((" \n", "  ")).peak_names == ()
    assert _decision().peak_names == ()
    assert _decision(("name", "")).peak_name("component-1-unassigned") == ""


@pytest.mark.parametrize("names", [("one",), ("a", "b", "c"), ("",)])
def test_wrong_name_count_is_rejected(names):
    with pytest.raises(ValueError, match="one name per fitted component"):
        _decision(names)


@pytest.mark.parametrize("names", ["name", None, ("name", 3), (None, "")])
def test_invalid_name_types_are_rejected(names):
    with pytest.raises(TypeError, match="peak_names"):
        _decision(names)


def test_unnamed_decision_preserves_legacy_serialized_bytes():
    decision = _decision()
    legacy = asdict(decision)
    legacy.pop("peak_names")
    encode = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    assert encode(_staged_plain(decision)) == encode(legacy)
    assert _staged_plain(_decision((" ", ""))) == legacy


def test_named_and_legacy_plan_roundtrip_preserve_hashes(workflow):
    original = workflow.draft
    original_payload = analysis_plan_to_dict(original)
    assert "peak_names" not in original_payload["partial_decisions"][0]
    assert analysis_plan_from_dict(original_payload) == original
    region_id = original.selected_regions[0].region_id
    named = workflow.set_peak_names(region_id, (" first ", ""))
    payload = analysis_plan_to_dict(named)
    assert payload["partial_decisions"][0]["peak_names"] == ["first", ""]
    assert analysis_plan_from_dict(payload) == named
    assert named.content_sha256 != original.content_sha256
    restored = workflow.set_peak_names(region_id, (" ", ""))
    assert restored.content_sha256 == original.content_sha256
    assert analysis_plan_to_dict(restored) == original_payload


def test_setter_preserves_assessment_and_decision_evidence(workflow):
    original = workflow.draft
    decision, = original.partial_decisions
    source = workflow.config
    revision = workflow.revision
    named = workflow.set_peak_names(decision.region_id, ("alpha", "beta"))
    assert named == replace(
        original,
        partial_decisions=(replace(decision, peak_names=("alpha", "beta")),),
        content_sha256=named.content_sha256,
    )
    assert named.recommendations is original.recommendations
    assert named.candidates is original.candidates
    assert named.selected_regions is original.selected_regions
    assert named.preprocessing_provenance is original.preprocessing_provenance
    assert workflow.config is source
    assert workflow.controller.last_valid_draft is named
    assert workflow.revision == revision + 1
    workflow.decide(decision.region_id, ModelChoice("pseudo_voigt", 1))
    assert workflow.draft.partial_decisions[0].peak_names == ()


def test_setter_guards_missing_decision_invalid_names_and_final_result(workflow):
    original = workflow.draft
    region_id = original.selected_regions[0].region_id
    with pytest.raises(ValueError, match="Confirm a model decision"):
        workflow.set_peak_names("missing", ("a", "b"))
    with pytest.raises(ValueError, match="one name"):
        workflow.set_peak_names(region_id, ("a",))
    assert workflow.draft is original
    workflow._state.result = SimpleNamespace(plan=object())
    with pytest.raises(ValueError, match="before final"):
        workflow.set_peak_names(region_id, ("a", "b"))
    workflow._state.result = None
    workflow.controller._publish(build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=original.acquisition_profile,
        candidates=original.candidates,
        suggested_regions=original.suggested_regions,
        selected_regions=original.selected_regions,
        recommendations=original.recommendations,
        preprocessing_provenance=original.preprocessing_provenance,
        schema_version=original.schema_version,
    ))
    with pytest.raises(ValueError, match="Confirm a model decision"):
        workflow.set_peak_names(region_id, ("a", "b"))


def test_setter_rejects_busy_workflow(workflow):
    entered, release = Event(), Event()
    original = workflow.draft
    region_id = original.selected_regions[0].region_id

    def operation():
        entered.set()
        assert release.wait(5)

    workflow.start(operation, "Blocked operation")
    try:
        assert entered.wait(5)
        with pytest.raises(ValueError, match="current operation"):
            workflow.set_peak_names(region_id, ("a", "b"))
        assert workflow.draft is original
    finally:
        release.set()
        workflow._worker.join(5)
        workflow.poll()
    assert not workflow.busy
