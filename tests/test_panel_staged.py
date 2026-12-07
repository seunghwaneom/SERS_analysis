"""The staged NIR path, driven through Panel sections without a browser.

The sections are built against a real SessionWorkflow, so fitted choices and
review controls cannot drift from the core's published decisions.
"""
from __future__ import annotations

from threading import Event
from pathlib import Path
from html import unescape
import json
import re
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.config import RegionProposal
from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import build_app
from sers_panel.sections.candidates import CandidateSection
from sers_panel.sections.models import ModelSection
from sers_panel.sections.results import ResultSection
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def write_cohort(root, *, voltages=(-0.4, 0.0, 0.4)):
    """A small readable cohort, enough to exercise discovery."""
    grid = np.linspace(2150.0, 2330.0, 180)
    for voltage in voltages:
        peak = 900.0 * np.exp(-0.5 * ((grid - (2240.0 + 4.0 * voltage)) / 7.0) ** 2)
        body = "\n".join(
            f"{x:.3f}\t{y:.3f}" for x, y in zip(grid, peak + 120.0)
        )
        name = f"sample {voltage:+.2f}V".replace(".", "_") + ".asc"
        (root / name).write_text(
            "Date and Time:   Mon Jan 06 10:00:00 2026\n"
            "Exposure Time: 5\nAccumulations: 3\n" + body + "\n",
            encoding="utf-8",
        )
    return root


# -- stage 1: the submitted snapshot is what runs ----------------------


def load_cohort(session, section, root):
    """Submit the intake form and wait for the admission ledger to publish."""
    section.form.widgets["source"].value = str(root)
    section.form._submit()
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
    session.refresh(force=True)


def test_discovery_is_gated_until_a_cohort_is_applied(session, tmp_path):
    """Loading lists the ledger; discovery waits for an explicit cohort."""
    write_cohort(tmp_path)
    section = SourceSection(session)
    assert section.discover_button.disabled is True
    load_cohort(session, section, tmp_path)
    assert session.workflow.native_admission is not None
    assert len(section.ledger.value) == 3
    assert section.discover_button.disabled is True
    assert section.cohort_button.disabled is False
    section._on_cohort(None)
    worker = session.workflow._worker
    assert worker is not None
    worker.join(timeout=60)
    assert not worker.is_alive()
    session.refresh(force=True)
    assert session.workflow.native_cohort_id
    assert section.discover_button.disabled is False


def test_submitting_loads_the_ledger_but_never_discovers(session, tmp_path):
    """Intake stops short of candidate discovery."""
    write_cohort(tmp_path)
    section = SourceSection(session)
    load_cohort(session, section, tmp_path)
    assert session.workflow.native_admission is not None
    assert session.workflow.draft is None or session.workflow.draft.candidates is None


def test_discovery_uses_the_submitted_values_not_the_live_widgets(session, tmp_path):
    """A live edit after submit must not silently change what runs."""
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form.widgets["low"].value = 2200.0
    section.form.widgets["high"].value = 2280.0
    section.form._submit()
    submitted = section.form.value

    section.form.widgets["low"].value = 1.0
    section.form.widgets["high"].value = 2.0

    assert section.form.value == submitted
    assert section.form.value["low"] == 2200.0


def test_a_failing_load_surfaces_its_reason_after_a_poll(session, tmp_path):
    """Loading runs on the worker, so its refusal arrives through poll."""
    from sers_panel.app import ConsoleShell

    shell = ConsoleShell(session)
    section = SourceSection(session)
    load_cohort(session, section, tmp_path / "missing")

    assert session.workflow.error, "a rejected source must leave a readable reason"
    assert shell.error.visible is True
    assert 'role="alert"' in shell.error.object


def test_a_synchronous_refusal_lands_in_the_notice(session):
    """Actions that run inline report through the notice instead."""
    from sers_panel.app import ConsoleShell

    shell = ConsoleShell(session)
    session.execute(
        lambda: session.workflow.select_candidates(("nope",)),
        "Region selection", background=False,
    )
    assert session.notice
    assert shell.error.visible is True
    assert session.notice in shell.error.object


# -- stage 2: selection identity ---------------------------------------


def _rows(*ids):
    return [{"candidate_id": name, "Candidate": name} for name in ids]


def test_selection_is_remembered_by_candidate_id(session):
    section = CandidateSection(session)
    section._rows = _rows("a", "b", "c")
    section.tracker.remember(section._rows, [0, 2])
    assert section.selected_ids() == ("a", "c")


def test_selection_never_slides_onto_another_candidate(session):
    """A rebuild that drops a row must not hand its slot to a different peak."""
    section = CandidateSection(session)
    section._rows = _rows("a", "b", "c")
    section.tracker.remember(section._rows, [0, 2])

    rebuilt = _rows("b", "c")
    assert section.tracker.indices_for(rebuilt) == [1]
    assert section.tracker.selected_ids(rebuilt) == ("c",)


def test_region_actions_need_candidates_and_a_selection(session, tmp_path):
    section = CandidateSection(session)
    assert section.create_button.disabled is True
    assert section.create_blocked_reason() == "Find candidates first."
    assert "Find candidates first." in section.create_reason.object

    section = _f09_candidate_section(session, tmp_path)
    assert section.create_button.disabled is True
    assert "Check at least one candidate" in section.create_reason.object
    section.table.selection = [1]
    assert section.create_button.disabled is False
    assert section.create_button.label == "Create R1"
    assert section.create_reason.object == ""

    section.mode.value = "wide"
    assert section.padding_input.visible and not section.merge_checkbox.visible
    assert section.create_button.label == "Add wide region R1"
    section.mode.value = "manual"
    assert section.manual_bounds.visible and not section.padding_input.visible
    section.table.selection = []
    # A manual range needs no candidate.
    assert section.create_button.disabled is False


def _discovered_two_peak_section(session):
    """The repository fixture has two peaks, so discovery yields two candidates."""
    from pathlib import Path

    source = SourceSection(session)
    load_cohort(session, source, Path(__file__).parent / "fixtures" / "gui_analysis_visual")
    source._on_cohort(None)
    worker = session.workflow._worker
    assert worker is not None
    worker.join(timeout=60)
    assert not worker.is_alive()
    session.refresh(force=True)
    source._on_discover(None)
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=60)
    session.refresh(force=True)
    section = CandidateSection(session)
    assert len(section._rows) >= 2
    return section


def _check_only(section, index):
    section.table.selection = [index]


def test_assigned_rows_are_visible_but_not_selectable(session):
    section = _discovered_two_peak_section(session)
    first = section._rows[0]["candidate_id"]
    assert section.table.selectable == "checkbox-single"
    _check_only(section, 0)
    section._on_add(None)

    assert section._rows[0]["candidate_id"] == first
    assert "R1" in section._rows[0]["Region"]
    assert "R1" in section.regions.object
    assert 0 not in section.table.selectable_rows(section.table.value)
    assert 1 in section.table.selectable_rows(section.table.value)
    assert section.selected_ids() == ()
    assert section.table.selection == []


def test_center_in_manual_region_is_assigned_without_explicit_id(session):
    section = _discovered_two_peak_section(session)
    center = section._rows[0]["Center (cm⁻¹)"]
    session.execute(
        lambda: session.workflow.select_manual_region(center - 1, center + 1),
        "Manual region", background=False,
    )
    assert session.workflow.draft.selected_regions[0].candidate_ids == ()
    assert "R1" in section._rows[0]["Region"]
    assert 0 not in section.table.selectable_rows(section.table.value)


def _f09_candidate_section(session, tmp_path):
    from tests.test_explorer_staged import _candidate_set

    workflow = session.workflow
    workflow.configure(str(tmp_path), 2200, 2280)
    workflow.controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    workflow.controller.preview((str(tmp_path),))
    session.refresh(force=True)
    return CandidateSection(session)


@pytest.mark.parametrize(
    ("action_name", "retain_region"),
    (("_on_select", False), ("_on_add", False), ("_on_add", True)),
)
def test_f09_proposed_overlap_has_local_grouping_recovery(
    session, tmp_path, action_name, retain_region,
):
    section = _f09_candidate_section(session, tmp_path)
    if retain_region:
        session.workflow.select_manual_region(2268.0, 2278.0)
        session.refresh(force=True)
    section.table.selection = [0, 1, 2]
    ids = section.selected_ids()
    before = session.workflow.draft
    retained = before.selected_regions
    action = getattr(section, action_name)

    action(None)

    assert session.last_conflict.reason_code == "overlap"
    assert session.last_conflict.overlap_scope == "proposed"
    assert session.workflow.draft is before
    assert session.workflow.draft.content_sha256 == before.content_sha256
    assert section.selected_ids() == ids
    assert section.merge_checkbox.value is False
    assert section.merge_checkbox.disabled is False
    assert section.merge_overlap_button.disabled is True
    feedback = ET.fromstring(section.region_feedback.object)
    assert feedback.get("role") == "alert"
    assert feedback.get("data-conflict") == "overlap"
    assert feedback.get("data-recovery") == "group-selected"
    text = "".join(feedback.itertext())
    # The preview predicts the same refusal, so the plain create stays off and
    # grouping is offered right beside it.
    assert section.create_button.disabled is True
    assert section.group_button.visible and not section.group_button.disabled
    assert section.merge_checkbox.label in text
    assert section.create_button.label in text
    assert section.group_button.label in text
    assert section.region_feedback in tuple(_descendants(section.layout()))

    # Even a direct callback cannot use the wrong short recovery.
    section._on_merge_overlap(None)
    assert session.workflow.draft is before

    section.merge_checkbox.value = True
    action(None)

    assert session.last_conflict is None
    assert section.region_feedback.object == ""
    assert session.workflow.draft.selected_regions[:len(retained)] == retained
    assert len(session.workflow.draft.selected_regions) == len(retained) + 1
    assert session.workflow.draft.selected_regions[-1].candidate_ids == ids
    assert session.workflow.draft.selected_regions[-1].bounds_cm1 == (2200.0, 2260.0)


def test_f09_retained_overlap_offers_only_current_explicit_merge(
    session,
):
    from sers_core.config import candidate_region_bounds

    section = _discovered_two_peak_section(session)
    draft = session.workflow.draft
    search = draft.candidates.search_range_cm1
    lower = candidate_region_bounds(
        draft.acquisition_profile, draft.candidates.candidates, search,
    )[0]
    assert lower > search[0], "The fixture must leave an unrelated lower interval."
    session.workflow.select_manual_region(search[0], (search[0] + lower) / 2)
    session.refresh(force=True)
    unrelated = session.workflow.draft.selected_regions[0]
    first, second = (row["candidate_id"] for row in section._rows[:2])
    section.table.selection = [0]
    section._on_add(None)
    section.table.selection = [1]
    before = session.workflow.draft

    section._on_add(None)

    assert session.workflow.draft is before
    assert session.last_conflict.overlap_scope == "retained"
    assert session.last_conflict.proposal == RegionProposal("candidates", (second,))
    assert section.merge_overlap_button.disabled is False
    feedback = ET.fromstring(section.region_feedback.object)
    assert feedback.get("data-recovery") == "merge-overlap"
    assert section.merge_overlap_button.label in "".join(feedback.itertext())

    section.merge_overlap_button.clicks += 1

    assert session.last_conflict is None
    assert section.region_feedback.object == ""
    assert section.merge_overlap_button.disabled is True
    regions = session.workflow.draft.selected_regions
    assert len(regions) == 2
    assert regions[0] == unrelated
    assert regions[1].candidate_ids == (first, second)


def test_f10_candidate_details_retain_identity_membership_and_warnings(
    session, tmp_path,
):
    from sers_core import workspace_ux as ux

    section = _f09_candidate_section(session, tmp_path)
    section.table.selection = [0, 1, 2]
    section.merge_checkbox.value = True
    section._on_select(None)

    assert "Candidate" in section.table.frozen_columns
    assert section.table.formatters["Region"] == "textarea"
    root = ET.fromstring(section.warning_details.object)
    details = {
        item.get("data-candidate-id"): item
        for item in root.findall(".//details[@data-candidate-id]")
    }
    candidates = session.workflow.draft.candidates.candidates
    assert set(details) == {candidate.candidate_id for candidate in candidates}
    rows = {row["candidate_id"]: row for row in section._rows}
    for candidate in candidates:
        item = details[candidate.candidate_id]
        summary = item.find("summary")
        original = item.find("pre")
        assert summary is not None and original is not None
        payload = json.loads(original.text)
        row = rows[candidate.candidate_id]
        assert payload["candidate_id"] == candidate.candidate_id
        assert payload["center_cm1"] == candidate.center_cm1
        assert payload["flags"] == list(candidate.flags)
        assert payload["Region"] == row["Region"]
        assert row["Region"] in "".join(summary.itertext())
        assert payload["Detected in"] == candidate.support_record_count
        assert payload["Total records"] == candidate.total_record_count
        assert payload["warning_details"] == [
            ux.format_warning_ko(flag).detail_ko if ":" in flag
            else ux.format_candidate_flag_ko(flag)
            for flag in candidate.flags
        ]


def test_overlap_refusal_offers_merge_of_retained_proposal(session):
    section = _discovered_two_peak_section(session)
    first, second = (row["candidate_id"] for row in section._rows[:2])
    _check_only(section, 0)
    section._on_add(None)
    _check_only(section, 1)
    section._on_add(None)
    before = session.workflow.draft
    assert session.last_conflict.reason_code == "overlap"
    assert session.last_conflict.proposal == RegionProposal("candidates", (second,))
    assert session.workflow.draft is before
    assert section.merge_overlap_button.disabled is False
    section.merge_overlap_button.clicks += 1
    assert session.last_conflict is None
    assert section.merge_overlap_button.disabled is True
    assert len(session.workflow.draft.selected_regions) == 1
    assert session.workflow.draft.selected_regions[0].candidate_ids == (first, second)


def test_duplicate_refusal_does_not_offer_merge(session):
    section = _discovered_two_peak_section(session)
    first = section._rows[0]["candidate_id"]
    _check_only(section, 0)
    section._on_add(None)
    session.execute(
        lambda: session.workflow.add_candidate_regions((first,)),
        "Region addition", background=False,
    )
    assert session.last_conflict.reason_code == "duplicate"
    assert section.merge_overlap_button.disabled is True
    assert len(session.workflow.draft.selected_regions) == 1


def test_published_draft_change_retires_overlap_intent(session):
    section = _discovered_two_peak_section(session)
    _check_only(section, 0)
    section._on_add(None)
    first = session.workflow.draft.selected_regions[0]
    session.execute(
        lambda: session.workflow.select_manual_region(*first.bounds_cm1),
        "Manual region", background=False,
    )
    assert section.merge_overlap_button.disabled is False
    session.workflow.select_candidates((section._rows[1]["candidate_id"],))
    session.refresh()
    assert session.last_conflict is None
    assert section.merge_overlap_button.disabled is True


def test_overlapping_addition_retains_region_and_replacement_still_works(session):
    section = _discovered_two_peak_section(session)
    first, second = section._rows[0]["candidate_id"], section._rows[1]["candidate_id"]

    _check_only(section, 0)
    section._on_add(None)
    _check_only(section, 1)
    section._on_add(None)

    assert session.last_conflict.reason_code == "overlap"
    assert [region.candidate_ids for region in session.workflow.draft.selected_regions] == [
        (first,)
    ]
    assert section.selected_ids() == (second,)

    # Replacing ignores the retained region; it can use the unassigned second peak.
    section._on_select(None)
    assert session.notice == ""
    assert [region.candidate_ids for region in session.workflow.draft.selected_regions] == [
        (second,)
    ]


def test_manual_range_is_gated_until_candidates_exist(session):
    section = CandidateSection(session)
    section.mode.value = "manual"
    assert section.manual_bounds.visible
    assert section.create_button.disabled is True
    section.manual_form.submit()
    # Still gated: there is no draft to apply the bounds to.
    assert section.create_button.disabled is True


def _descendants(container):
    for child in getattr(container, "objects", ()):
        yield child
        yield from _descendants(child)


def _preview(section):
    return ET.fromstring(section.preview.object)


def test_the_preview_names_the_region_before_it_is_created(session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    section.table.selection = [1]
    preview = _preview(section)

    assert preview.get("data-preview") == "allowed"
    assert "R1 · 2210–2250 cm⁻¹ · Candidate 2" in "".join(preview.itertext())
    revision = session.workflow.revision
    section.create_button.clicks += 1

    assert session.workflow.revision != revision
    assert [region.bounds_cm1 for region in session.workflow.draft.selected_regions] == [
        (2210.0, 2250.0)
    ]
    assert "R1" in section.regions.object and "Candidate 2" in section.regions.object


def test_grouping_recovers_a_self_overlapping_selection(session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    section.table.selection = [0, 1, 2]
    preview = _preview(section)

    assert preview.get("data-preview") == "blocked"
    assert preview.get("data-scope") == "proposed"
    assert section.create_button.disabled is True
    before = session.workflow.draft
    section.group_button.clicks += 1

    assert section.merge_checkbox.value is True
    regions = session.workflow.draft.selected_regions
    assert session.workflow.draft is not before
    assert [region.candidate_ids for region in regions] == [
        ("candidate-a", "candidate-b", "candidate-c")
    ]
    assert regions[0].bounds_cm1 == (2200.0, 2260.0)


def test_a_predicted_overlap_with_an_existing_region_offers_merge_first(session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    session.workflow.select_manual_region(2235.0, 2245.0)
    session.refresh(force=True)
    section.table.selection = [1]
    preview = _preview(section)

    assert preview.get("data-scope") == "retained"
    assert "would overlap R1" in "".join(preview.itertext())
    assert session.last_conflict is None
    assert section.merge_overlap_button.disabled is False
    section.merge_overlap_button.clicks += 1

    regions = session.workflow.draft.selected_regions
    assert len(regions) == 1
    assert regions[0].bounds_cm1 == (2210.0, 2250.0)
    assert regions[0].candidate_ids == ("candidate-b",)


def test_a_wide_region_is_added_with_its_margin(session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    section.mode.value = "wide"
    section.padding_input.value = 5.0
    section.table.selection = [1]
    expected = session.workflow.preview_region_proposal(
        RegionProposal("padded", ("candidate-b",), padding_cm1=5.0)
    ).proposed

    assert _preview(section).get("data-preview") == "allowed"
    section.create_button.clicks += 1

    assert session.workflow.draft.selected_regions == expected


def test_a_manual_range_is_added_from_the_previewed_bounds(session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    section.mode.value = "manual"
    section.manual_form.widgets["low"].value = 2268.0
    section.manual_form.widgets["high"].value = 2278.0

    assert "manual range" in "".join(_preview(section).itertext())
    assert section.create_button.label == "Add manual region R1"
    section.create_button.clicks += 1

    assert section.manual_form.value == {"low": 2268.0, "high": 2278.0}
    assert [region.bounds_cm1 for region in session.workflow.draft.selected_regions] == [
        (2268.0, 2278.0)
    ]


def test_replacing_regions_asks_once_before_removing_them(session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    session.workflow.select_manual_region(2268.0, 2278.0)
    session.refresh(force=True)
    retained = session.workflow.draft.selected_regions
    section.mode.value = "replace"
    section.table.selection = [1]

    assert section.create_button.label == "Replace all regions"
    assert "Replaces R1 with:" in "".join(_preview(section).itertext())
    section.create_button.clicks += 1
    assert session.workflow.draft.selected_regions == retained
    assert 'role="alert"' in section.replace_notice.object
    assert "removes R1" in section.replace_notice.object

    # Changing what would be replaced forgets the first press.
    section.mode.value = "add"
    assert section.replace_notice.object == ""
    section.mode.value = "replace"
    section.create_button.clicks += 1
    assert session.workflow.draft.selected_regions == retained
    section.create_button.clicks += 1

    regions = session.workflow.draft.selected_regions
    assert [region.candidate_ids for region in regions] == [("candidate-b",)]
    assert section.replace_notice.object == ""


# -- stage 3: assessment and decisions ---------------------------------


def test_assessment_needs_a_region(session):
    section = ModelSection(session)
    assert section.assess_button.disabled is True


def test_accept_recommendations_needs_recommendations(session):
    section = ModelSection(session)
    assert section.accept_button.disabled is True


def test_no_decision_rows_without_a_draft(session):
    section = ModelSection(session)
    assert section.decisions.objects == []


def _assessed_model_section(session, tmp_path, *, status="recommended", two_regions=False,
                            merged_peaks=False):
    from dataclasses import replace

    from sers_core.config import build_analysis_plan_draft, derive_acquisition_profile
    from tests.test_explorer_staged import _candidate_set, _recommendation

    workflow = session.workflow
    workflow.configure(str(tmp_path), 2200, 2280)
    controller = workflow.controller
    if two_regions:
        profile = derive_acquisition_profile(
            controller.draft.acquisition_profile,
            region_search=replace(controller.draft.acquisition_profile.region_search,
                                  suggested_region_width_cm1=8.0),
        )
        controller._publish(build_analysis_plan_draft(
            lifecycle="needs_discovery", acquisition_profile=profile,
            preprocessing_provenance=controller.draft.preprocessing_provenance,
        ))
    controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    controller.preview((str(tmp_path),))
    workflow.select_candidates(
        ("candidate-a", "candidate-b") if merged_peaks else
        ("candidate-a", "candidate-c") if two_regions else ("candidate-a",),
        merge=merged_peaks,
    )

    def recommendations(_paths, draft):
        items = tuple(_recommendation(region.region_id, selected_peak_count=len(region.candidate_ids))
                      for region in draft.selected_regions)
        if status == "review_required_no_finite_aicc":
            return tuple(replace(item, status=status, recommendation=None,
                                 assessments=tuple(replace(assessment, aicc=None,
                                                           warning_codes=("aicc_undefined",))
                                                   for assessment in item.assessments)) for item in items)
        if status == "fit_failed":
            return tuple(replace(item, status=status, recommendation=None,
                                 assessments=tuple(replace(assessment, eligible=False,
                                                           fit_status="fit_failed", aicc=None)
                                                   for assessment in item.assessments)) for item in items)
        return items

    workflow.controller._assess_regions = recommendations
    workflow.assess()
    return ModelSection(session)


def test_model_section_allows_fitted_choices_without_finite_aicc(session, tmp_path):
    from sers_core.explorer_redesign import build_staged_decision_cards

    section = _assessed_model_section(session, tmp_path, status="review_required_no_finite_aicc")
    card, = build_staged_decision_cards(session.workflow.draft)
    assert len(card.choices) == 2
    row, = section.decision_rows
    selector, confirm, explanation = row.objects
    assert tuple(selector.options.values()) == card.choices
    assert confirm.disabled is False
    assert 'role="status"' in explanation.object
    assert len(row.objects) == 3
    selector.value = card.choices[-1]
    confirm.clicks += 1
    assert session.workflow.draft.partial_decisions[0].choice == card.choices[-1]


def test_model_section_fit_failure_disables_confirmation_and_recovery(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, status="fit_failed")
    row, = section.decision_rows
    selector, confirm, explanation = row.objects
    assert selector.options == {}
    assert confirm.disabled is True
    assert section.accept_button.disabled is True
    assert 'role="status"' in explanation.object
    assert len(row.objects) == 3
    assert section.audit_download.disabled is True


def test_bulk_button_accepts_remaining_after_explicit_decision(session, tmp_path):
    from sers_core.explorer_redesign import build_staged_decision_cards

    section = _assessed_model_section(session, tmp_path, two_regions=True)
    first, second = build_staged_decision_cards(session.workflow.draft)
    session.workflow.decide(first.region_id, first.choices[-1])
    original = session.workflow.draft.partial_decisions[0]
    session.refresh(force=True)
    assert section.accept_button.disabled is False
    assert section.accept_button.label == "Accept recommended models for the remaining regions"
    section.accept_button.clicks += 1
    assert session.workflow.draft.partial_decisions[0] is original
    assert session.workflow.draft.partial_decisions[1].choice == second.recommendation


def test_peak_names_are_submitted_per_region_and_survive_refresh(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, two_regions=True)
    section.accept_button.clicks += 1
    first, second = session.workflow.draft.partial_decisions
    form = section.peak_name_forms[first.region_id]
    name_layout = section.peak_names.objects[0]
    form.widgets["0"].value = "  CN stretch  "

    session.refresh(force=True)
    assert section.peak_name_forms[first.region_id] is form
    assert section.peak_names.objects[0] is name_layout
    assert session.workflow.draft.partial_decisions[0].peak_names == ()
    form.submit()

    decisions = {item.region_id: item for item in session.workflow.draft.partial_decisions}
    assert decisions[first.region_id].peak_names == ("CN stretch",)
    assert decisions[second.region_id].peak_names == ()
    assert section.peak_name_forms[first.region_id].widgets["0"].value == "CN stretch"
    assert section.peak_name_forms[first.region_id] is form
    assert section.peak_names.objects[0] is name_layout


@pytest.mark.parametrize("merged_peaks", [False, True])
def test_peak_name_inputs_follow_model_component_count_and_clear_on_change(session, tmp_path, merged_peaks):
    from sers_core.explorer_redesign import build_staged_decision_cards

    section = _assessed_model_section(session, tmp_path, merged_peaks=merged_peaks)
    card, = build_staged_decision_cards(session.workflow.draft)
    section._on_decide(card.region_id, card.choices[-1])
    form = section.peak_name_forms[card.region_id]
    names = tuple(f"Named peak {index}" for index in range(card.choices[-1].component_count))
    assert len(form.widgets) == len(names)
    for widget, name in zip(form.widgets.values(), names, strict=True):
        widget.value = name
    form.submit()
    assert session.workflow.draft.partial_decisions[0].peak_names == names

    section._on_decide(card.region_id, card.choices[0])

    form = section.peak_name_forms[card.region_id]
    assert len(form.widgets) == card.choices[0].component_count
    assert tuple(widget.value for widget in form.widgets.values()) == ("",) * card.choices[0].component_count
    assert session.workflow.draft.partial_decisions[0].peak_names == ()


def test_comparison_run_submits_pending_names_from_every_region(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, two_regions=True)
    section.accept_button.clicks += 1
    first, second = session.workflow.draft.partial_decisions
    section.peak_name_forms[first.region_id].widgets["0"].value_input = "  Ring low  "
    section.peak_name_forms[second.region_id].widgets["0"].value = "CN"
    session.refresh(force=True)
    assert all(not decision.peak_names for decision in session.workflow.draft.partial_decisions)

    section.apply_pending_peak_names()

    assert [decision.peak_names for decision in session.workflow.draft.partial_decisions] == [
        ("Ring low",), ("CN",),
    ]
    saved = session.workflow.draft
    section.apply_pending_peak_names()
    assert session.workflow.draft is saved


def test_comparison_run_surfaces_name_validation_failure(session, tmp_path, monkeypatch):
    section = _assessed_model_section(session, tmp_path)
    section.accept_button.clicks += 1
    form, = section.peak_name_forms.values()
    form.widgets["0"].value = "CN"

    def refuse(*args):
        raise ValueError("Peak name validation failed")

    monkeypatch.setattr(session.workflow, "set_peak_names", refuse)
    with pytest.raises(ValueError, match="Peak name validation failed"):
        section.apply_pending_peak_names()
    assert session.workflow.draft.partial_decisions[0].peak_names == ()


# -- stages 4 and 5: the final run and the export gate -----------------


def test_result_review_and_save_have_separate_controls(session):
    section = ResultSection(session)
    review = section.review_layout()
    save = section.save_layout()
    assert section.final_button in review.objects
    assert section.result_review_evidence in review.objects
    assert section.per_record_table in review.objects
    assert section.failed_fit_ledger in review.objects
    saved = tuple(_descendants(save))
    assert section.export_path in saved
    assert section.reviewed_export_button in saved
    assert section.export_path not in tuple(_descendants(review))
    assert section.final_button not in saved


def test_per_record_table_projects_workflow_rows_without_fitting(session, tmp_path, monkeypatch):
    from dataclasses import replace

    from tests.test_reporting import _staged_reporting_result

    result = _staged_reporting_result(str(tmp_path / "original.asc"))
    region = result.region_results[0]
    fit = region.fits[0]
    duplicate = replace(fit, filepath=str(tmp_path / "second.asc"), warnings=("budget_limit",))
    failed = replace(fit, filepath=str(tmp_path / "failed.asc"), success=False,
                     components=(), error="fit_failed")
    region.fits = (fit, duplicate, failed)
    session.workflow._state.result = result
    monkeypatch.setattr("sers_core.pipeline._run_staged_final_fits",
                        lambda *a, **k: pytest.fail("refitted"))

    section = ResultSection(session)
    rows = session.workflow.staged_result_rows
    columns = section.per_record_table.value
    assert len(columns) == len(rows) == 4
    assert {"region", "record", "spot", "potential_v", "model", "component", "center_cm1",
            "height", "area", "fwhm_cm1", "reduced_chi2", "warnings"} <= set(columns.columns)
    assert columns["center_cm1"].tolist() == ["2228.00 cm⁻¹", "2240.00 cm⁻¹"] * 2
    assert columns["record"].tolist() == [Path(row.filepath).name for row in rows]
    assert set(columns["center_uncertainty"]) == {"no uncertainty"}
    assert "0" not in set(columns["height_uncertainty"])
    assert "budget_limit" not in columns["warnings"].iloc[-1]
    detail = re.search(r"<pre[^>]*>(.*?)</pre>", columns["details"].iloc[0], re.S)
    assert detail is not None
    assert json.loads(unescape(detail.group(1)))["filepath"] == rows[0].filepath
    assert len(section.failed_fit_ledger.value) == 1
    assert section.failed_fit_ledger.value.iloc[0]["record"] == "failed.asc"
    assert section.failed_fit_ledger.value.iloc[0]["reason"] != "fit_failed"
    assert "fit_failed" in section.failed_fit_ledger.value.iloc[0]["details"]

    session.workflow._state.result = None
    session.refresh(force=True)
    assert section.per_record_table.value.empty
    assert section.failed_fit_ledger.value.empty


def test_result_table_reads_component_parameter_uncertainties(session, monkeypatch):
    from sers_core.staged_result_projection import StagedResultRow
    from sers_core.workspace_ux import format_number_ko

    rows = (
        StagedResultRow(
            "region-a", "region-a", "SPOTA/R2.asc", "SPOTA", -0.6,
            "pseudo_voigt", 2, "component-0", 2224.5, 1000.0, None, 4.0, 1.0, (),
            (("component_0.center_cm1", 0.0818), ("component_0.height", 184.0)),
        ),
        StagedResultRow(
            "region-a", "region-a", "SPOTA/R2.asc", "SPOTA", -0.6,
            "pseudo_voigt", 2, "component-1", 2227.5, 800.0, None, 4.0, 1.0, (),
            (("component_1.center_cm1", 0.205),),
        ),
        StagedResultRow(
            "region-a", "region-a", "SPOTB/R2.asc", "SPOTB", -0.6,
            "pseudo_voigt", 1, "component-0", 2225.0, 900.0, None, 4.0, 1.0, (), None,
        ),
    )
    monkeypatch.setattr(SessionWorkflow, "staged_result_rows", property(lambda _self: rows))
    monkeypatch.setattr(SessionWorkflow, "staged_result_failures", property(lambda _self: ()))
    section = ResultSection(session)
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None, raw_records=())

    section._render_result_rows()

    displayed = section.per_record_table.value
    unavailable = format_number_ko(None, "uncertainty")
    assert displayed["center_uncertainty"].tolist() == [
        "0.082 cm⁻¹",
        "0.20 cm⁻¹",
        unavailable,
    ]
    assert displayed["height_uncertainty"].tolist() == [
        "180 units unknown",
        unavailable,
        unavailable,
    ]
    assert displayed["fwhm_uncertainty"].tolist() == [unavailable, unavailable, unavailable]


@pytest.mark.parametrize(("source_units", "display_unit"), [
    (("counts", "counts"), "counts"),
    (("photons", "photons"), "photons"),
    ((None, None), "units unknown"),
    (("counts", None), "units unknown"),
    (("counts", "photons"), "units unknown"),
])
def test_result_table_units_follow_all_published_records(
    session, tmp_path, source_units, display_unit,
):
    from dataclasses import replace

    from sers_core.types import ParameterUncertainty
    from sers_core.workspace_ux import format_measurement_ko, format_number_ko
    from tests.test_reporting import _staged_reporting_result

    first_path, second_path = (str(tmp_path / name) for name in ("first.asc", "second.asc"))
    result = _staged_reporting_result(first_path)
    fit = result.region_results[0].fits[0]
    components = tuple(replace(component, standard_errors=(
        ParameterUncertainty(f"component_{index}.height", 0.123456),
        ParameterUncertainty("area", 3.12345),
    )) for index, component in enumerate(fit.components))
    first_fit = replace(fit, components=components, covariance=np.eye(2))
    result.region_results[0].fits = (first_fit, replace(first_fit, filepath=second_path))
    original = result.raw_records[0]
    result.raw_records = [
        replace(original, filepath=path, metadata=(
            {"intensity_units": unit} if unit is not None else {}
        ))
        for path, unit in zip((first_path, second_path), source_units)
    ]
    result.records = result.raw_records
    session.workflow._state.result = result

    section = ResultSection(session)
    projected = session.workflow.staged_result_rows
    displayed = section.per_record_table.value.to_dict("records")
    assert len(displayed) == len(projected) == 4
    component_indices = {
        component.component_id: index for index, component in enumerate(first_fit.components)
    }

    for row, cell in zip(projected, displayed):
        errors = dict(row.standard_errors)
        height_key = f"component_{component_indices[row.component_id]}.height"
        assert errors[height_key] == 0.123456
        assert errors["area"] is not None
        assert (cell["height"], cell["height_uncertainty"]) == format_measurement_ko(
            row.height, errors[height_key], display_unit)
        assert (cell["area"], cell["area_uncertainty"]) == format_measurement_ko(
            row.area, errors["area"], f"{display_unit}·cm⁻¹")
        assert cell["center_cm1"] == format_measurement_ko(row.center_cm1, None, "cm⁻¹")[0]
        assert cell["fwhm_cm1"] == format_measurement_ko(
            row.fwhm_cm1, errors.get("fwhm_cm1"), "cm⁻¹")[0]
        assert cell["potential_v"] == format_number_ko(row.potential_v, "voltage")
        assert cell["reduced_chi2"] == format_number_ko(row.reduced_chi2, "chi2")


def test_model_evidence_separates_readable_table_from_raw_reasons(session, tmp_path):
    from dataclasses import replace

    from sers_core.explorer_redesign import StagedAssessmentCard, build_staged_assessment_table_html
    from tests.test_explorer_staged import _assessment
    from sers_core.types import ModelChoice

    choice = ModelChoice("pseudo_voigt", 1)
    assessment = replace(_assessment(choice, eligible=True), reduced_chi2=2.22998,
                         aicc=12.345, bic=15.678,
                         warning_codes=("active_parameter_bound",))
    card = StagedAssessmentCard(
        "region-1", "recommended", choice, (assessment,),
        "raw_rationale:a" + "a" * 64, (), ("aicc_near_tie",),
    )
    rendered = build_staged_assessment_table_html((card,))
    readable = re.sub(r"<details\b[^>]*>.*?</details>", "", rendered, flags=re.S)
    assert all(f"<th scope=\"col\">{name}</th>" in readable for name in
               ("Model", "Reduced χ²", "AICc", "BIC", "ΔAICc", "Warnings", "Status"))
    assert "Lowest AICc (not an approval)" in readable
    assert "2.23" in readable and "2.22998" not in readable
    assert "active_parameter_bound" not in readable
    assert "aicc_near_tie" not in readable
    assert "raw_rationale" not in readable
    assert not re.search(r"[0-9a-f]{64}", readable)
    assert "raw_rationale" in rendered


def test_three_component_model_row_preserves_both_families(session):
    from sers_core.types import ModelChoice

    section = ModelSection(session)
    choices = tuple(ModelChoice(family, count) for count in (1, 2, 3)
                    for family in ("pseudo_voigt", "asymmetric_pseudo_voigt"))
    card = SimpleNamespace(region_id="region-a", choices=choices,
                           warning_codes=((),) * len(choices), decision=None,
                           recommendation=choices[0], status="recommended")
    selector = section._decision_row(card).objects[0]
    assert tuple(selector.options.values()) == choices


def test_final_run_needs_every_region_decided(session):
    section = ResultSection(session)
    assert section.final_button.disabled is True


def test_export_is_blocked_until_a_result_carries_a_plan_and_no_draft(session):
    section = ResultSection(session)
    assert section._export_blocked() is True
    assert section.export_button.disabled is True
    assert section.publication_button.disabled is True


def test_export_stays_blocked_when_a_result_still_carries_a_draft(session):
    """A draft on the result means a later edit superseded it."""
    section = ResultSection(session)

    class Superseded:
        plan = object()
        draft = object()

    session.workflow._published.result = Superseded()
    assert section._export_blocked() is True


# -- everything is suppressed while the worker runs --------------------


def test_every_stage_is_gated_while_busy(session, tmp_path):
    write_cohort(tmp_path)
    source = SourceSection(session)
    candidates = CandidateSection(session)
    models = ModelSection(session)
    results = ResultSection(session)

    load_cohort(session, source, tmp_path)
    candidates._rows = _rows("a")
    candidates.tracker.remember(candidates._rows, [0])

    entered, release = Event(), Event()

    def operation():
        entered.set()
        assert release.wait(5)

    session.workflow.start(operation, "Working")
    assert entered.wait(5)
    session.refresh(force=True)

    for button in (source.discover_button, source.cohort_button,
                   candidates.create_button, models.assess_button,
                   models.accept_button, results.final_button,
                   results.export_button, results.publication_button):
        assert button.disabled is True, button.label

    release.set()
    session.workflow._worker.join(5)
    session.refresh()


def test_previews_are_suppressed_while_busy(session, tmp_path):
    results = ResultSection(session)
    session.workflow.busy = True
    results.render_preview()
    assert "pauses while" in results.preview.object


# -- assembly ----------------------------------------------------------


def test_the_console_carries_every_stage(session):
    app = build_app(session)
    assert set(app.sections) == {
        "source", "summary", "candidates", "models", "results", "potential", "saved_fits",
    }
    assert len({id(section) for section in app.sections.values()}) == 7


def test_candidate_model_and_result_controls_belong_to_their_review_steps(session):
    candidates = CandidateSection(session)
    models = ModelSection(session)
    results = ResultSection(session)
    candidate_layout = candidates.layout()
    model_layout = models.layout()
    review = results.review_layout()
    save = results.save_layout()
    assert candidates.create_button in tuple(_descendants(candidate_layout))
    assert models.assess_button in tuple(_descendants(model_layout))
    assert results.final_button in review.objects
    assert results.reviewed_export_button in tuple(_descendants(save))
    assert results.reviewed_export_button not in tuple(_descendants(review))


# -- an unsaved A result is not discarded by a region or model edit ------


def _with_unsaved_result(session):
    # A resolved final result: a plan and no draft, as export requires.
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None)


def test_region_edit_over_an_unsaved_result_needs_a_second_press(session):
    section = _discovered_two_peak_section(session)
    first = section._rows[0]["candidate_id"]
    _check_only(section, 0)
    section._on_add(None)
    _with_unsaved_result(session)

    _check_only(section, 1)
    section._on_add(None)
    assert [r.candidate_ids for r in session.workflow.draft.selected_regions] == [(first,)]
    assert 'role="alert"' in section.region_discard_notice.object

    # A different region action does not inherit the confirmation.
    section._on_select(None)
    assert [r.candidate_ids for r in session.workflow.draft.selected_regions] == [(first,)]
    assert 'role="alert"' in section.region_discard_notice.object

    section._on_select(None)
    assert len(session.workflow.draft.selected_regions) == 1
    assert session.workflow.draft.selected_regions[0].candidate_ids != (first,)
    assert session.workflow.result is None
    assert section.region_discard_notice.object == ""


def test_saving_the_result_clears_a_pending_warning(session, tmp_path):
    section = _discovered_two_peak_section(session)
    _check_only(section, 0)
    section._on_add(None)
    _with_unsaved_result(session)
    _check_only(section, 1)
    section._on_add(None)
    assert 'role="alert"' in section.region_discard_notice.object

    session.workflow._state.last_export = tmp_path / "summary_manifest.json"
    session.refresh(force=True)
    assert section.region_discard_notice.object == ""


def test_reassessment_over_an_unsaved_result_needs_a_second_press(session):
    section = _discovered_two_peak_section(session)
    models = ModelSection(session)
    _check_only(section, 0)
    section._on_add(None)
    _with_unsaved_result(session)

    models._on_assess(None)
    assert session.workflow._worker is None
    assert 'role="alert"' in models.assess_discard_notice.object

    models._on_assess(None)
    session.workflow._worker.join(timeout=120)
    session.refresh(force=True)
    assert models.assess_discard_notice.object == ""
    # Reassessment replaced the final result with a draft-bearing one.
    assert session.workflow.result.draft is not None


def test_an_assessment_result_does_not_ask_before_an_edit(session):
    section = _discovered_two_peak_section(session)
    models = ModelSection(session)
    _check_only(section, 0)
    section._on_add(None)
    models._on_assess(None)
    session.workflow._worker.join(timeout=120)
    session.refresh(force=True)
    # Assessment publishes a draft-bearing result; nothing final is at stake.
    assert session.workflow.result.draft is not None

    models._on_assess(None)
    assert models.assess_discard_notice.object == ""
    assert session._discard_armed is None
    if session.workflow._worker is not None:
        session.workflow._worker.join(timeout=120)
    session.refresh(force=True)


def _confirm_button(models):
    for row in models.decision_rows:
        for widget in getattr(row, "objects", ()):
            if getattr(widget, "label", "").startswith("Confirm model"):
                return widget
    raise AssertionError("no model confirm button")


def test_model_decision_over_an_unsaved_result_needs_a_second_press(session):
    section = _discovered_two_peak_section(session)
    models = ModelSection(session)
    _check_only(section, 0)
    section._on_add(None)
    models._on_assess(None)
    session.workflow._worker.join(timeout=120)
    session.refresh(force=True)
    _with_unsaved_result(session)

    confirm = _confirm_button(models)
    confirm.clicks += 1
    assert session.workflow.result is not None
    assert 'role="alert"' in models.decision_discard_notice.object

    confirm.clicks += 1
    assert session.notice == ""
    assert session.workflow.result is None
    assert models.decision_discard_notice.object == ""


def test_legacy_cpa_batch_export_does_not_save_unified_a(session, tmp_path):
    from dataclasses import replace

    _with_unsaved_result(session)
    assert session.unsaved_result_warning() is not None
    session.workflow._state.cpa_batch = replace(
        session.workflow._state.cpa_batch, last_export=tmp_path / "batch"
    )
    assert session.unsaved_result_warning() is not None


def test_the_region_builder_speaks_korean_when_selected(korean_interface, session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    section.table.selection = [1]

    assert "새 영역으로 추가" in section.mode.options
    assert section.mode.value == "add"
    assert section.create_button.label == "R1 만들기"
    assert "만들어질 영역" in "".join(_preview(section).itertext())
    assert "후보 2" in "".join(_preview(section).itertext())


# -- step 4: region cards, sub-progress and visible gates ----------------


def _card_text(card):
    return "".join(
        str(getattr(child, "object", "") or "") + str(getattr(child, "label", "") or "")
        for child in _descendants(card)
    )


def _button(card, prefix):
    return next(child for child in _descendants(card)
                if str(getattr(child, "label", "")).startswith(prefix)
                and isinstance(child, __import__("panel").widgets.Button))


def test_model_cards_pair_each_region_with_its_comparison(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, two_regions=True)
    first, second = section.decisions.objects
    assert [first.region_id, second.region_id] == [
        region.region_id for region in session.workflow.draft.selected_regions]
    assert section.decision_rows[0] in first.objects
    first_text = _card_text(first)
    assert 'class="sers-model-card__name">R1<' in first_text
    assert 'data-tone="current"' in first_text
    assert 'data-decided="none"' in first_text
    assert 'aria-label="R1 · Model comparison"' in first_text
    assert "sers-assessment--compact" in first_text
    # Only the first undecided region carries the signal border.
    assert "#E4A13A" in first.styles["border"]
    assert "#E4A13A" not in second.styles["border"]
    selector = section.decision_rows[0].objects[0]
    assert sum(label.endswith(" · recommended") for label in selector.options) == 1
    assert section.decision_rows[0].objects[1].label == "Confirm model · R1"


def test_confirmed_card_folds_until_the_analyst_reopens_it(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, two_regions=True)
    section.decision_rows[0].objects[1].clicks += 1
    session.refresh(force=True)
    first, second = section.decisions.objects
    text = _card_text(first)
    assert 'data-tone="done"' in text
    assert 'data-follows="true"' in text
    assert "sers-assessment" not in text
    assert section.decision_rows[0].visible is False
    assert "#E4A13A" in second.styles["border"]

    section.change_buttons[first.region_id].clicks += 1
    first = section.decisions.objects[0]
    assert section.decision_rows[0].visible is True
    assert "sers-assessment--compact" in _card_text(first)
    # Reopening is presentation only: the decision stays recorded.
    assert len(session.workflow.draft.partial_decisions) == 1


def test_review_substeps_follow_published_state_only():
    from sers_panel.app import review_substeps

    draft = SimpleNamespace(candidates=(), selected_regions=("r1", "r2"),
                            recommendations=("rec",), partial_decisions=("d1",))
    workflow = SimpleNamespace(records=("a",), native_cohort_id="c", background=object(),
                               draft=draft, result=None, a_result_review=None,
                               a_figure_review=None, a_reviewed_export=None)
    items = review_substeps(workflow)
    assert [item["number"] for item in items] == ["4.1", "4.2", "4.3", "4.4"]
    assert [item["status"] for item in items] == ["done", "current", "waiting", "waiting"]
    assert items[1]["state"] == "Now · 1 of 2 confirmed"

    workflow.result = SimpleNamespace(plan=object(), draft=None)
    assert [item["status"] for item in review_substeps(workflow)] == [
        "done", "done", "done", "current"]
    workflow.a_result_review = object()
    assert {item["status"] for item in review_substeps(workflow)} == {"done"}


def test_review_progress_marks_the_current_part(session):
    app = build_app(session)
    root = ET.fromstring(app.review_progress.pane.object)
    assert root.get("aria-label") == "Step 4 progress"
    current = [item for item in root if item.get("aria-current") == "step"]
    assert len(current) == 1
    assert "Assess models" in "".join(current[0].itertext())
    assert app.review_progress.layout() in app.steps["review"].objects


def test_final_analysis_says_which_regions_still_need_a_model(session, tmp_path):
    results = ResultSection(session)
    assert results.final_gate_text() == "Select fitting regions in step 3 first."
    assert results.review_gate_text() == "Run the final analysis first."
    assert results.final_reason in results.review_layout().objects
    assert results.review_reason in results.review_layout().objects

    models = _assessed_model_section(session, tmp_path, two_regions=True)
    session.refresh(force=True)
    assert results.final_gate_text() == "Confirm a model for R1, R2 first."
    assert "Confirm a model for R1, R2 first." in results.final_reason.object
    assert results.final_button.disabled is True
    assert results.final_button.color == "default"

    models.decision_rows[0].objects[1].clicks += 1
    session.refresh(force=True)
    assert results.final_gate_text() == "Confirm a model for R2 first."
    waiting_text = results.final_gate_text()

    models.decision_rows[1].objects[1].clicks += 1
    session.refresh(force=True)
    # Nothing waits for a decision any more: a different text that names the 2 regions.
    assert results.final_gate_text() != waiting_text
    assert "2" in results.final_gate_text()
    assert results.final_button.disabled is False
    assert results.final_button.color == "primary"


def test_step_four_speaks_korean_when_selected(korean_interface, session, tmp_path):
    models = _assessed_model_section(session, tmp_path, two_regions=True)
    results = ResultSection(session)
    first = models.decisions.objects[0]
    assert 'data-tone="current">모델 결정 필요<' in _card_text(first)
    assert models.decision_rows[0].objects[1].label == "모델 확정 · R1"
    assert results.final_gate_text() == "R1, R2의 모델을 먼저 확정하세요."
    assert results.review_gate_text() == "최종 분석을 먼저 실행하세요."


def test_assess_is_offered_only_while_regions_await_assessment(session, tmp_path):
    section = _assessed_model_section(session, tmp_path)
    assert session.workflow.draft.lifecycle != "regions_selected"
    assert section.assess_button.disabled is True
    assert section.assess_button.color == "default"
    assert "already assessed" in section.assess_button.description


def test_option_warning_types_match_the_table_categories(session, tmp_path):
    from sers_core.explorer_redesign import (
        assessment_warning_categories,
        build_staged_assessment_cards,
    )

    section = _assessed_model_section(session, tmp_path)
    card, = build_staged_assessment_cards(session.workflow.draft)
    selector = section.decision_rows[0].objects[0]
    for label, choice in selector.options.items():
        assessment = next(item for item in card.assessments if item.choice == choice)
        kinds = len(assessment_warning_categories(assessment))
        match = re.search(r"· (\d+) warning types?$", label)
        assert (int(match.group(1)) if match else 0) == kinds


def test_remove_region_button_removes_the_chosen_region(session):
    section = _discovered_two_peak_section(session)
    _check_only(section, 0)
    section._on_add(None)
    session.workflow.select_manual_region(2268.0, 2278.0)
    session.refresh()
    regions = session.workflow.draft.selected_regions
    assert len(regions) == 2
    assert section.remove_region_button.disabled is False
    section.remove_region_select.value = regions[0].region_id
    section.remove_region_button.clicks += 1
    assert tuple(region.region_id for region in session.workflow.draft.selected_regions) == (regions[1].region_id,)
    assert regions[0].region_id not in section.remove_region_select.options.values()


def test_candidate_plot_shows_candidates_and_follows_the_selection(session):
    section = _discovered_two_peak_section(session)
    assert section.candidate_plot.object.startswith("<img")
    before = section._plot_key
    _check_only(section, 0)
    section._sync_buttons()
    assert section._plot_key != before
    assert section._plot_key[3] == (section._rows[0]["candidate_id"],)
    assert section._plot_key[5]


def test_candidate_plot_renders_korean_labels_without_missing_glyphs(session):
    import warnings

    from matplotlib import font_manager
    from sers_core import ui_text

    installed = {font.name for font in font_manager.fontManager.ttflist}
    if not installed.intersection({"Malgun Gothic", "NanumGothic", "Noto Sans CJK KR",
                                   "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"}):
        pytest.skip("No Korean font installed.")
    section = _discovered_two_peak_section(session)
    previous = ui_text.language()
    try:
        ui_text.set_language("ko")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            section.render()
        assert section.candidate_plot.object.startswith("<img")
        assert not [warning for warning in caught
                    if "missing from font" in str(warning.message)]
    finally:
        ui_text.set_language(previous)


def test_all_candidates_button_asks_once_before_replacing_regions(session, tmp_path):
    section = _f09_candidate_section(session, tmp_path)
    assert section.all_button.disabled is False
    session.workflow.select_manual_region(2268.0, 2278.0)
    session.refresh(force=True)
    before = session.workflow.draft

    section.all_button.clicks += 1

    assert session.workflow.draft is before
    assert section.all_button.label in section.replace_notice.object
    section.all_button.clicks += 1
    region, = session.workflow.draft.selected_regions
    assert region.candidate_ids == ("candidate-a", "candidate-b", "candidate-c")
    assert section.replace_notice.object == ""
